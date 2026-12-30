from datetime import datetime, timedelta, timezone
import json
import os
import time
import uuid

import pandas as pd
import requests
from google.cloud import bigquery


# =========================================================
# 1. KONFIGURASI
# =========================================================

API_KEY = os.getenv("CEKAT_API_KEY")

BASE_URL = "https://api.cekat.ai/api/messages"

# Rentang dinamis 2 hari ke belakang berbasis WIB (UTC+7)
WIB_TZ = timezone(timedelta(hours=7))
_now_wib = datetime.now(WIB_TZ)
START_DATE = (_now_wib - timedelta(days=2)).strftime("%Y-%m-%d")
END_DATE = _now_wib.strftime("%Y-%m-%d")

# START_DATE = "2026-05-11"
# END_DATE = "2026-05-12"


PROJECT_ID = "euromedica-495509"
DATASET_ID = "database"

PROD_TABLE_ID = (
    f"{PROJECT_ID}.{DATASET_ID}.full_conversation_skin_slim"
)

LIMIT_PER_PAGE = 300
MAX_RETRIES_PER_PAGE = 4
RETRY_STATUS_CODES = (429, 500, 502, 503, 504, 520, 521, 522, 523, 524)

COLUMNS = [
    "id",
    "conversation_id",
    "created_at",
    "updated_at",
    "phone_number",
    "chat_credits_used",
    "sent_by_name",
    "sent_by_type",
    "message",
    "status",
    "inbox",
    "ads_data"
]


# =========================================================
# 2. HELPER: KONVERSI DATA KE STRING
# =========================================================

def convert_to_string(value):
    if value is None:
        return None

    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)

    if pd.isna(value):
        return None

    return str(value)


# =========================================================
# 3. FETCH DATA DARI CEKAT API
# =========================================================

def fetch_messages():

    if not API_KEY:
        raise ValueError(
            "CEKAT_API_KEY belum tersedia di environment."
        )

    headers = {
        "Authorization": f"Bearer {API_KEY}"
    }

    all_messages = []
    current_page = 1

    print(
        f"📌 Menarik data pesan dari "
        f"{START_DATE} s/d {END_DATE}"
    )

    with requests.Session() as session:

        while True:

            params = {
                "start_date": START_DATE,
                "end_date": END_DATE,
                "page": current_page,
                "limit": LIMIT_PER_PAGE
            }

            try:
                for attempt in range(1, MAX_RETRIES_PER_PAGE + 1):
                    try:
                        response = session.get(
                            BASE_URL,
                            headers=headers,
                            params=params,
                            timeout=120
                        )
                        response.raise_for_status()
                        res_json = response.json()
                        break
                    except (requests.Timeout, requests.ConnectionError) as e:
                        if attempt == MAX_RETRIES_PER_PAGE:
                            raise
                        wait = 2 ** attempt
                        print(
                            f"   ⏳ Page {current_page} timeout/koneksi "
                            f"(percobaan {attempt}): {e}. Retry {wait}s..."
                        )
                        time.sleep(wait)
                    except requests.HTTPError as e:
                        status = e.response.status_code if e.response is not None else None
                        if attempt == MAX_RETRIES_PER_PAGE or status not in RETRY_STATUS_CODES:
                            raise
                        wait = 2 ** attempt
                        print(
                            f"   ⏳ Page {current_page} HTTP {status} "
                            f"(percobaan {attempt}). Retry {wait}s..."
                        )
                        time.sleep(wait)

                items = res_json.get("data", [])

                if not isinstance(items, list):
                    raise ValueError(
                        "Format data API tidak sesuai."
                    )

                if not items:
                    print("✅ Semua halaman berhasil ditarik.")
                    break

                for item in items:

                    contact_info = item.get("contact")

                    if isinstance(contact_info, dict):
                        item["phone_number"] = (
                            contact_info.get("phone_number")
                        )
                    else:
                        item["phone_number"] = None

                all_messages.extend(items)

                print(
                    f"📄 Page {current_page}: "
                    f"{len(items)} baris berhasil ditarik."
                )

                if len(items) < LIMIT_PER_PAGE:
                    print("✅ Halaman terakhir tercapai.")
                    break

                current_page += 1
                time.sleep(1.5)

            except Exception as e:
                raise RuntimeError(
                    f"Gagal mengambil data pada "
                    f"page {current_page}: {e}"
                ) from e

    return all_messages


# =========================================================
# 4. TRANSFORMASI DAN DEDUPLIKASI DATA
# =========================================================

def prepare_dataframe(all_messages):

    df = pd.DataFrame(all_messages)

    if df.empty:
        return pd.DataFrame(columns=COLUMNS)

    # Pilih kolom sesuai schema BigQuery
    df_upload = df.reindex(columns=COLUMNS).copy()

    # Konversi seluruh kolom ke STRING
    for col in COLUMNS:
        df_upload[col] = df_upload[col].apply(
            convert_to_string
        )

    # Validasi ID pesan
    invalid_ids = (
        df_upload["id"].isna()
        | df_upload["id"].fillna("").str.strip().eq("")
    )

    if invalid_ids.any():
        raise ValueError(
            f"Ditemukan {invalid_ids.sum()} pesan "
            f"tanpa ID yang valid."
        )

    total_before = len(df_upload)

    # Konversi updated_at untuk menentukan versi terbaru
    df_upload["_updated_ts"] = pd.to_datetime(
        df_upload["updated_at"],
        errors="coerce",
        utc=True
    )

    # Urutkan berdasarkan updated_at
    df_upload = df_upload.sort_values(
        by="_updated_ts",
        ascending=True,
        na_position="first",
        kind="stable"
    )

    # Pertahankan satu pesan per ID (versi terbaru)
    df_upload = df_upload.drop_duplicates(
        subset=["id"],
        keep="last"
    )

    # Hapus kolom bantu
    df_upload = df_upload.drop(
        columns=["_updated_ts"]
    )

    print(f"📊 Total data API: {total_before}")
    print(f"📊 Data unik: {len(df_upload)}")
    print(
        f"📊 Duplikat dihapus: "
        f"{total_before - len(df_upload)}"
    )

    return df_upload


# =========================================================
# 5. UPLOAD KE STAGING DAN MERGE KE PRODUKSI
# =========================================================

def upload_to_bigquery(df_upload):

    if df_upload.empty:
        print("⚠️ Tidak ada data untuk diupload.")
        return

    client = bigquery.Client(project=PROJECT_ID)

    dataset = client.get_dataset(
        f"{PROJECT_ID}.{DATASET_ID}"
    )

    location = dataset.location

    # Nama staging unik untuk setiap eksekusi
    staging_name = (
        f"_staging_full_conversation_skin_slim_"
        f"{uuid.uuid4().hex[:12]}"
    )

    STAGING_TABLE_ID = (
        f"{PROJECT_ID}.{DATASET_ID}.{staging_name}"
    )

    # Schema staging
    schema = [
        bigquery.SchemaField(col, "STRING")
        for col in COLUMNS
    ]

    job_config = bigquery.LoadJobConfig(
        schema=schema,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE
    )

    try:

        # -------------------------------------------------
        # A. UPLOAD DATA KE STAGING
        # -------------------------------------------------

        print("📤 Upload data ke staging...")

        load_job = client.load_table_from_dataframe(
            df_upload,
            STAGING_TABLE_ID,
            job_config=job_config,
            location=location
        )

        load_job.result()

        print(
            f"✅ {load_job.output_rows} baris "
            f"berhasil masuk staging."
        )

        # -------------------------------------------------
        # B. GENERATE QUERY MERGE
        # -------------------------------------------------

        update_columns = [
            col for col in COLUMNS
            if col != "id"
        ]

        update_set = ",\n        ".join(
            f"T.`{col}` = S.`{col}`"
            for col in update_columns
        )

        insert_columns = ", ".join(
            f"`{col}`"
            for col in COLUMNS
        )

        insert_values = ", ".join(
            f"S.`{col}`"
            for col in COLUMNS
        )

        # -------------------------------------------------
        # C. MERGE KE TABEL PRODUKSI
        # -------------------------------------------------

        merge_query = f"""
        MERGE `{PROD_TABLE_ID}` AS T
        USING `{STAGING_TABLE_ID}` AS S

        ON T.id = S.id

        WHEN MATCHED AND (
            SAFE_CAST(S.updated_at AS TIMESTAMP)
                > SAFE_CAST(T.updated_at AS TIMESTAMP)

            OR (
                SAFE_CAST(T.updated_at AS TIMESTAMP) IS NULL
                AND
                SAFE_CAST(S.updated_at AS TIMESTAMP) IS NOT NULL
            )
        )
        THEN UPDATE SET
            {update_set}

        WHEN NOT MATCHED THEN
            INSERT ({insert_columns})
            VALUES ({insert_values})
        """

        print("🔄 Menjalankan MERGE ke tabel produksi...")

        merge_job = client.query(
            merge_query,
            location=location
        )

        merge_job.result()

        print("✅ MERGE berhasil dijalankan.")
        print(
            f"📊 Total baris terdampak: "
            f"{merge_job.num_dml_affected_rows}"
        )

    finally:

        # -------------------------------------------------
        # D. HAPUS STAGING
        # -------------------------------------------------

        client.delete_table(
            STAGING_TABLE_ID,
            not_found_ok=True
        )

        print("🗑️ Staging table telah dibersihkan.")


# =========================================================
# 6. MAIN EXECUTION
# =========================================================

def main():

    print("🚀 Memulai ETL Full Conversation SKIN SLIM")

    all_messages = fetch_messages()

    df_upload = prepare_dataframe(all_messages)

    upload_to_bigquery(df_upload)

    print("🎉 ETL selesai!")


if __name__ == "__main__":
    main()






# from collections import deque
# from datetime import date, datetime, timedelta, timezone
# import json
# import os
# import sys
# import time
# import uuid

# import pandas as pd
# import requests
# from google.cloud import bigquery


# # =========================================================
# # 1. KONFIGURASI
# # =========================================================

# API_KEY = os.getenv("CEKAT_API_KEY")

# BASE_URL = "https://api.cekat.ai/api/messages"

# WIB_TZ = timezone(timedelta(hours=7))

# # ---------------------------------------------------------
# # MODE
# # - Default (tanpa env BACKFILL_*): mode harian, 2 hari ke belakang (WIB)
# # - Backfill: set BACKFILL_START & BACKFILL_END (YYYY-MM-DD)
# #   contoh: BACKFILL_START=2026-01-01 BACKFILL_END=2026-04-30
# #   Script otomatis memecah rentang jadi potongan CHUNK_DAYS hari.
# # ---------------------------------------------------------
# BACKFILL_START = '2026-04-01'
# BACKFILL_END = '2026-04-30'
# CHUNK_DAYS = 2
# # True  = end_date di API Cekat bersifat inklusif (data tanggal end ikut ditarik)
# # False = eksklusif; script akan mengirim end_date + 1 hari
# # Jika ragu, biarkan False: overlap 1 hari aman karena MERGE berbasis id.
# API_END_DATE_INCLUSIVE = False

# PROJECT_ID = "euromedica-495509"
# DATASET_ID = "database"

# PROD_TABLE_ID = (
#     f"{PROJECT_ID}.{DATASET_ID}.full_conversation_skin_slim"
# )

# LIMIT_PER_PAGE = 300
# PAGE_SLEEP_SEC = 1.5
# MAX_RETRIES_PER_PAGE = 4          # retry untuk error sementara (timeout, 429, 5xx)
# CHUNK_SLEEP_SEC = 3               # jeda antar potongan tanggal

# COLUMNS = [
#     "id",
#     "conversation_id",
#     "created_at",
#     "updated_at",
#     "phone_number",
#     "chat_credits_used",
#     "sent_by_name",
#     "sent_by_type",
#     "message",
#     "status",
#     "inbox",
#     "ads_data"
# ]


# # =========================================================
# # 2. HELPER
# # =========================================================

# def convert_to_string(value):
#     if value is None:
#         return None

#     if isinstance(value, (list, dict)):
#         return json.dumps(value, ensure_ascii=False)

#     if pd.isna(value):
#         return None

#     return str(value)


# def parse_date(s):
#     return datetime.strptime(s, "%Y-%m-%d").date()


# def fmt(d):
#     return d.strftime("%Y-%m-%d")


# def is_transient(exc):
#     """Error yang layak di-retry (bukan error permanen seperti 401/400)."""
#     if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
#         return True
#     if isinstance(exc, requests.HTTPError) and exc.response is not None:
#         return exc.response.status_code in (429, 500, 502, 503, 504)
#     return False


# # =========================================================
# # 3. FETCH DATA DARI CEKAT API (per rentang tanggal)
# # =========================================================

# def fetch_messages(start_date, end_date):
#     """start_date & end_date: datetime.date, end_date inklusif."""

#     if not API_KEY:
#         raise ValueError(
#             "CEKAT_API_KEY belum tersedia di environment."
#         )

#     api_end = end_date if API_END_DATE_INCLUSIVE else end_date + timedelta(days=1)

#     headers = {
#         "Authorization": f"Bearer {API_KEY}"
#     }

#     all_messages = []
#     current_page = 1

#     print(
#         f"📌 Menarik data pesan dari "
#         f"{fmt(start_date)} s/d {fmt(end_date)}"
#     )

#     with requests.Session() as session:

#         while True:

#             params = {
#                 "start_date": fmt(start_date),
#                 "end_date": fmt(api_end),
#                 "page": current_page,
#                 "limit": LIMIT_PER_PAGE
#             }

#             # --- request dengan retry + backoff ---
#             for attempt in range(1, MAX_RETRIES_PER_PAGE + 1):
#                 try:
#                     response = session.get(
#                         BASE_URL,
#                         headers=headers,
#                         params=params,
#                         timeout=60
#                     )
#                     response.raise_for_status()
#                     res_json = response.json()
#                     break
#                 except Exception as e:
#                     if attempt < MAX_RETRIES_PER_PAGE and is_transient(e):
#                         wait = 2 ** attempt
#                         print(
#                             f"   ⏳ Page {current_page} gagal "
#                             f"(percobaan {attempt}): {e}. "
#                             f"Retry dalam {wait} detik..."
#                         )
#                         time.sleep(wait)
#                         continue
#                     raise RuntimeError(
#                         f"Gagal mengambil data pada "
#                         f"page {current_page}: {e}"
#                     ) from e

#             items = res_json.get("data", [])

#             if not isinstance(items, list):
#                 raise ValueError(
#                     "Format data API tidak sesuai."
#                 )

#             if not items:
#                 print("✅ Semua halaman berhasil ditarik.")
#                 break

#             for item in items:
#                 contact_info = item.get("contact")
#                 if isinstance(contact_info, dict):
#                     item["phone_number"] = contact_info.get("phone_number")
#                 else:
#                     item["phone_number"] = None

#             all_messages.extend(items)

#             print(
#                 f"📄 Page {current_page}: "
#                 f"{len(items)} baris berhasil ditarik."
#             )

#             if len(items) < LIMIT_PER_PAGE:
#                 print("✅ Halaman terakhir tercapai.")
#                 break

#             current_page += 1
#             time.sleep(PAGE_SLEEP_SEC)

#     return all_messages


# # =========================================================
# # 4. TRANSFORMASI DAN DEDUPLIKASI DATA
# # =========================================================

# def prepare_dataframe(all_messages):

#     df = pd.DataFrame(all_messages)

#     if df.empty:
#         return pd.DataFrame(columns=COLUMNS)

#     df_upload = df.reindex(columns=COLUMNS).copy()

#     for col in COLUMNS:
#         df_upload[col] = df_upload[col].apply(convert_to_string)

#     invalid_ids = (
#         df_upload["id"].isna()
#         | df_upload["id"].fillna("").str.strip().eq("")
#     )

#     if invalid_ids.any():
#         raise ValueError(
#             f"Ditemukan {invalid_ids.sum()} pesan "
#             f"tanpa ID yang valid."
#         )

#     total_before = len(df_upload)

#     df_upload["_updated_ts"] = pd.to_datetime(
#         df_upload["updated_at"],
#         errors="coerce",
#         utc=True
#     )

#     df_upload = df_upload.sort_values(
#         by="_updated_ts",
#         ascending=True,
#         na_position="first",
#         kind="stable"
#     )

#     df_upload = df_upload.drop_duplicates(subset=["id"], keep="last")
#     df_upload = df_upload.drop(columns=["_updated_ts"])

#     print(f"📊 Total data API: {total_before}")
#     print(f"📊 Data unik: {len(df_upload)}")
#     print(f"📊 Duplikat dihapus: {total_before - len(df_upload)}")

#     return df_upload


# # =========================================================
# # 5. UPLOAD KE STAGING DAN MERGE KE PRODUKSI
# # =========================================================

# def upload_to_bigquery(client, location, df_upload):

#     if df_upload.empty:
#         print("⚠️ Tidak ada data untuk diupload.")
#         return

#     staging_name = (
#         f"_staging_full_conversation_skin_slim_"
#         f"{uuid.uuid4().hex[:12]}"
#     )

#     STAGING_TABLE_ID = f"{PROJECT_ID}.{DATASET_ID}.{staging_name}"

#     schema = [bigquery.SchemaField(col, "STRING") for col in COLUMNS]

#     job_config = bigquery.LoadJobConfig(
#         schema=schema,
#         write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE
#     )

#     try:
#         print("📤 Upload data ke staging...")

#         load_job = client.load_table_from_dataframe(
#             df_upload,
#             STAGING_TABLE_ID,
#             job_config=job_config,
#             location=location
#         )
#         load_job.result()

#         print(f"✅ {load_job.output_rows} baris berhasil masuk staging.")

#         update_columns = [col for col in COLUMNS if col != "id"]

#         update_set = ",\n        ".join(
#             f"T.`{col}` = S.`{col}`" for col in update_columns
#         )
#         insert_columns = ", ".join(f"`{col}`" for col in COLUMNS)
#         insert_values = ", ".join(f"S.`{col}`" for col in COLUMNS)

#         merge_query = f"""
#         MERGE `{PROD_TABLE_ID}` AS T
#         USING `{STAGING_TABLE_ID}` AS S

#         ON T.id = S.id

#         WHEN MATCHED AND (
#             SAFE_CAST(S.updated_at AS TIMESTAMP)
#                 > SAFE_CAST(T.updated_at AS TIMESTAMP)

#             OR (
#                 SAFE_CAST(T.updated_at AS TIMESTAMP) IS NULL
#                 AND
#                 SAFE_CAST(S.updated_at AS TIMESTAMP) IS NOT NULL
#             )
#         )
#         THEN UPDATE SET
#             {update_set}

#         WHEN NOT MATCHED THEN
#             INSERT ({insert_columns})
#             VALUES ({insert_values})
#         """

#         print("🔄 Menjalankan MERGE ke tabel produksi...")

#         merge_job = client.query(merge_query, location=location)
#         merge_job.result()

#         print("✅ MERGE berhasil dijalankan.")
#         print(f"📊 Total baris terdampak: {merge_job.num_dml_affected_rows}")

#     finally:
#         client.delete_table(STAGING_TABLE_ID, not_found_ok=True)
#         print("🗑️ Staging table telah dibersihkan.")


# # =========================================================
# # 6. SATU POTONGAN = FETCH -> TRANSFORM -> MERGE
# # =========================================================

# def run_window(client, location, start_date, end_date):
#     all_messages = fetch_messages(start_date, end_date)
#     df_upload = prepare_dataframe(all_messages)
#     upload_to_bigquery(client, location, df_upload)


# def run_backfill(client, location, start_date, end_date, chunk_days):
#     """
#     Pecah rentang besar jadi potongan chunk_days hari.
#     Kalau satu potongan gagal (mis. data terlalu banyak / timeout),
#     potongan itu otomatis dibelah dua dan dicoba ulang, sampai 1 hari.
#     Potongan 1 hari yang tetap gagal dicatat, lalu proses lanjut.
#     """
#     queue = deque()
#     d = start_date
#     while d <= end_date:
#         n = min(chunk_days, (end_date - d).days + 1)
#         queue.append((d, n))
#         d += timedelta(days=n)

#     failed = []
#     done = 0

#     while queue:
#         s, n = queue.popleft()
#         e = s + timedelta(days=n - 1)
#         print("\n" + "=" * 60)
#         print(f"🧩 Potongan {fmt(s)} s/d {fmt(e)} ({n} hari) "
#               f"| sisa antrean: {len(queue)}")
#         print("=" * 60)

#         try:
#             run_window(client, location, s, e)
#             done += n
#         except Exception as ex:
#             print(f"❌ Gagal: {ex}")
#             if n > 1:
#                 half = n // 2
#                 print(f"↪️  Dipecah jadi {half} + {n - half} hari, dicoba ulang.")
#                 queue.appendleft((s + timedelta(days=half), n - half))
#                 queue.appendleft((s, half))
#             else:
#                 failed.append(fmt(s))

#         time.sleep(CHUNK_SLEEP_SEC)

#     print("\n" + "=" * 60)
#     print(f"📦 Backfill selesai: {done} hari berhasil.")
#     if failed:
#         print(f"⚠️ Tanggal gagal ({len(failed)}): {', '.join(failed)}")
#         print("   Jalankan ulang hanya untuk tanggal tersebut, mis.:")
#         print(f"   BACKFILL_START={failed[0]} BACKFILL_END={failed[0]} CHUNK_DAYS=1")
#     return failed


# # =========================================================
# # 7. MAIN EXECUTION
# # =========================================================

# def main():

#     print("🚀 Memulai ETL Full Conversation SKIN SLIM")

#     client = bigquery.Client(project=PROJECT_ID)
#     location = client.get_dataset(f"{PROJECT_ID}.{DATASET_ID}").location

#     if BACKFILL_START and BACKFILL_END:
#         start_date = parse_date(BACKFILL_START)
#         end_date = parse_date(BACKFILL_END)
#         if start_date > end_date:
#             raise ValueError("BACKFILL_START harus <= BACKFILL_END.")

#         print(f"🔁 MODE BACKFILL: {fmt(start_date)} s/d {fmt(end_date)}, "
#               f"per {CHUNK_DAYS} hari")

#         failed = run_backfill(client, location, start_date, end_date, CHUNK_DAYS)
#         print("🎉 ETL selesai!")
#         if failed:
#             sys.exit(1)
#     else:
#         now_wib = datetime.now(WIB_TZ).date()
#         start_date = now_wib - timedelta(days=2)
#         end_date = now_wib

#         print(f"📅 MODE HARIAN: {fmt(start_date)} s/d {fmt(end_date)}")
#         run_window(client, location, start_date, end_date)
#         print("🎉 ETL selesai!")


# if __name__ == "__main__":
#     main()


