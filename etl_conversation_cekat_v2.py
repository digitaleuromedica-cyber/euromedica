import os
import time
import threading
import requests
import pandas as pd
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from google.cloud import bigquery

# =========================
# 1. KONFIGURASI
# =========================
API_KEY = os.getenv("CEKAT_API_KEY")
BASE_URL = "https://api.cekat.ai"

# Separasi Layer Data Warehouse (Staging vs Production)
STAGING_TABLE_ID = "euromedica-495509.raw.staging_conversation"
PROD_TABLE_ID = "euromedica-495509.database.conversation"

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

LIMIT = 100          # page size; only raise it if Cekat confirms a higher max
LOOKBACK_DAYS = 60   # same range as before
CHUNK_DAYS = 5       # date range handled by one worker
MAX_WORKERS = 4      # parallel workers; lower this if you see many 429s
PAGE_DELAY = 0.2     # small pause between pages per worker (was a fixed 2s)

if not API_KEY:
    raise ValueError("❌ Eror: Variabel lingkungan CEKAT_API_KEY tidak ditemukan atau kosong!")

# =========================
# 2. HTTP SESSION (keep-alive + auto retry)
# =========================
_thread_local = threading.local()


def get_session():
    """One pooled session per thread; retries 429/5xx with backoff and honours Retry-After."""
    if not hasattr(_thread_local, "session"):
        session = requests.Session()
        retry = Retry(
            total=6,
            backoff_factor=1.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
            respect_retry_after_header=True,
            raise_on_status=False,
        )
        session.mount("https://", HTTPAdapter(max_retries=retry))
        session.headers.update(HEADERS)
        _thread_local.session = session
    return _thread_local.session


# =========================
# 3. EXTRACT
# =========================
def build_windows(start_dt, end_dt, chunk_days):
    """Split the range into chunks. Each chunk's end equals the next chunk's start,
    so boundary days are fetched twice (deduplicated later) and nothing falls in a gap."""
    windows = []
    cur = start_dt
    while cur < end_dt:
        nxt = min(cur + timedelta(days=chunk_days), end_dt)
        windows.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt
    return windows


def fetch_window(win_start, win_end):
    """Paginate one date window with the cursor. Raises on persistent API errors
    so a partial pull never gets loaded silently."""
    session = get_session()
    url = f"{BASE_URL}/api/conversations"
    params = {"limit": LIMIT, "start_date": win_start, "end_date": win_end}
    rows, page, last_cursor = [], 1, None

    while True:
        resp = session.get(url, params=params, timeout=30)
        if resp.status_code != 200:
            raise RuntimeError(
                f"Window {win_start}..{win_end}, halaman {page}: status {resp.status_code} - {resp.text[:200]}"
            )

        result = resp.json()
        data = result.get("data") or []
        if not data:
            break
        rows.extend(data)

        next_cursor = (result.get("metadata") or {}).get("next_cursor") or {}
        cursor_id = next_cursor.get("cursor_id")
        cursor_ts = next_cursor.get("cursor_ts")

        # Stop on missing cursor, or a repeated cursor (guards against an infinite loop).
        # We deliberately do NOT stop on len(data) < LIMIT, so a capped page size can't cut data short.
        if not cursor_id or not cursor_ts or (cursor_id, cursor_ts) == last_cursor:
            break
        last_cursor = (cursor_id, cursor_ts)

        cursor_dt = pd.to_datetime(cursor_ts)
        if cursor_dt.tz is None:
            cursor_dt = cursor_dt.tz_localize("UTC")
        if cursor_dt.tz_convert("Asia/Jakarta").strftime("%Y-%m-%d") < win_start:
            break

        params["cursor_id"] = cursor_id
        params["cursor_ts"] = cursor_ts
        page += 1
        time.sleep(PAGE_DELAY)

    print(f"📄 Window {win_start} s.d {win_end}: {len(rows)} baris ({page} halaman)")
    return rows


def extract_and_clean_conversations():
    today_dt = datetime.now(timezone.utc)
    # start_dt = today_dt - timedelta(days=LOOKBACK_DAYS)
    # end_date = today_dt.strftime("%Y-%m-%d")
    # start_date = start_dt.strftime("%Y-%m-%d")
    windows = build_windows(start_dt, end_dt + timedelta(days=1), CHUNK_DAYS)

    start_dt = today_dt - timedelta(days=360)
    end_dt = today_dt - timedelta(days=61)
    start_date = start_dt.strftime("%Y-%m-%d")
    end_date = end_dt.strftime("%Y-%m-%d")

    windows = build_windows(start_date, today_dt, CHUNK_DAYS)
    print("==================================================")
    print(f"🔄 Penarikan data {start_date} s.d {end_date} | {len(windows)} window, {MAX_WORKERS} worker")
    print("==================================================")

    t0 = time.time()
    all_data = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(fetch_window, s, e): (s, e) for s, e in windows}
        for future in as_completed(futures):
            # If any window fails after retries, the run stops here and nothing is loaded.
            all_data.extend(future.result())
    print(f"⏱️ Extract selesai dalam {time.time() - t0:.1f} detik, {len(all_data)} baris mentah")

    if not all_data:
        print(f"❌ Tidak ada data yang berhasil ditarik untuk rentang {start_date} s.d {end_date}")
        return None

    print("\n==================================================")
    print("📊 PROSES PENYIMPANAN DATA")
    print("==================================================")

    # ---- Transform: same logic as the original script ----
    df = pd.DataFrame(all_data)
    df["created_at_wib"] = (
        pd.to_datetime(df["created_at"], format="ISO8601", utc=True).dt.tz_convert("Asia/Jakarta")
    )
    df["tanggal_wib"] = df["created_at_wib"].dt.strftime("%Y-%m-%d")

    df = df[(df["tanggal_wib"] >= start_date) & (df["tanggal_wib"] <= end_date)]
    print(f"Total baris masuk rentang {start_date} s.d {end_date}: {len(df)}")

    if df.empty:
        print("⚠️ Data kosong setelah difilter berdasarkan rentang tanggal.")
        return None

    if "labels" in df.columns:
        df["labels"] = df["labels"].apply(
            lambda x: ", ".join([label.get("name", "") for label in x]) if isinstance(x, list) else ""
        )

    if "id" in df.columns:
        df = df.drop_duplicates(subset=["id"])

    for col in df.select_dtypes(include=["object", "str"]).columns:
        df[col] = df[col].apply(lambda x: str(x) if isinstance(x, (list, dict)) else x)
        df[col] = df[col].astype(str).replace(["nan", "None", "<NA>"], "")

    print(f"Total baris unik siap disimpan: {len(df)}")

    df = df.drop(columns=["tanggal_wib"])
    df["created_at_wib"] = df["created_at_wib"].dt.strftime("%Y-%m-%d %H:%M:%S")

    file_path = f"cekat_conversations_{today_dt.strftime('%Y%m%d')}.parquet"
    df.to_parquet(file_path, index=False)
    print(f"✅ Cleaned data saved ke Parquet: {len(df)} rows")
    return file_path


# =========================
# 4. LOAD (unchanged)
# =========================
def load_to_staging(file_path, client):
    if not file_path or not os.path.exists(file_path):
        print("❌ File parquet tidak ditemukan.")
        return False

    job_config = bigquery.LoadJobConfig(
        source_format=bigquery.SourceFormat.PARQUET,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    with open(file_path, "rb") as source_file:
        job = client.load_table_from_file(source_file, STAGING_TABLE_ID, job_config=job_config)
    job.result()
    print(f"🚀 Data sukses dimuat ke Staging ({STAGING_TABLE_ID}): {job.output_rows} rows")
    return True


def upsert_to_production(client):
    cols = """id, notes, labels, inbox_id, contact_id, created_at, inbox_name, resolved_at,
              contact_name, last_message, stage_status, contact_phone, first_message,
              handled_by_id, platform_type, resolved_by_id, additional_data,
              handled_by_name, resolved_by_name, created_at_wib, contact_username, contact_platform_id"""

    query = f"""
        BEGIN TRANSACTION;

        DELETE FROM `{PROD_TABLE_ID}`
        WHERE id IN (SELECT id FROM `{STAGING_TABLE_ID}`);

        INSERT INTO `{PROD_TABLE_ID}` ({cols})
        SELECT {cols} FROM `{STAGING_TABLE_ID}`;

        COMMIT TRANSACTION;
    """
    print(f"⏳ Menjalankan SQL UPSERT ke tabel produksi {PROD_TABLE_ID}...")
    client.query(query).result()
    print("🎉 SUCCESS! Data percakapan berhasil di-UPSERT berdasarkan ID.")


# =========================
# 5. MAIN EXECUTION
# =========================
if __name__ == "__main__":
    bq_client = bigquery.Client()
    saved_parquet = extract_and_clean_conversations()
    if saved_parquet and load_to_staging(saved_parquet, bq_client):
        upsert_to_production(bq_client)
