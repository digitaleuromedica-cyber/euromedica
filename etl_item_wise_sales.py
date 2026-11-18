"""
Item-wise Sales ETL: ERP (MariaDB) -> BigQuery (euromedica-495509.database.item_wise_sales)

Cara update disamakan dengan DAG ClickHouse `item_sales_wise_pipeline`:
  1. Ekstrak per bulan dari MariaDB, mulai tanggal 1 bulan N bulan lalu (default 3) s/d kemarin.
  2. Load hasilnya ke tabel staging dengan schema eksplisit (bukan autodetect).
  3. Dalam SATU transaksi BigQuery:
       DELETE target WHERE posting_date dalam rentang  ->  INSERT dari staging.
     Kalau salah satu gagal, transaksi di-rollback dan tabel target tidak berubah.

Dengan cara ini, baris yang sudah tidak valid di ERP (SO batal, payment di-cancel, item dihapus,
sales person diganti, transaction_date diubah) ikut terhapus di rentang tersebut. MERGE versi lama
tidak pernah menghapus baris, sehingga baris basi dan baris dobel menumpuk.

Contoh:
  python item_wise_sales_etl.py                         # harian: 3 bulan terakhir s/d kemarin
  python item_wise_sales_etl.py --start 2026-01-01      # backfill dari tanggal tertentu
  python item_wise_sales_etl.py --start 2022-01-01 --full-refresh   # bangun ulang seluruh tabel
  python item_wise_sales_etl.py --no-load               # ekstrak saja, tanpa menulis ke BigQuery
"""
import argparse
import json
import os
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pendulum
from sqlalchemy import bindparam, create_engine, text
from sqlalchemy.engine import URL
from google.cloud import bigquery
from google.api_core.exceptions import NotFound

# --- KONFIGURASI MARIADB ---
DB_USER = os.getenv("MYSQL_USER", "")
DB_PASS = os.getenv("MYSQL_PASSWORD", "")
DB_HOST = os.getenv("MYSQL_HOST", "100.87.194.79")
DB_PORT = int(os.getenv("MYSQL_PORT", "3306"))
DB_NAME = os.getenv("MYSQL_DATABASE", "")

INVOICE_BATCH_SIZE = int(os.getenv("INVOICE_BATCH_SIZE", "1000"))
JAKARTA_TZ = pendulum.timezone("Asia/Jakarta")

DEFAULT_TABLE_ID = "euromedica-495509.database.item_wise_sales"
STAGING_TABLE_ID = "euromedica-495509.database.item_wise_sales_staging"
TABLE_EXPIRATION = "2099-01-01 00:00:00+00"
DEFAULT_MONTHS_BACK = 3

COMPANIES = [
    "EUROHAIRLAB",
    "SKIN+ DEI",
    "EUROSKINLAB",
    "European Slimming Centre",
]

# Schema output (urutan kolom = urutan di DataFrame). Tipe dipakai untuk kolom yang belum ada
# di tabel target; kolom yang sudah ada memakai tipe yang tercatat di target.
OUTPUT_SCHEMA = [
    ("transaction_date", "DATE"),
    ("posting_date", "DATE"),
    ("invoice", "STRING"),
    ("territory", "STRING"),
    ("client_name", "STRING"),
    ("client_number", "STRING"),
    ("client_type", "STRING"),
    ("client_id", "STRING"),
    ("customer_group", "STRING"),
    ("sales_consultant", "STRING"),
    ("employee_name", "STRING"),
    ("doctor_name", "STRING"),
    ("price_list", "STRING"),
    ("pricing_rule", "STRING"),
    ("item_id", "STRING"),
    ("item_code", "STRING"),
    ("item_name", "STRING"),
    ("item_group", "STRING"),
    ("order_type", "STRING"),
    ("voucher_number", "STRING"),
    ("event_name", "STRING"),
    ("quantity", "INTEGER"),
    ("normal_rate", "FLOAT"),
    ("rate", "FLOAT"),
    ("ppn_retail", "FLOAT"),
    ("dpp_retail", "FLOAT"),
    ("amount", "FLOAT"),
    ("collection", "FLOAT"),
    ("uniid", "STRING"),
    ("updated_at", "TIMESTAMP"),
    ("periode", "STRING"),
]
STRING_COLS = [c for c, t in OUTPUT_SCHEMA if t == "STRING"]
FLOAT_COLS = [c for c, t in OUTPUT_SCHEMA if t == "FLOAT"]


def get_mariadb_engine():
    url = URL.create(
        "mysql+pymysql",
        username=DB_USER,
        password=DB_PASS,
        host=DB_HOST,
        port=DB_PORT,
        database=DB_NAME,
    )
    return create_engine(url)


# ----------------------------------------------------------------------------
# Ekstraksi dari MariaDB
# ----------------------------------------------------------------------------
def get_treatment_vouchers(conn, invoice_ids):
    treatment_vouchers_hash = {}
    if not invoice_ids:
        return treatment_vouchers_hash

    query = text("""
        SELECT treatment_voucher, event_name, parent
        FROM `tabInvoice Treatment Voucher`
        WHERE parent IN :invoice_ids
    """).bindparams(bindparam("invoice_ids", expanding=True))

    for start in range(0, len(invoice_ids), INVOICE_BATCH_SIZE):
        batch = invoice_ids[start:start + INVOICE_BATCH_SIZE]
        for d in conn.execute(query, {"invoice_ids": batch}).mappings().all():
            treatment_vouchers_hash[d["parent"]] = (d["treatment_voucher"], d["event_name"])
    return treatment_vouchers_hash


def get_customer_details(conn, filters):
    query = text("""
        SELECT name, customer_name, customer_group, customer_number, business
        FROM `tabCustomer`
        WHERE company = :company
    """)
    results = conn.execute(query, {"company": filters.get("company")}).mappings().all()

    customer_details = {}
    for d in results:
        customer_details[d["name"]] = {
            "name": d["name"],
            "customer_name": d["customer_name"],
            "customer_group": d["customer_group"],
            "customer_number": d["customer_number"],
            "business": d.get("business") or filters.get("company"),
        }
    return customer_details


def get_sales_order_details(conn, invoice_ids):
    if not invoice_ids:
        return []

    query = text("""
        SELECT
            so_item.name as item_id,
            so_item.item_code, so_item.item_name, so_item.item_group,
            so_item.description, so_item.qty, so_item.uom,
            so_item.base_price_list_rate as net_rate, so_item.net_amount, so.name,
            so.transaction_date, so.customer, so.territory,
            so.project, so_item.delivered_qty,
            so_item.billed_amt, so.company, so.order_type,
            so.client_type, so.selling_price_list, so.business,
            so.doctor_name, so_item.pricing_rules, so.rounded_total,
            st.sales_person, e.employee_name, so_item.price_list_rate,
            i.retail_tax
        FROM
            `tabSales Order` so
        INNER JOIN `tabSales Order Item` so_item ON so.name = so_item.parent
        LEFT JOIN `tabSales Team` st ON so.name = st.parent
        LEFT JOIN `tabSales Person` sp ON st.sales_person = sp.name
        LEFT JOIN `tabEmployee` e ON sp.employee = e.name
        LEFT JOIN `tabItem` i ON i.name = so_item.item_code
        WHERE so.nta_to_dei_migration_so_ref IS NULL AND so.name IN :invoice_ids
        ORDER BY so.name, so_item.net_amount
    """).bindparams(bindparam("invoice_ids", expanding=True))

    records = []
    for start in range(0, len(invoice_ids), INVOICE_BATCH_SIZE):
        batch = invoice_ids[start:start + INVOICE_BATCH_SIZE]
        records.extend(dict(r) for r in conn.execute(query, {"invoice_ids": batch}).mappings().all())
    return records


def get_sales_order_payment(conn, filters):
    payment_hash = {}
    invoice_ids = []

    from_date_obj = datetime.strptime(filters["from_date"], "%Y-%m-%d") + timedelta(days=-30)
    from_date_str = from_date_obj.strftime("%Y-%m-%d")
    to_date_str = filters["to_date"]
    f_company = filters["company"]
    f_item_group = filters.get("item_group")
    f_territory = filters.get("territory")
    f_business = filters.get("business")

    # Q1: Payment Entry yang mereferensi langsung ke Sales Order
    query_1_str = """
        SELECT so.name as 'so_name',
               so.rounded_total as 'so_rounded_total',
               pe.posting_date as 'pe_posting_date',
               pe.paid_amount as 'pe_paid_amount',
               pe.mode_of_payment as 'pe_mode_of_payment',
               pe.name as 'pe_name'
        FROM `tabPayment Entry` pe
        JOIN `tabPayment Entry Reference` pee ON pee.parent = pe.name
        JOIN `tabSales Order` so ON so.name = pee.reference_name
        JOIN `tabSales Order Item` soi ON so.name = soi.parent
        WHERE so.docstatus = 1 AND
              pe.docstatus = 1 AND
              pe.payment_type = 'Receive' AND
              pe.posting_date BETWEEN :from_date AND :to_date AND
              pe.company = :company AND
              so.advance_paid = so.rounded_total
    """
    params = {"from_date": from_date_str, "to_date": to_date_str, "company": f_company}

    if f_item_group:
        query_1_str += " AND soi.item_group = :item_group"
        params["item_group"] = f_item_group
    if f_territory:
        query_1_str += " AND so.territory = :territory"
        params["territory"] = f_territory
    if f_business:
        query_1_str += " AND so.business = :business"
        params["business"] = f_business

    query_1_str += " ORDER BY so.name, pe.posting_date"
    payment_record = [dict(r) for r in conn.execute(text(query_1_str), params).mappings().all()]

    # Q2: Payment Entry yang mereferensi ke Sales Invoice
    query_2_str = """
        SELECT
            soi.name as 'item_id',
            so.name as 'so_name',
            so.rounded_total as 'so_rounded_total',
            pe.posting_date as 'pe_posting_date',
            pe.paid_amount as 'pe_paid_amount',
            pe.mode_of_payment as 'pe_mode_of_payment',
            pe.name as 'pe_name'
        FROM `tabPayment Entry` pe
        JOIN `tabPayment Entry Reference` pee ON pe.name = pee.parent
        JOIN `tabSales Invoice` si ON si.name = pee.reference_name
        JOIN `tabSales Invoice Item` sii ON sii.parent = si.name
        JOIN `tabSales Order` so ON so.name = sii.sales_order
        JOIN `tabSales Order Item` soi ON so.name = soi.parent AND soi.name = sii.so_detail
        WHERE so.docstatus = 1 AND
              si.docstatus = 1 AND
              pe.docstatus = 1 AND
              pe.payment_type = 'Receive' AND
              pe.posting_date BETWEEN :from_date AND :to_date AND
              pe.company = :company AND
              so.advance_paid = so.rounded_total AND
              substring_index(pe.remarks, ' Sales Order ', -1) = so.name
    """
    if f_item_group:
        query_2_str += " AND soi.item_group = :item_group"
    if f_territory:
        query_2_str += " AND so.territory = :territory"
    if f_business:
        query_2_str += " AND so.business = :business"

    query_2_str += " ORDER BY so.name, pe.posting_date"
    payment_record.extend(dict(r) for r in conn.execute(text(query_2_str), params).mappings().all())

    filter_from = datetime.strptime(filters["from_date"], "%Y-%m-%d").date()
    filter_to = datetime.strptime(filters["to_date"], "%Y-%m-%d").date()

    for pr in payment_record:
        pe_date = pr["pe_posting_date"]

        if pr["so_name"] not in invoice_ids:
            if filter_from <= pe_date <= filter_to:
                invoice_ids.append(pr["so_name"])

        if pr["so_name"] not in payment_hash:
            payment_hash[pr["so_name"]] = {
                "payment_ids": [],
                "convert_payment": 0.0,
                "advance_paid": 0.0,
                "used_convert": 0.0,
                "used_non_convert": 0.0,
                "last_posting_date": None,
            }

        curr = payment_hash[pr["so_name"]]

        if pr["pe_name"] not in curr["payment_ids"]:
            curr["payment_ids"].append(pr["pe_name"])
            paid_amt = float(pr["pe_paid_amount"] or 0.0)
            curr["advance_paid"] += paid_amt

            if curr["last_posting_date"] is None or pe_date > curr["last_posting_date"]:
                curr["last_posting_date"] = pe_date

            if pr["pe_mode_of_payment"] and "Convert" in pr["pe_mode_of_payment"]:
                curr["convert_payment"] += paid_amt
                curr["used_convert"] += paid_amt
            else:
                curr["used_non_convert"] += paid_amt

    # Q3: Sales Order bernilai 0
    query_3_str = """
        SELECT DISTINCT so.name as 'so_name'
        FROM `tabSales Order` so
        JOIN `tabSales Order Item` soi ON so.name = soi.parent
        WHERE so.docstatus = 1 AND
              so.transaction_date BETWEEN :strict_from AND :to_date AND
              so.company = :company AND
              so.advance_paid = so.rounded_total AND
              so.rounded_total = 0
    """
    params_3 = {"strict_from": filters["from_date"], "to_date": to_date_str, "company": f_company}

    if f_item_group:
        query_3_str += " AND soi.item_group = :item_group"
        params_3["item_group"] = f_item_group
    if f_territory:
        query_3_str += " AND so.territory = :territory"
        params_3["territory"] = f_territory
    if f_business:
        query_3_str += " AND so.business = :business"
        params_3["business"] = f_business

    query_3_str += " ORDER BY so.name, so.transaction_date"
    so_zero_list = conn.execute(text(query_3_str), params_3).mappings().all()
    invoice_ids.extend(v["so_name"] for v in so_zero_list)

    return list(set(invoice_ids)), payment_hash


def get_data(conn, filters, invoice_ids, payment_hash):
    data = []
    if not invoice_ids:
        return data

    customer_details = get_customer_details(conn, filters)
    sales_order_records = get_sales_order_details(conn, invoice_ids)
    treatment_vouchers_hash = get_treatment_vouchers(conn, invoice_ids)

    for record in sales_order_records:
        if filters.get("item_group") and record["item_group"] != filters["item_group"]:
            continue

        pricing_rules = ""
        b_business = record.get("business") or filters.get("company")

        if record.get("pricing_rules"):
            try:
                rules = json.loads(record["pricing_rules"])
                pricing_rules = ", ".join(rules) if isinstance(rules, list) else str(rules)
            except Exception:
                pricing_rules = record["pricing_rules"]

        so_rounded_total = float(record.get("rounded_total") or 0.0)
        advance_paid = payment_hash.get(record["name"], {}).get("advance_paid", 0.0)

        if not (so_rounded_total == 0 or advance_paid == so_rounded_total):
            continue

        net_amount = float(record.get("net_amount") or 0.0)
        collection = net_amount

        p_hash = payment_hash.get(record["name"])
        if p_hash and p_hash.get("convert_payment", 0) != 0:
            convert_value = p_hash.get("used_convert", 0.0)
            if convert_value >= net_amount:
                collection = 0
                p_hash["used_convert"] -= net_amount
            else:
                if p_hash["used_non_convert"] >= net_amount:
                    collection = net_amount
                    p_hash["used_non_convert"] -= net_amount
                else:
                    collection = p_hash["used_non_convert"]

        invoice_voucher = treatment_vouchers_hash.get(record["name"])
        net_rate = float(record.get("net_rate") or 0.0)
        dpp_retail = net_rate * (100 / 111) if record.get("retail_tax") else 0.0
        ppn_retail = dpp_retail * 11 / 100

        customer_record = customer_details.get(record["customer"])
        cust_business = customer_record.get("business") if customer_record else None

        if cust_business != b_business:
            continue

        data.append({
            "item_id": record.get("item_id"),
            "item_code": record.get("item_code"),
            "item_name": record.get("item_name"),
            "item_group": record.get("item_group"),
            "description": record.get("description"),
            "quantity": record.get("qty"),
            "uom": record.get("uom"),
            "net_rate": net_rate,
            "net_amount": net_amount,
            "sales_order": record.get("name"),
            "transaction_date": record.get("transaction_date"),
            "posting_date": (payment_hash.get(record["name"]) or {}).get("last_posting_date")
                            or record.get("transaction_date"),
            "customer": record.get("customer"),
            "customer_name": customer_record.get("customer_name") if customer_record else "",
            "customer_group": customer_record.get("customer_group") if customer_record else "",
            "customer_number": customer_record.get("customer_number") if customer_record else "",
            "customer_id": customer_record.get("name") if customer_record else "",
            "client_type": record.get("client_type"),
            "sales_consultant": record.get("sales_person"),
            "employee_name": record.get("employee_name"),
            "doctor_name": record.get("doctor_name"),
            "price_list": record.get("selling_price_list"),
            "pricing_rule": pricing_rules,
            "order_type": record.get("order_type"),
            "price_list_rate": record.get("price_list_rate"),
            "territory": record.get("territory"),
            "project": record.get("project"),
            "delivered_quantity": record.get("delivered_qty"),
            "billed_amount": record.get("billed_amt"),
            "company": record.get("company"),
            "dpp_retail": dpp_retail,
            "ppn_retail": ppn_retail,
            "collection": collection,
            "treatment_voucher": invoice_voucher[0] if invoice_voucher else None,
            "event_name": invoice_voucher[1] if invoice_voucher else None,
        })

    return data


def execute_extraction(filters, engine):
    if filters["from_date"] > filters["to_date"]:
        raise ValueError("From Date cannot be greater than To Date")

    with engine.connect() as conn:
        invoice_ids, payment_hash = get_sales_order_payment(conn, filters)
        data = get_data(conn, filters, invoice_ids, payment_hash)

    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    int_columns = [c for c in ["quantity", "delivered_quantity"] if c in df.columns]
    float_columns = [
        c for c in ["net_rate", "net_amount", "price_list_rate", "billed_amount",
                    "dpp_retail", "ppn_retail", "collection"]
        if c in df.columns
    ]
    df[int_columns] = df[int_columns].fillna(0).astype(int)
    df[float_columns] = df[float_columns].fillna(0.0).astype(float)
    return df.replace({np.nan: None})


def extract_sales_df(engine, start_date, end_date):
    """Ekstrak satu rentang (dipanggil per bulan) untuk semua company."""
    all_dfs = []
    for company in COMPANIES:
        filter_config = {
            "company": company,
            "from_date": start_date,
            "to_date": end_date,
            "type": "",
            "territory": "",
            "business": "",
        }
        print(f"  {company}...")
        df_temp = execute_extraction(filter_config, engine)
        if not df_temp.empty:
            all_dfs.append(df_temp)

    if not all_dfs:
        return pd.DataFrame()

    df = pd.concat(all_dfs, ignore_index=True)

    out = pd.DataFrame({
        "transaction_date": df["transaction_date"],
        "posting_date": df["posting_date"],
        "invoice": df["sales_order"],
        "territory": df["territory"],
        "client_name": df["customer_name"],
        "client_number": df["customer_number"],
        "client_type": df["client_type"],
        "client_id": df["customer_id"],
        "customer_group": df["customer_group"],
        "sales_consultant": df["sales_consultant"],
        "employee_name": df["employee_name"],
        "doctor_name": df["doctor_name"],
        "price_list": df["price_list"],
        "pricing_rule": df["pricing_rule"],
        "item_id": df["item_id"],
        "item_code": df["item_code"],
        "item_name": df["item_name"],
        "item_group": df["item_group"],
        "order_type": df["order_type"],
        "voucher_number": df["treatment_voucher"],
        "event_name": df["event_name"],
        "quantity": df["quantity"],
        "normal_rate": df["net_rate"],
        "rate": df["net_amount"],
        "ppn_retail": df["ppn_retail"],
        "dpp_retail": df["dpp_retail"],
        "amount": df["billed_amount"],
        "collection": df["collection"],
    })

    out["transaction_date"] = pd.to_datetime(out["transaction_date"], errors="coerce").dt.date
    out["posting_date"] = pd.to_datetime(out["posting_date"], errors="coerce").dt.date

    out["pricing_rule"] = (
        out["pricing_rule"].astype(str).str.replace(r'[\[\]"\'\n]', "", regex=True).str.strip()
    )

    out["uniid"] = (
        out["transaction_date"].astype(str).str.strip()
        + out["invoice"].astype(str).str.strip()
        + out["item_id"].astype(str).str.strip()
    )
    out["updated_at"] = pd.Timestamp.now(tz="Asia/Jakarta")
    return out


def month_windows(first, last):
    """Pecah [first, last] per bulan kalender. Bulan pertama dimulai dari `first` apa adanya
    (tidak dibulatkan ke tanggal 1), supaya rentang yang dihapus = rentang yang diekstrak."""
    windows = []
    start = first
    while start <= last:
        end = min(start + pd.offsets.MonthEnd(0), last)
        windows.append((start, end))
        start = end + timedelta(days=1)
    return windows


def extract_range(engine, first, last):
    frames = []
    for start, end in month_windows(first, last):
        periode = start.strftime("%Y-%m")
        print(f"{periode} ({start:%Y-%m-%d} s/d {end:%Y-%m-%d}):")
        df_bulan = extract_sales_df(engine, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        print(f"  -> {len(df_bulan):,} baris")
        if not df_bulan.empty:
            df_bulan["periode"] = periode
            frames.append(df_bulan)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def prepare_df(df):
    """Rapikan tipe sesuai OUTPUT_SCHEMA dan urutkan kolom."""
    df = df.copy()
    for col in ["transaction_date", "posting_date"]:
        df[col] = pd.to_datetime(df[col], errors="coerce").dt.date
    if df["transaction_date"].isna().any() or df["posting_date"].isna().any():
        raise ValueError("Ada transaction_date/posting_date kosong; posting_date dipakai untuk DELETE.")

    for col in STRING_COLS:
        df[col] = (df[col].astype(object).where(df[col].notna(), "").astype(str)
                   .replace({"nan": "", "None": "", "NaT": ""}))
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype("int64")
    for col in FLOAT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)

    return df[[c for c, _ in OUTPUT_SCHEMA]]


# ----------------------------------------------------------------------------
# Load ke BigQuery
# ----------------------------------------------------------------------------
def get_table_or_none(client, table_id):
    try:
        return client.get_table(table_id)
    except NotFound:
        return None


def resolve_schema(client, target):
    """Schema staging: tipe dari target untuk kolom yang sudah ada, tipe default untuk kolom baru.
    Kolom baru ditambahkan ke target (NULLABLE) supaya INSERT tidak gagal."""
    existing = {f.name: f.field_type for f in target.schema} if target else {}
    schema, new_cols = [], []
    for name, default_type in OUTPUT_SCHEMA:
        field_type = existing.get(name, default_type)
        schema.append(bigquery.SchemaField(name, field_type, mode="NULLABLE"))
        if target and name not in existing:
            new_cols.append(bigquery.SchemaField(name, default_type, mode="NULLABLE"))

    if new_cols:
        target.schema = list(target.schema) + new_cols
        client.update_table(target, ["schema"])
        print(f"Kolom baru ditambahkan ke target: {[f.name for f in new_cols]}")
    return schema


def load_to_bigquery(df, table_id, staging_id, start_str, end_str, bounded_end, full_refresh):
    client = bigquery.Client()
    target = get_table_or_none(client, table_id)
    schema = resolve_schema(client, target)

    # 1) Staging: ditimpa penuh setiap run, schema eksplisit
    job_config = bigquery.LoadJobConfig(
        schema=schema,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    job = client.load_table_from_dataframe(df, staging_id, job_config=job_config)
    job.result()
    print(f"Staging {staging_id}: {job.output_rows:,} baris")

    cols = ", ".join(f"`{c}`" for c, _ in OUTPUT_SCHEMA)

    # 2) Target belum ada: buat dari staging
    if target is None:
        client.query(
            f"CREATE TABLE `{table_id}` PARTITION BY posting_date AS SELECT {cols} FROM `{staging_id}`"
        ).result()
        print(f"Tabel target dibuat: {table_id}")
    else:
        # 3) DELETE rentang + INSERT dalam satu transaksi
        if full_refresh:
            where = "TRUE"
        elif bounded_end:
            where = f"posting_date BETWEEN DATE '{start_str}' AND DATE '{end_str}'"
        else:
            where = f"posting_date >= DATE '{start_str}'"

        script = f"""
            BEGIN TRANSACTION;
            DELETE FROM `{table_id}` WHERE {where};
            INSERT INTO `{table_id}` ({cols})
            SELECT {cols} FROM `{staging_id}`;
            COMMIT TRANSACTION;
        """
        client.query(script).result()
        print(f"Delete ({where}) + insert selesai: {table_id}")

    client.query(
        f"ALTER TABLE `{table_id}` SET OPTIONS (expiration_timestamp = TIMESTAMP '{TABLE_EXPIRATION}')"
    ).result()

    try:
        client.query(f"TRUNCATE TABLE `{staging_id}`").result()
        print(f"Staging dikosongkan: {staging_id}")
    except Exception as exc:
        print(f"Warning: gagal cleanup staging: {exc}")


def main():
    parser = argparse.ArgumentParser(description="Item-wise Sales ETL (MariaDB -> BigQuery)")
    parser.add_argument("--start", default=os.getenv("START_DATE", ""),
                        help="from_date (YYYY-MM-DD). Kosong = tanggal 1, N bulan lalu (--months-back)")
    parser.add_argument("--end", default=os.getenv("END_DATE", ""),
                        help="to_date (YYYY-MM-DD). Kosong = kemarin WIB")
    parser.add_argument("--months-back", type=int,
                        default=int(os.getenv("MONTHS_BACK", DEFAULT_MONTHS_BACK)),
                        help="Dipakai jika --start kosong (default 3)")
    parser.add_argument("--full-refresh", action="store_true",
                        help="Hapus SELURUH isi target sebelum insert. Pakai bersama --start paling awal.")
    parser.add_argument("--mode", default=os.getenv("MODE", ""),
                        help="Tidak dipakai lagi (dulu merge/replace); dibiarkan supaya scheduler lama tidak error")
    parser.add_argument("--table", default=os.getenv("BQ_TABLE", DEFAULT_TABLE_ID))
    parser.add_argument("--staging", default=os.getenv("BQ_STAGING_TABLE", STAGING_TABLE_ID))
    parser.add_argument("--no-load", action="store_true")
    args = parser.parse_args()

    if not (DB_USER and DB_PASS and DB_NAME):
        raise SystemExit("Set env MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE")
    if args.mode:
        print(f"Catatan: --mode {args.mode} diabaikan; script selalu delete rentang + insert.")

    today = pd.Timestamp(pendulum.now(JAKARTA_TZ).date())
    if args.start:
        first = pd.Timestamp(args.start)
    else:
        first = today.replace(day=1) - pd.DateOffset(months=args.months_back)
    last = pd.Timestamp(args.end) if args.end else today - timedelta(days=1)
    first, last = first.normalize(), last.normalize()
    if first > last:
        raise SystemExit(f"start {first.date()} lebih besar dari end {last.date()}")
    if args.full_refresh and not args.start:
        raise SystemExit("--full-refresh wajib disertai --start (tanggal paling awal data).")

    start_str, end_str = first.strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d")
    print(f"Rentang: {start_str} s/d {end_str}")

    t0 = time.time()
    engine = get_mariadb_engine()

    # 1) Ekstrak semua bulan dulu. Kalau ada yang gagal, BigQuery belum disentuh.
    df = extract_range(engine, first, last)
    if df.empty:
        print("Tidak ada data hasil ekstraksi; tabel tidak diubah.")
        return

    # 2) Validasi/siapkan tipe SEBELUM delete
    df = prepare_df(df)
    print(f"Rows: {len(df):,} | columns: {len(df.columns)}")
    print(f"Sum rate: {df['rate'].sum():,.2f} | collection: {df['collection'].sum():,.2f} "
          f"| amount: {df['amount'].sum():,.2f}")

    # 3) Delete rentang + insert
    if not args.no_load:
        load_to_bigquery(df, args.table, args.staging, start_str, end_str,
                         bounded_end=bool(args.end), full_refresh=args.full_refresh)

    print(f"Selesai dalam {(time.time() - t0) / 60:.1f} menit")


if __name__ == "__main__":
    main()
