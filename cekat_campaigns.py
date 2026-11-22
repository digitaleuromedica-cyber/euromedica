"""
Cekat campaign messages -> BigQuery (standalone, no Airflow).

Period logic
  A campaign belongs to the period when its send_at (fallback: created_at) falls
  inside [start, end). Every run REPLACES the period: rows in the target table whose
  campaign_send_at is inside the period are deleted and re-inserted with fresh data,
  in a single BigQuery transaction (all or nothing).

Usage
  python cekat_campaign_messages_bq.py

  The period is set in main() with start_date / end_date (days ago, WIB).
  end_date is inclusive: the whole end day is included.

Environment
  CEKAT_API_KEY
  GCP auth (GOOGLE_APPLICATION_CREDENTIALS or gcloud default credentials)

Requirements
  pip install requests pandas pyarrow google-cloud-bigquery
"""
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
from google.cloud import bigquery
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("cekat_campaign_messages")

# --- CONFIGURATION ---
API_KEY = os.getenv("CEKAT_API_KEY")
BASE_URL = "https://api.cekat.ai"
ACCOUNT_NAME = "CEKAT"          # written to the account_name column for every row

PROJECT_ID = "euromedica-495509"
PROD_TABLE_ID = f"{PROJECT_ID}.database.cekat_campaign_messages"
STAGING_TABLE_ID = f"{PROJECT_ID}.raw.staging_cekat_campaign_messages"

LOCAL_TZ = "Asia/Jakarta"

PAGE_PARAM, LIMIT_PARAM, PAGE_SIZE = "page", "limit", 100
MAX_WORKERS = 4                 # parallel message requests per token
REQUEST_TIMEOUT = 60
SLEEP_BETWEEN_PAGES = 0.2
MAX_FAILED_RATIO = 0.1          # more than 10% failed campaigns -> abort, table untouched

STR, TS, BOOL = "STRING", "TIMESTAMP", "BOOL"
SCHEMA_DEF = [
    ("account_name", STR), ("phone_number", STR), ("name", STR), ("id", STR),
    ("campaign_id", STR), ("campaign_name", STR), ("campaign_send_at", TS),
    ("conversation_id", STR), ("created_at", TS), ("date_sent", TS),
    ("media_type", STR), ("media_url", STR), ("message", STR),
    ("sent_by", STR), ("sent_by_name", STR), ("sent_by_type", STR),
    ("last_status", STR), ("last_status_at", TS),
    ("sent", BOOL), ("delivered", BOOL), ("read", BOOL), ("replied", BOOL),
    ("button_clicked", BOOL), ("agent_replied", BOOL), ("failed", BOOL),
    ("error", STR), ("is_replied", BOOL),
    ("first_reply_id", STR), ("first_reply_message", STR), ("first_reply_sent_by", STR),
    ("first_reply_sent_by_name", STR), ("first_reply_media_url", STR),
    ("first_reply_media_type", STR), ("first_reply_created_at", TS),
    ("template_category", STR), ("updated_at", TS),
]
SCHEMA = [bigquery.SchemaField(name, typ) for name, typ in SCHEMA_DEF]
MESSAGE_COLS = [name for name, _ in SCHEMA_DEF]
BOOL_COLS = [name for name, typ in SCHEMA_DEF if typ == BOOL]
STR_COLS = [name for name, typ in SCHEMA_DEF if typ == STR]
MESSAGE_TS_COLS = ["created_at", "date_sent", "last_status_at", "first_reply_created_at"]


# --- EXTRACT ---
def make_session(api_key: str) -> requests.Session:
    s = requests.Session()
    # Campaign endpoints used the api_key header; /api/conversations used Bearer. Send both.
    s.headers.update({"api_key": api_key, "Authorization": f"Bearer {api_key}", "Accept": "*/*"})
    retry = Retry(total=5, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"], respect_retry_after_header=True)
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=MAX_WORKERS * 2))
    return s


def extract_rows(payload) -> list:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []
    data = payload.get("data", payload)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("messages", "items", "rows", "results", "data"):
            if isinstance(data.get(key), list):
                return data[key]
    return []


def extract_pagination(payload) -> dict:
    if not isinstance(payload, dict):
        return {}
    meta = payload.get("metadata") or payload.get("meta") or {}
    pag = meta.get("pagination", meta) if isinstance(meta, dict) else {}
    if not pag and isinstance(payload.get("data"), dict):
        pag = payload["data"].get("pagination", {}) or {}
    return pag if isinstance(pag, dict) else {}


def fetch_all_pages(session: requests.Session, path: str, max_pages: int = 10_000) -> list:
    """Loop pages until total_page. Without pagination metadata: continue until an empty page."""
    rows, page, last_sig = [], 1, None
    while page <= max_pages:
        r = session.get(f"{BASE_URL}{path}", params={PAGE_PARAM: page, LIMIT_PARAM: PAGE_SIZE},
                        timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        payload = r.json()
        batch = extract_rows(payload)
        if not batch:
            break
        sig = json.dumps([batch[0], batch[-1]], sort_keys=True, default=str)
        if sig == last_sig:              # API ignores the page param
            break
        last_sig = sig
        rows.extend(batch)
        pag = extract_pagination(payload)
        total_page = pag.get("total_page") or pag.get("totalPages") or pag.get("last_page")
        if total_page is not None and page >= int(total_page):
            break
        page += 1
        time.sleep(SLEEP_BETWEEN_PAGES)
    return rows


# --- TRANSFORM ---
def to_utc(series: pd.Series) -> pd.Series:
    # format="ISO8601" reads '...Z', '+00:00', with or without milliseconds
    return pd.to_datetime(series, utc=True, errors="coerce", format="ISO8601")


def to_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes")


def transform_messages(rows: list, account_name: str, campaign_meta: dict,
                       campaign_send_at: dict, updated_at: pd.Timestamp) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=MESSAGE_COLS)
    # error can be a dict: turn it into a JSON string so json_normalize doesn't split it
    rows = [dict(r, error=json.dumps(r["error"], default=str, ensure_ascii=False))
            if isinstance(r.get("error"), (dict, list)) else r for r in rows]
    df = pd.json_normalize(rows, sep="_")          # first_reply.id -> first_reply_id
    df["account_name"] = account_name
    df["updated_at"] = updated_at                 # run time, same for every row
    for c in MESSAGE_COLS:
        if c not in df.columns:
            df[c] = None

    # campaign_name & template_category from campaign data when empty on the message
    for c in ("campaign_name", "template_category"):
        fallback = df["campaign_id"].map(lambda cid: campaign_meta.get(cid, {}).get(c))
        df[c] = df[c].where(df[c].notna() & (df[c] != ""), fallback)

    df["campaign_send_at"] = df["campaign_id"].map(campaign_send_at)
    for c in MESSAGE_TS_COLS:
        df[c] = to_utc(df[c])                      # NaT -> NULL in BigQuery
    for c in BOOL_COLS:
        df[c] = df[c].map(to_bool).astype(bool)
    df[STR_COLS] = df[STR_COLS].fillna("").astype(str)
    return df[MESSAGE_COLS]


def extract_token(token_name: str, api_key: str, start_utc: pd.Timestamp,
                  end_utc: pd.Timestamp, updated_at: pd.Timestamp):
    """Returns (dataframe, selected campaign ids, failed campaigns {id: error})."""
    session = make_session(api_key)

    # 1. Campaign list. A failure here raises and stops the script before any write.
    campaigns = {c["id"]: c for c in fetch_all_pages(session, "/api/campaigns") if c.get("id")}
    if not campaigns:
        logger.info(f"[{token_name}] No campaigns.")
        return pd.DataFrame(columns=MESSAGE_COLS), [], {}

    # 2. Campaigns whose send time falls inside the period
    send_at = to_utc(pd.Series(
        {cid: c.get("send_at") or c.get("created_at") for cid, c in campaigns.items()},
        dtype=object))
    in_period = send_at[(send_at >= start_utc) & (send_at < end_utc)]
    selected = in_period.index.tolist()
    logger.info(f"[{token_name}] {len(campaigns)} campaigns, {len(selected)} in period.")

    # 3. Messages per campaign, in parallel
    def fetch_one(cid):
        rows = fetch_all_pages(session, f"/api/v2/campaigns/{cid}/messages")
        return [dict(r, campaign_id=r.get("campaign_id") or cid) for r in rows if isinstance(r, dict)]

    rows, failed = [], {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(fetch_one, cid): cid for cid in selected}
        for i, fut in enumerate(as_completed(futs), start=1):
            cid = futs[fut]
            try:
                rows.extend(fut.result())
            except Exception as e:
                failed[cid] = str(e)
                logger.warning(f"[{token_name}] Campaign {cid} failed: {e}")
            if i % 25 == 0 or i == len(futs):
                logger.info(f"[{token_name}] {i}/{len(futs)} campaigns fetched, {len(rows)} messages")

    df = transform_messages(rows, token_name, campaigns, in_period.to_dict(), updated_at)
    return df, selected, failed


# --- LOAD ---
def ensure_prod_table(client: bigquery.Client):
    table = bigquery.Table(PROD_TABLE_ID, schema=SCHEMA)
    table.time_partitioning = bigquery.TimePartitioning(
        type_=bigquery.TimePartitioningType.DAY, field="campaign_send_at")
    table.clustering_fields = ["account_name", "campaign_id"]
    client.create_table(table, exists_ok=True)


def load_staging(client: bigquery.Client, df: pd.DataFrame):
    job_config = bigquery.LoadJobConfig(
        schema=SCHEMA,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    job = client.load_table_from_dataframe(df, STAGING_TABLE_ID, job_config=job_config)
    job.result()
    logger.info(f"Staging loaded ({STAGING_TABLE_ID}): {job.output_rows} rows")


def replace_period(client: bigquery.Client, start_utc: pd.Timestamp, end_utc: pd.Timestamp,
                   failed_ids: list, has_rows: bool):
    """Delete the period, then insert staging, in one transaction.
    Campaigns that failed to fetch are excluded from the delete, so their old rows stay."""
    cols = ", ".join(f"`{c}`" for c in MESSAGE_COLS)
    insert_sql = (f"INSERT INTO `{PROD_TABLE_ID}` ({cols}) "
                  f"SELECT {cols} FROM `{STAGING_TABLE_ID}`;") if has_rows else ""
    sql = f"""
        BEGIN TRANSACTION;

        DELETE FROM `{PROD_TABLE_ID}`
        WHERE campaign_send_at >= @start_ts
          AND campaign_send_at <  @end_ts
          AND campaign_id NOT IN UNNEST(@failed_ids);

        {insert_sql}

        COMMIT TRANSACTION;
    """
    job_config = bigquery.QueryJobConfig(query_parameters=[
        bigquery.ScalarQueryParameter("start_ts", "TIMESTAMP", start_utc.to_pydatetime()),
        bigquery.ScalarQueryParameter("end_ts", "TIMESTAMP", end_utc.to_pydatetime()),
        bigquery.ArrayQueryParameter("failed_ids", "STRING", list(failed_ids)),
    ])
    client.query(sql, job_config=job_config).result()
    logger.info("Period replaced in production table.")


# --- MAIN ---
def parse_bound(value: str, is_end: bool) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize(LOCAL_TZ)
    if is_end and len(value.strip()) == 10:        # date only -> include the whole end day
        ts += pd.Timedelta(days=1)
    return ts.tz_convert("UTC")


def main():
    if not API_KEY:
        sys.exit("❌ Eror: Variabel lingkungan CEKAT_API_KEY tidak ditemukan atau kosong!")

    # --- PERIOD (WIB). end_date is inclusive. ---
    today_dt = datetime.now(timezone(timedelta(hours=7)))
    start_date = (today_dt - timedelta(days=99)).strftime('%Y-%m-%d')
    #end_date = (today_dt - timedelta(days=100)).strftime('%Y-%m-%d')
    end_date = today_dt.strftime('%Y-%m-%d')

    start_utc, end_utc = parse_bound(start_date, False), parse_bound(end_date, True)
    if end_utc <= start_utc:
        sys.exit("❌ end_date must be on or after start_date")
    logger.info(f"Period (WIB): {start_date} to {end_date} (inclusive)")

    # Extract first; nothing is written until extraction succeeds
    updated_at = pd.Timestamp.now(tz="UTC")
    df, selected, failed = extract_token(ACCOUNT_NAME, API_KEY, start_utc, end_utc, updated_at)
    selected_total = len(selected)

    if selected_total and len(failed) / selected_total > MAX_FAILED_RATIO:
        raise RuntimeError(f"{len(failed)} of {selected_total} campaigns failed, table NOT changed. "
                           f"Examples: {list(failed.items())[:3]}")

    if not df.empty:
        df = df.drop_duplicates(subset=["campaign_id", "id"]).reset_index(drop=True)
    logger.info(f"{len(df)} messages ready, {len(failed)} campaigns failed (old rows kept).")

    client = bigquery.Client(project=PROJECT_ID)
    ensure_prod_table(client)
    if not df.empty:
        load_staging(client, df)
    replace_period(client, start_utc, end_utc, list(failed), has_rows=not df.empty)

    logger.info(f"🎉 Done: {selected_total} campaigns in period, {len(df)} rows loaded, "
                f"{len(failed)} failed.")


if __name__ == "__main__":
    main()
