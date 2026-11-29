"""Export the Spring Boot collector's MySQL history into the training ZIP format (ev_data_*.zip).

export/charger.csv      charger inventory with coordinates and access flags
export/status_event.csv first state per charger in the window + every real status change
export/collect_log.csv  one row per collection page (or per failed run) for completeness checks

The Spring collector stores DATETIME in UTC; the training files use Korea time yyyyMMddHHmmss.
Readings that did not advance the current status (used_for_current = FALSE) are skipped, and
unchanged repeats are folded away, which is exactly how the original ev_data files were built.
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import io
import os
from pathlib import Path
import zipfile

import warnings

import pandas as pd

warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy")

KST = timedelta(hours=9)
FMT = "%Y%m%d%H%M%S"
CHARGER_COLUMNS = ["statId", "chgerId", "statNm", "addr", "lat", "lng", "chgerType", "output", "limitYn",
                   "delYn", "first_seen", "last_seen"]
EVENT_COLUMNS = ["id", "statId", "chgerId", "prev_stat", "stat", "statUpdDt", "nowTsdt", "collected_at", "source"]
LOG_COLUMNS = ["id", "api", "page", "started_at", "finished_at", "ok", "total_count", "n_items", "n_changed", "error"]
FULL_RUNS = ("STATUS_FULL", "METADATA_FULL")


def text(value):
    return "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)


def kst(value):
    if value is None or value == "" or pd.isna(value):
        return ""
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return (value + KST).strftime(FMT)


class MySQLSource:
    def __init__(self, url=None, region=None, days=35):
        import pymysql
        from urllib.parse import urlparse, unquote
        u = urlparse(url or os.environ["WATTUP_EXPORT_DB_URL"])   # mysql://user:pass@host:3306/wattup
        self.conn = pymysql.connect(host=u.hostname, port=u.port or 3306, user=unquote(u.username),
                                    password=unquote(u.password or ""), database=u.path.lstrip("/"),
                                    charset="utf8mb4", init_command="SET SESSION time_zone = '+00:00'")
        self.region = region or os.environ.get("WATTUP_KECO_REGION", "")
        self.since = datetime.utcnow() - timedelta(days=days)
        self.pymysql = pymysql

    def chargers(self):
        return pd.read_sql("""
            SELECT s.source_station_id statId, c.source_charger_id chgerId, s.station_name statNm, s.address addr,
                   s.latitude lat, s.longitude lng, c.charger_type_code chgerType, c.output_kw output,
                   c.source_limited limited, c.source_deleted deleted,
                   c.created_at first_seen, c.last_metadata_seen_at last_seen, c.charger_id
            FROM chargers c JOIN charging_stations s ON s.station_id = c.station_id
            WHERE (%s = '' OR c.inventory_region = %s OR c.inventory_region IS NULL)
            """, self.conn, params=[self.region, self.region])

    def runs(self):
        return pd.read_sql("""
            SELECT run_id, run_type, status, started_at, completed_at, provider_total_count, received_records,
                   error_code FROM collection_runs
            WHERE run_type IN ('STATUS_FULL','STATUS_DELTA') AND status <> 'QUEUED'
              AND (%s = '' OR region_code = %s) AND started_at >= %s ORDER BY run_id
            """, self.conn, params=[self.region, self.region, self.since])

    def pages(self):
        return pd.read_sql("""
            SELECT p.run_id, p.page_number, p.status, p.provider_total_count, p.received_records, p.completed_at,
                   p.error_code FROM collection_run_pages p JOIN collection_runs r ON r.run_id = p.run_id
            WHERE (%s = '' OR r.region_code = %s) AND r.started_at >= %s
            """, self.conn, params=[self.region, self.region, self.since])

    def samples(self):
        """Predictions the backend served (eta_prediction_samples), for live quality checks."""
        return pd.read_sql("""
            SELECT s.source_station_id statId, e.charger_profile profile, e.model_version, e.forecast_at, e.probability
            FROM eta_prediction_samples e JOIN charging_stations s ON s.station_id = e.station_id
            WHERE e.forecast_at >= %s""", self.conn, params=[self.since])

    def observations(self):
        """Stream in insertion order, the order in which the collector advanced each charger's status."""
        cur = self.conn.cursor(self.pymysql.cursors.SSCursor)
        cur.execute("""
            SELECT o.observation_id, o.charger_id, o.raw_status_code, o.provider_status_updated_at,
                   o.charge_started_at, o.collection_run_id
            FROM charger_status_observations o JOIN collection_runs r ON r.run_id = o.collection_run_id
            WHERE o.used_for_current = TRUE AND (%s = '' OR r.region_code = %s) AND r.started_at >= %s
            ORDER BY o.observation_id
            """, (self.region, self.region, self.since))
        for row in cur:
            yield row
        cur.close()


def build_zip(source, out_path):
    chargers = source.chargers()
    runs = source.runs().set_index("run_id")
    pages = source.pages()
    key = {int(r.charger_id): (str(r.statId), str(r.chgerId)) for r in chargers.itertuples()}
    run_start = {int(i): kst(r.started_at) for i, r in runs.iterrows()}
    run_api = {int(i): ("info" if r.run_type in FULL_RUNS else "status") for i, r in runs.iterrows()}

    events = io.StringIO()
    writer = csv.writer(events, lineterminator="\n")
    writer.writerow(EVENT_COLUMNS)
    last, changed_per_run, n_events = {}, {}, 0
    for obs_id, charger_id, stat, provider_at, charge_at, run_id in source.observations():
        if charger_id not in key or run_id not in run_start:
            continue
        stat = str(stat)
        prev = last.get(charger_id)
        if prev == stat:
            continue                                   # unchanged repeat: not a state event
        last[charger_id] = stat
        sid, cid = key[charger_id]
        writer.writerow([obs_id, sid, cid, "" if prev is None else prev, stat, kst(provider_at), kst(charge_at),
                         run_start[run_id], run_api[run_id]])
        changed_per_run[run_id] = changed_per_run.get(run_id, 0) + 1
        n_events += 1

    log_rows = []
    by_run = {int(k): g for k, g in pages.groupby("run_id")} if len(pages) else {}
    for run_id, r in runs.iterrows():
        g = by_run.get(int(run_id))
        if g is None or not len(g):
            finished = r.completed_at if pd.notna(r.completed_at) else r.started_at
            log_rows.append([run_api[run_id], 1, run_start[run_id], kst(finished), 0,
                             "" if pd.isna(r.provider_total_count) else int(r.provider_total_count), 0, 0,
                             text(r.error_code) or "NO_PAGE"])
            continue
        for p in g.sort_values("page_number").itertuples():
            log_rows.append([run_api[run_id], int(p.page_number), run_start[run_id], kst(p.completed_at),
                             1 if p.status == "SUCCEEDED" else 0,
                             "" if pd.isna(p.provider_total_count) else int(p.provider_total_count),
                             int(p.received_records), changed_per_run.get(int(run_id), 0) if p.page_number == 1 else 0,
                             text(p.error_code)])
    log = pd.DataFrame(log_rows, columns=LOG_COLUMNS[1:])
    log.insert(0, "id", range(1, len(log) + 1))

    inv = pd.DataFrame({
        "statId": chargers.statId.astype(str), "chgerId": chargers.chgerId.astype(str), "statNm": chargers.statNm,
        "addr": chargers.addr, "lat": chargers.lat, "lng": chargers.lng, "chgerType": chargers.chgerType,
        "output": chargers.output, "limitYn": chargers.limited.map(lambda v: "Y" if int(v) else "N"),
        "delYn": chargers.deleted.map(lambda v: "Y" if int(v) else "N"),
        "first_seen": chargers.first_seen.map(kst), "last_seen": chargers.last_seen.map(kst)})
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("export/charger.csv", inv.to_csv(index=False))
        z.writestr("export/status_event.csv", events.getvalue())
        z.writestr("export/collect_log.csv", log.to_csv(index=False))
        if hasattr(source, "samples"):
            smp = source.samples()
            smp = smp.assign(forecast_at=smp.forecast_at.map(kst))
            z.writestr("export/prediction_samples.csv", smp.to_csv(index=False))
    os.replace(tmp, out_path)
    return {"chargers": len(inv), "events": n_events, "runs": len(runs), "log_rows": len(log), "zip": str(out_path)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--days", type=int, default=35)
    a = ap.parse_args()
    print(build_zip(MySQLSource(days=a.days), a.out))
