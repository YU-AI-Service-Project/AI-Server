"""WattUp continuous training pipeline.

  python -m wattup_ml export            # MySQL -> exports/ev_data_<date>.zip
  python -m wattup_ml retrain           # export, rebuild, train, gate, promote, reload (weekly)
  python -m wattup_ml refresh-priors    # same model, station priors from the newest data (daily)
  python -m wattup_ml watchdog          # collection + AI health, alerts (every 10 minutes)
  python -m wattup_ml rollback          # CURRENT -> previously promoted model, then reload
  python -m wattup_ml schedule          # run all of the above on the Korea-time schedule, forever
  python -m wattup_ml kepco --kepco-zips a.zip b.zip --kepco-master stations.csv
                                        # 한전 충전 이력 -> kepco/kepco_history.json (retrain이 자동 사용)

Environment: WATTUP_HOME, WATTUP_EXPORT_DB_URL, WATTUP_KECO_REGION, WATTUP_EXPORT_DAYS,
WATTUP_AI_ADMIN_URL, WATTUP_AI_HEALTH_URL, WATTUP_INTERNAL_API_KEY, WATTUP_ALERT_WEBHOOK,
WATTUP_ALLOW_BOOTSTRAP (1 = allow promotion with fewer than 16 complete days).
"""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

KST = timezone(timedelta(hours=9))
HOME = Path(os.environ.get("WATTUP_HOME", Path.cwd() / "wattup-home"))


def now():
    return datetime.now(KST)


def paths():
    p = {k: HOME / k for k in ("exports", "replay", "events", "candidates", "registry", "reports", "logs", "kepco")}
    for v in p.values():
        v.mkdir(parents=True, exist_ok=True)
    return p


def export(p):
    from wattup_ml.export_mysql import MySQLSource, build_zip
    out = p["exports"] / f"ev_data_{now():%Y%m%d_%H%M}.zip"
    stats = build_zip(MySQLSource(days=int(os.environ.get("WATTUP_EXPORT_DAYS", 35))), out)
    for old in sorted(p["exports"].glob("ev_data_*.zip"))[:-8]:      # keep the latest eight exports
        old.unlink()
    print("EXPORT", stats, flush=True)
    return out


def rebuild(zip_path, p):
    from wattup_ml import observation_builder as ob, event_features as ef
    for k in ("replay", "events"):
        shutil.rmtree(p[k], ignore_errors=True); p[k].mkdir()
    ob.build(Path(zip_path), p["replay"])
    ef.build(Path(zip_path), p["replay"], p["events"])


def smoke_test(model_dir):
    """The model folder must load and answer one replayed request before it can be promoted."""
    from wattup_ml.predictor import ArrivalPredictor
    pred = ArrivalPredictor(model_dir)
    fixture = Path(model_dir) / "smoke_request.json"
    if fixture.exists():
        res = pred.predict_batch(json.loads(fixture.read_text(encoding="utf-8")))
        if not any(i["status"] == "OK" and i["probability"] is not None for i in res["items"]):
            raise RuntimeError("SMOKE_TEST_NO_PROBABILITY")
    return pred.version()


def write_smoke_request(replay, model_dir):
    """Build one request from the newest usable replay tick so the server path is exercised."""
    import numpy as np
    from wattup_ml.dataset import INPUT, IX, PROFILE_NAMES
    t = int(np.flatnonzero(replay.usable[0].any(axis=1))[-1])
    s = np.flatnonzero(replay.usable[0][t])[:5]
    as_of = str(replay.clock[t]) + ":00+09:00"
    items = []
    for k, st in enumerate(s):
        x = np.r_[replay.core[0][t, st], replay.extra[0][t, st]].astype(float)
        f = dict(zip(INPUT, x.tolist())) | {"coverageLast30m": 1.0, "historyKnown30m": 1.0}
        items.append({"requestItemId": str(k), "stationId": str(replay.stations[0][st]), "profile": PROFILE_NAMES[0],
                      "asOf": as_of, "etaSeconds": 900.0, "features": f})
    req = {"requestId": "smoke", "requestAt": as_of, "featureVersion": "daegu-eta-v9-events-37", "items": items}
    (Path(model_dir) / "smoke_request.json").write_text(json.dumps(req), encoding="utf-8")


def promote(reg, version, reason):
    from wattup_ml.registry import reload_ai_server
    from wattup_ml.watchdog import alert
    reg.set_current(version, reason)
    try:
        r = reload_ai_server(os.environ.get("WATTUP_AI_ADMIN_URL"), os.environ.get("WATTUP_INTERNAL_API_KEY", ""), version)
    except Exception as e:
        r = {"reloaded": False, "error": type(e).__name__}
    if os.environ.get("WATTUP_AI_ADMIN_URL") and not r.get("reloaded"):
        back = reg.rollback(f"reload of {version} failed: {r}")
        alert(f"[WattUp 모델] {version} 적용 실패, {back}로 되돌림: {r}")
    else:
        alert(f"[WattUp 모델] {version} 적용 ({reason})")
    return r


def cmd_retrain(p, zip_path=None):
    from wattup_ml.dataset import Replay
    from wattup_ml.live import live_quality
    from wattup_ml.registry import Registry
    from wattup_ml.train import retrain
    from wattup_ml.watchdog import alert
    reg = Registry(p["registry"])
    zip_path = zip_path or export(p)
    rebuild(zip_path, p)
    cand = p["candidates"] / f"{now():%Y%m%d_%H%M}"
    kepco_file = p["kepco"] / "kepco_history.json"
    report = retrain(p["replay"], p["events"], cand, reg.current_dir(),
                     kepco_file=kepco_file if kepco_file.exists() else None)
    replay = Replay(p["replay"], p["events"])
    report["live_quality"] = live_quality(replay, zip_path)
    write_smoke_request(replay, cand)
    report["smoke_test"] = smoke_test(cand)
    allow = os.environ.get("WATTUP_ALLOW_BOOTSTRAP") == "1"
    decision = report["gate"]["promote"] or (allow and report["gate"]["passed_quality"])
    report["decision"] = "promote" if decision else "keep_current"
    (cand / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy(cand / "report.json", p["reports"] / f"retrain_{cand.name}.json")
    if decision:
        reg.add(cand, report["version"])
        report["reload"] = promote(reg, report["version"], f"retrain gate passed ({report['gate']['mode']})")
    else:
        failed = [k for k, v in report["gate"]["checks"].items() if not v]
        alert(f"[WattUp 모델] 재학습 후보 {report['version']} 미적용: {', '.join(failed)}")
    print("RETRAIN", report["decision"], report["gate"], flush=True)
    return report


def cmd_refresh_priors(p):
    """Daily: keep the model weights, refresh station history priors from the newest export."""
    from wattup_ml.dataset import Replay
    from wattup_ml.priors import Priors
    from wattup_ml.registry import Registry
    reg = Registry(p["registry"])
    cur = reg.current_dir()
    if cur is None:
        print("REFRESH_SKIPPED registry has no CURRENT model (copy the shipped registry or run retrain)", flush=True)
        return None
    card = json.loads((cur / "model_card.json").read_text(encoding="utf-8"))
    if not card.get("priors_file"):
        print("REFRESH_SKIPPED model has no station priors", flush=True)
        return None
    zip_path = export(p)
    rebuild(zip_path, p)
    replay = Replay(p["replay"], p["events"])
    base = card.get("base_version", card["model_version"])
    version = f"{base}-p{now():%Y%m%d}"
    if (reg.models / version).exists():
        return None
    tmp = p["candidates"] / version
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(cur, tmp)
    Priors(replay).export(tmp / card["priors_file"])
    card.update(model_version=version, base_version=base, priors_refreshed_at=now().isoformat())
    (tmp / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    write_smoke_request(replay, tmp)
    smoke_test(tmp)
    reg.add(tmp, version)
    return promote(reg, version, "daily station prior refresh")


def cmd_kepco(p, zips, master, zip_path=None):
    """한전 충전 이력에서 장기 이용 패턴을 만든다. 공단 충전기 목록은 최신 수집 zip에서 읽는다."""
    import csv
    import io
    import zipfile
    from wattup_ml.kepco import build_from_files
    if not zips or not master:
        raise SystemExit("--kepco-zips 와 --kepco-master 가 필요합니다")
    source = zip_path or max(p["exports"].glob("ev_data_*.zip"), default=None)
    if source is None:
        raise SystemExit("공단 충전기 목록이 든 수집 zip이 없습니다(--zip 또는 exports/)")
    with zipfile.ZipFile(source) as z:
        name = next(n for n in z.namelist() if n.endswith("charger.csv"))
        rows = list(csv.DictReader(io.TextIOWrapper(z.open(name), "utf-8-sig")))
    doc = build_from_files(zips, master, rows, p["kepco"] / "kepco_history.json")
    print("KEPCO", json.dumps(doc["audit"], ensure_ascii=False), flush=True)
    return doc


def cmd_watchdog():
    import pymysql
    from urllib.parse import urlparse, unquote
    from wattup_ml.watchdog import run_once
    u = urlparse(os.environ["WATTUP_EXPORT_DB_URL"])
    conn = pymysql.connect(host=u.hostname, port=u.port or 3306, user=unquote(u.username),
                           password=unquote(u.password or ""), database=u.path.lstrip("/"),
                           init_command="SET SESSION time_zone = '+00:00'")
    try:
        result = run_once(conn, os.environ.get("WATTUP_KECO_REGION", ""))
    finally:
        conn.close()
    print("WATCHDOG", json.dumps(result, ensure_ascii=False, default=str), flush=True)
    return result


def cmd_rollback(p):
    from wattup_ml.registry import Registry, reload_ai_server
    reg = Registry(p["registry"])
    version = reg.rollback("manual")
    print("ROLLBACK", version, reload_ai_server(os.environ.get("WATTUP_AI_ADMIN_URL"),
                                                os.environ.get("WATTUP_INTERNAL_API_KEY", ""), version), flush=True)


SCHEDULE = [  # (name, weekday or None, hour, minute) in Korea time; watchdog runs every 10 minutes
    ("refresh-priors", None, 3, 37),
    ("retrain", 0, 4, 13),          # Monday 04:13
]


def cmd_schedule(p):
    from wattup_ml.watchdog import alert
    start = now()
    # jobs whose time already passed today are not run at start-up (no surprise heavy job after a restart)
    done = {(n, start.date()) for n, wd, h, m in SCHEDULE if (start.hour, start.minute) >= (h, m)}
    last_watch = 0.0
    print("SCHEDULER started", now().isoformat(), flush=True)
    while True:
        t = now()
        if time.time() - last_watch >= 600:
            last_watch = time.time()
            safe("watchdog", cmd_watchdog, alert)
        for name, weekday, hour, minute in SCHEDULE:
            key = (name, t.date())
            if key in done or (weekday is not None and t.weekday() != weekday):
                continue
            if (t.hour, t.minute) >= (hour, minute):
                done.add(key)
                if name == "refresh-priors" and t.weekday() == 0:
                    continue        # the Monday retrain refreshes priors anyway
                safe(name, (lambda: cmd_retrain(p)) if name == "retrain" else (lambda: cmd_refresh_priors(p)), alert)
        time.sleep(30)


def safe(name, fn, alert):
    try:
        fn()
    except Exception as e:
        traceback.print_exc()
        alert(f"[WattUp 파이프라인] {name} 실패: {type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["export", "retrain", "refresh-priors", "watchdog", "rollback", "schedule",
                                        "kepco"])
    ap.add_argument("--zip", type=Path, help="retrain from an existing export instead of MySQL")
    ap.add_argument("--kepco-zips", type=Path, nargs="+", help="한전 충전량 zip/csv 파일들")
    ap.add_argument("--kepco-master", type=Path, help="한전 충전소 목록 csv(충전소 아이디, 충전소명, 충전소주소)")
    a = ap.parse_args()
    p = paths()
    if a.command == "export":
        export(p)
    elif a.command == "retrain":
        cmd_retrain(p, a.zip)
    elif a.command == "refresh-priors":
        cmd_refresh_priors(p)
    elif a.command == "watchdog":
        cmd_watchdog()
    elif a.command == "rollback":
        cmd_rollback(p)
    elif a.command == "kepco":
        cmd_kepco(p, a.kepco_zips, a.kepco_master, a.zip)
    else:
        cmd_schedule(p)


if __name__ == "__main__":
    sys.exit(main())
