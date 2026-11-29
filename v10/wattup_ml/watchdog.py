"""Collection and serving health checks, with optional alerts to a Discord/Slack-compatible webhook."""
from datetime import datetime, timedelta, timezone
import json
import os
import urllib.request

LIMITS = {"STATUS_DELTA": timedelta(minutes=15), "STATUS_FULL": timedelta(minutes=90)}


def alert(message):
    url = os.environ.get("WATTUP_ALERT_WEBHOOK")
    print("ALERT", message, flush=True)
    if not url:
        return
    body = json.dumps({"content": message, "text": message}).encode()
    try:
        urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}), timeout=10)
    except Exception as e:      # alerts must never stop the scheduler
        print("ALERT_DELIVERY_FAILED", type(e).__name__, flush=True)


def collection_status(conn, region):
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    with conn.cursor() as cur:
        cur.execute("""
            SELECT run_type, MAX(completed_at) FROM collection_runs
            WHERE is_complete = TRUE AND (%s = '' OR region_code = %s) GROUP BY run_type""", (region, region))
        last = {t: v for t, v in cur.fetchall()}
        cur.execute("""
            SELECT SUM(status = 'SUCCEEDED'), SUM(status IN ('FAILED','PARTIAL')) FROM collection_runs
            WHERE started_at >= %s AND (%s = '' OR region_code = %s)""", (now - timedelta(hours=24), region, region))
        ok, failed = cur.fetchone()
    problems = []
    for kind, limit in LIMITS.items():
        t = last.get(kind)
        if t is None or now - t > limit:
            problems.append(f"{kind} 최근 성공 {t or '없음'} (기준 {int(limit.total_seconds() // 60)}분)")
    ok, failed = int(ok or 0), int(failed or 0)
    if ok + failed and failed / (ok + failed) > .1:
        problems.append(f"최근 24시간 수집 실패 {failed}/{ok + failed}")
    return {"last_success_utc": {k: str(v) for k, v in last.items()}, "runs_24h": {"ok": ok, "failed": failed},
            "problems": problems}


def ai_status(url):
    if not url:
        return {"checked": False}
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return {"checked": True, "ok": r.status == 200, **json.loads(r.read().decode())}
    except Exception as e:
        return {"checked": True, "ok": False, "error": type(e).__name__}


def run_once(conn, region):
    col = collection_status(conn, region)
    ai = ai_status(os.environ.get("WATTUP_AI_HEALTH_URL"))
    if col["problems"]:
        alert("[WattUp 수집] " + "; ".join(col["problems"]))
    if ai.get("checked") and not ai.get("ok"):
        alert(f"[WattUp AI] 상태 확인 실패: {ai.get('error', ai)}")
    return {"collection": col, "ai": ai}
