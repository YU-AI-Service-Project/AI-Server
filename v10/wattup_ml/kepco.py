"""한전 충전 이력(세션 기록)으로 만든 장기 이용 패턴 특징.

공단 상태 이력은 며칠치뿐이라, 요일·시간대별로 한두 번씩만 관측된다. 한전이 제공한 수년치 충전 세션
(충전기, 시작·종료 시각)으로 두 가지를 만든다.

1. 대구 전체의 요일×시간 수요 곡선(공휴일은 일요일로 본다). 모든 충전소에 쓴다.
2. 한전이 운영하는 충전소(공단 ID ``KP`` + 한전 충전소 번호 6자리)의 평일/주말×시간별 점유율과 만차 비율.

결과는 모델과 함께 배포하는 JSON 하나(``kepco_history.json``)이고, AI 서버가 stationId·profile·asOf·
horizon으로 값을 찾는다. Spring Boot 요청 형식은 바뀌지 않는다.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta
import io
import json
import math
from pathlib import Path
import re
import zipfile

import numpy as np

KEPCO_NAMES = ["kepcoDemandNow", "kepcoDemandTarget", "kepcoStationOccTarget", "kepcoStationFullTarget",
               "kepcoStationSupportLog"]
PROFILES = ("ALL", "AC_SLOW", "DC_COMBO")
ALIASES = {
    "hq": ["본부"],
    "station_id": ["충전소ID", "충전소 아이디", "충전소아이디", "충전소번호"],
    "station_name": ["충전소명", "충전소 이름"],
    "charger_id": ["충전기ID", "충전기 ID", "충전기아이디", "충전기번호"],
    "address": ["주소", "충전소주소", "충전소 주소"],
    "kind": ["충전기구분", "충전기 구분", "충전구분", "충전기타입", "충전기유형"],
    "start": ["충전시작시각", "충전시작일시", "충전 시작 시각", "충전시작시간", "충전 시작 일시"],
    "end": ["충전종료시각", "충전종료일시", "충전 종료 시각", "충전종료시간", "충전 종료 일시"],
}
REQUIRED = ("station_name", "charger_id", "address", "kind", "start", "end")
MAX_SESSION_HOURS = 24
STATION_WINDOW_DAYS = 365          # 충전소별 값은 최근 1년만 쓴다(설비·수요 변화 반영)
K_CELL_HOURS = 10.0                # 충전소 칸을 대구 평균 쪽으로 당기는 강도(관측 시간 기준)


def norm_name(text):
    return re.sub(r"[\s()\[\]{}·.,_\-/]", "", str(text)).lower()


def norm_address(text):
    """도로명 주소의 '구 + 도로명 + 번호' 부분만 남긴다."""
    t = re.sub(r"\(.*?\)", "", str(text)).replace("대구광역시", "").strip()
    m = re.search(r"([가-힣]+구|달성군|군위군)\s+.*?([가-힣0-9]+(?:로|길))\s*([0-9]+(?:-[0-9]+)?)", t)
    return f"{m.group(1)}|{m.group(2)}|{m.group(3)}" if m else norm_name(t)


# ---------------------------------------------------------------------------- reading
def _decode(raw):
    for enc in ("utf-8-sig", "cp949"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("UNKNOWN_ENCODING")


def _frames(path):
    """zip 안의 csv(또는 csv 자체)를 하나씩 pandas DataFrame으로 돌려준다."""
    import pandas as pd
    path = Path(path)

    def read(buffer, name):
        if name.lower().endswith(".csv.gz"):
            import gzip
            buffer, name = gzip.decompress(buffer), name[:-3]
        if name.lower().endswith((".xlsx", ".xls")):
            yield pd.read_excel(io.BytesIO(buffer), dtype=str, engine="calamine")
        if name.lower().endswith(".csv"):
            yield pd.read_csv(io.StringIO(_decode(buffer)), dtype=str, keep_default_na=False)

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                name = info.filename
                if not info.flag_bits & 0x800:          # 한글 파일명(cp437로 저장된 경우)
                    try:
                        name = name.encode("cp437").decode("cp949")
                    except (UnicodeEncodeError, UnicodeDecodeError):
                        pass
                yield from read(z.read(info), name)
    else:
        yield from read(path.read_bytes(), path.name)


def _columns(frame):
    cols = {re.sub(r"\s", "", c): c for c in frame.columns}
    out = {}
    for key, names in ALIASES.items():
        for n in names:
            if re.sub(r"\s", "", n) in cols:
                out[key] = cols[re.sub(r"\s", "", n)]
                break
    missing = [k for k in REQUIRED if k not in out]
    if missing:
        raise ValueError(f"KEPCO_COLUMNS_MISSING: {missing} in {list(frame.columns)[:20]}")
    return out


def load_sessions(paths, region="대구"):
    """대구 세션만 남긴 표: station_name, station_id(있으면), address, charger_id, fast, start, end."""
    import pandas as pd
    parts, audit = [], {"files": [], "rows_read": 0, "rows_region": 0, "rows_kept": 0}
    for path in paths:
        for frame in _frames(path):
            c = _columns(frame)
            audit["rows_read"] += len(frame)
            # 본부(예: 대구본부)는 경북 일부를 포함하므로 주소로만 거른다
            f = frame[frame[c["address"]].str.startswith(region)]
            audit["rows_region"] += len(f)
            out = pd.DataFrame({
                "station_name": f[c["station_name"]].str.strip(),
                "station_id": f[c["station_id"]].str.strip() if "station_id" in c else "",
                "address": f[c["address"]].str.strip(),
                "charger_id": f[c["charger_id"]].str.strip(),
                "fast": f[c["kind"]].str.contains("급속"),
                "start": pd.to_datetime(f[c["start"]], errors="coerce"),
                "end": pd.to_datetime(f[c["end"]], errors="coerce"),
            })
            dur = (out["end"] - out["start"]).dt.total_seconds()
            out = out[out["start"].notna() & out["end"].notna() & (dur > 0) & (dur <= MAX_SESSION_HOURS * 3600)]
            audit["rows_kept"] += len(out)
            audit["files"].append(str(Path(path).name))
            parts.append(out)
    if not parts:
        raise ValueError("NO_KEPCO_FILES")
    sessions = pd.concat(parts, ignore_index=True).drop_duplicates(["charger_id", "start", "end"])
    audit["rows_unique"] = len(sessions)
    audit["period"] = [str(sessions["start"].min()), str(sessions["end"].max())]
    return sessions, audit


# ---------------------------------------------------------------------------- station matching
def keco_kepco_stations(charger_csv_rows):
    """공단 충전기 목록에서 한전(busiId KP) 충전소: statId -> (이름, 주소)."""
    out = {}
    for r in charger_csv_rows:
        if r.get("busiId") == "KP":
            out[r["statId"]] = (r["statNm"], r["addr"])
    return out


def match_stations(sessions, master_rows, keco):
    """세션의 충전소를 공단 statId(KP000123)에 연결한다.

    1) 세션에 한전 충전소 번호가 있으면 KP + 6자리
    2) 한전 충전소 목록(번호·이름·주소)에서 이름(+주소)으로 번호를 찾아 KP + 6자리
    3) 공단 한전 충전소의 이름 또는 주소가 하나로 맞으면 그 statId
    """
    by_name, by_addr = defaultdict(set), defaultdict(set)
    for r in master_rows:
        sid = "KP%06d" % int(r["충전소 아이디"])
        by_name[norm_name(r["충전소명"])].add((sid, norm_address(r["충전소주소"])))
    keco_name, keco_addr = defaultdict(set), defaultdict(set)
    for sid, (name, addr) in keco.items():
        keco_name[norm_name(name)].add(sid)
        keco_addr[norm_address(addr)].add(sid)

    pairs = sessions[["station_name", "station_id", "address"]].drop_duplicates()
    mapping, how = {}, defaultdict(int)
    for name, station_id, addr in pairs.itertuples(index=False):
        key = (name, station_id, addr)
        sid = None
        if station_id and station_id.isdigit():
            sid, way = "KP%06d" % int(station_id), "id"
        if sid is None:
            cands = by_name.get(norm_name(name), set())
            if len(cands) > 1:
                cands = {c for c in cands if c[1] == norm_address(addr)} or cands
            if len(cands) == 1:
                sid, way = next(iter(cands))[0], "master_name"
        if sid is None or sid not in keco:
            alt = keco_name.get(norm_name(name), set())
            if len(alt) != 1:
                alt = keco_addr.get(norm_address(addr), set())
            if len(alt) == 1:
                sid, way = next(iter(alt)), "keco_name_or_address"
        if sid is not None and sid in keco:
            mapping[key] = sid
            how[way] += 1
        else:
            how["unmatched"] += 1
    sessions = sessions.copy()
    sessions["statId"] = [mapping.get(k) for k in zip(sessions["station_name"], sessions["station_id"],
                                                      sessions["address"])]
    return sessions, dict(how)


# ---------------------------------------------------------------------------- calendar
def holiday_set(years):
    import holidays
    return {d for d in holidays.KR(years=list(years))}


def hour_of_week(moments, holidays_):
    """요일(월=0)*24+시. 공휴일은 일요일(6)로 본다. moments: numpy datetime64[m] (한국 시각)."""
    days = moments.astype("datetime64[D]")
    dow = (days.astype(np.int64) + 3) % 7                       # 1970-01-01 = 목요일
    if holidays_:
        hol = np.isin(days, np.array(sorted(holidays_), dtype="datetime64[D]"))
        dow = np.where(hol, 6, dow)
    hour = ((moments - days).astype("timedelta64[m]").astype(np.int64) // 60)
    return (dow * 24 + hour).astype(np.int64)


def day_type_hour(how):
    """평일(0)/주말·공휴일(1) x 24시간 = 48칸."""
    return np.where(how // 24 >= 5, 1, 0) * 24 + how % 24


# ---------------------------------------------------------------------------- building
def _minute_index(series, origin):
    return ((series.values.astype("datetime64[m]") - origin).astype(np.int64))


def _concurrency(starts, ends, length):
    diff = np.zeros(length + 1, np.int32)
    np.add.at(diff, np.clip(starts, 0, length), 1)
    np.add.at(diff, np.clip(ends, 0, length), -1)
    return np.cumsum(diff[:-1])


def build(sessions, holidays_=None):
    """세션 표 -> 배포용 문서(dict)."""
    s = sessions
    origin = s["start"].min().to_datetime64().astype("datetime64[D]").astype("datetime64[m]")
    end_all = s["end"].max().to_datetime64().astype("datetime64[m]")
    length = int((end_all - origin).astype(np.int64)) + 1
    minutes = origin + np.arange(length).astype("timedelta64[m]")
    years = range(int(str(origin)[:4]), int(str(end_all)[:4]) + 2)
    holidays_ = holiday_set(years) if holidays_ is None else holidays_
    how = hour_of_week(minutes, holidays_)
    cell = day_type_hour(how)
    month = minutes.astype("datetime64[M]")
    month0 = month[0]
    month_idx = (month - month0).astype(np.int64)
    n_months = int(month_idx[-1]) + 1
    st, en = _minute_index(s["start"], origin), _minute_index(s["end"], origin)

    curves, station_doc = {}, {}
    station_from = length - STATION_WINDOW_DAYS * 1440
    for prof in PROFILES:
        sel = np.ones(len(s), bool) if prof == "ALL" else (s["fast"].values if prof == "DC_COMBO" else ~s["fast"].values)
        busy_total = np.zeros(length, np.float64)
        chargers_total = np.zeros(length, np.float64)
        cell_busy = defaultdict(lambda: np.zeros(48)); cell_obs = defaultdict(lambda: np.zeros(48))
        cell_full = defaultdict(lambda: np.zeros(48)); support = {}
        key = s["statId"].fillna("__" + s["station_name"]).values
        for station in np.unique(key[sel]):
            m = sel & (key == station)
            busy = _concurrency(st[m], en[m], length)
            # 월별로 세션이 있었던 충전기 수 = 그 달 운영 대수
            mon = month_idx[np.clip(st[m], 0, length - 1)]
            n_month = defaultdict(set)
            for mo, cid in zip(mon, s["charger_id"].values[m]):
                n_month[mo].add(cid)
            per_month = np.zeros(n_months)
            for mo, ids in n_month.items():
                per_month[mo] = len(ids)
            n = per_month[month_idx]
            active = n > 0
            busy = np.minimum(busy, n)
            busy_total[active] += busy[active]
            chargers_total[active] += n[active]
            if not str(station).startswith("KP"):
                continue
            w = active.copy(); w[:station_from] = False
            if w.sum() < 30 * 1440:                       # 최근 1년 중 운영 30일 미만이면 충전소 값 생략
                continue
            cell_obs[station] = np.bincount(cell[w], minlength=48) / 60.0
            cell_busy[station] = np.bincount(cell[w], (busy[w] / n[w]), minlength=48) / 60.0
            cell_full[station] = np.bincount(cell[w], (busy[w] >= n[w]).astype(float), minlength=48) / 60.0
            support[station] = int(((st[m] >= station_from)).sum())
        observed = chargers_total > 0
        occ_by_how = (np.bincount(how[observed], busy_total[observed], minlength=168)
                      / np.maximum(np.bincount(how[observed], chargers_total[observed], minlength=168), 1e-9))
        mean_occ = float(busy_total[observed].sum() / max(chargers_total[observed].sum(), 1e-9))
        curves[prof] = {"index": np.round(occ_by_how / max(mean_occ, 1e-9), 5).tolist(), "mean_occupancy": mean_occ}
        g_cell = np.array([occ_by_how[[d * 24 + h for d in (range(5) if t == 0 else (5, 6))]].mean()
                           for t in (0, 1) for h in range(24)])
        recent = observed.copy(); recent[:station_from] = False
        full_g = np.zeros(48); obs_g = np.zeros(48)
        for station in cell_obs:
            full_g += cell_full[station]; obs_g += cell_obs[station]
        g_full = full_g / np.maximum(obs_g, 1e-9)
        for station in cell_obs:
            o = cell_obs[station]
            occ = (cell_busy[station] + K_CELL_HOURS * g_cell) / (o + K_CELL_HOURS)
            full = (cell_full[station] + K_CELL_HOURS * g_full) / (o + K_CELL_HOURS)
            station_doc.setdefault(station, {})[prof] = {
                "occ": np.round(occ, 5).tolist(), "full": np.round(full, 5).tolist(),
                "support_log": round(math.log1p(support[station] / 100.0), 5)}
    return {"names": KEPCO_NAMES, "curves": curves, "stations": station_doc,
            "holidays": sorted(str(d) for d in holidays_),
            "period": [str(origin), str(end_all)], "station_window_days": STATION_WINDOW_DAYS}


# ---------------------------------------------------------------------------- lookup (training + serving)
class KepcoHistory:
    def __init__(self, doc):
        self.doc = doc
        self.holidays = {np.datetime64(d, "D") for d in doc["holidays"]}
        self.curve = {p: np.asarray(doc["curves"][p]["index"], np.float32) for p in PROFILES}
        self.stations = doc["stations"]

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def values(self, station_ids, profiles, anchors, horizons):
        """station_ids/profiles: 문자열 배열, anchors: datetime64[m] 한국 시각, horizons: 분."""
        anchors = np.asarray(anchors, "datetime64[m]")
        target = anchors + np.asarray(horizons).astype("timedelta64[m]")
        how_now = hour_of_week(anchors, self.holidays)
        how_t = hour_of_week(target, self.holidays)
        cell_t = day_type_hour(how_t)
        out = np.full((len(anchors), len(KEPCO_NAMES)), np.nan, np.float32)
        profiles = np.asarray(profiles)
        for p in PROFILES:
            m = profiles == p
            out[m, 0] = self.curve[p][how_now[m]]
            out[m, 1] = self.curve[p][how_t[m]]
        out[:, 4] = 0.0
        for i, (sid, p) in enumerate(zip(station_ids, profiles)):
            row = self.stations.get(str(sid).removeprefix("KECO:"), {}).get(p)
            if row is not None:
                out[i, 2] = row["occ"][cell_t[i]]
                out[i, 3] = row["full"][cell_t[i]]
                out[i, 4] = row["support_log"]
        return out


def build_from_files(zips, master_csv, charger_rows, out_path):
    import csv as _csv
    sessions, audit = load_sessions(zips)
    raw = Path(master_csv).read_bytes()
    master = list(_csv.DictReader(io.StringIO(_decode(raw))))
    keco = keco_kepco_stations(charger_rows)
    sessions, how = match_stations(sessions, master, keco)
    doc = build(sessions)
    matched = sessions["statId"].notna()
    doc["audit"] = audit | {"matching": how, "sessions_matched_share": float(matched.mean()),
                            "keco_kepco_stations": len(keco), "stations_with_history": len(doc["stations"])}
    Path(out_path).write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return doc
