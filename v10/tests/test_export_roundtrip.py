"""Round trip: ev_data ZIP -> emulated Spring Boot MySQL tables (+ unchanged repeats) -> exporter -> same states.

Run: python -m tests.test_export_roundtrip path/to/ev_data_1119.zip [--replay]
"""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from wattup_ml import observation_builder as ob
from wattup_ml.export_mysql import build_zip

KST = pd.Timedelta(hours=9)


def utc(series):
    return pd.to_datetime(series, format="%Y%m%d%H%M%S", errors="coerce") - KST


class FrameSource:
    """Tables shaped like the Spring Boot schema, rebuilt from an existing export."""

    def __init__(self, zip_path, repeat_share=.2, seed=1):
        c, e, l = ob.load_export(zip_path)
        self.c = pd.DataFrame({"statId": c.statId, "chgerId": c.chgerId, "statNm": c.statNm, "addr": c.addr,
                               "lat": c.lat.astype(float), "lng": c.lng.astype(float), "chgerType": c.chgerType,
                               "output": c.output, "limited": c.limitYn.eq("Y").astype(int),
                               "deleted": c.delYn.eq("Y").astype(int), "first_seen": utc(c.first_seen),
                               "last_seen": utc(c.last_seen), "charger_id": np.arange(len(c))})
        runs = l.groupby(["api", "started_at"], sort=False).agg(
            completed_at=("finished_at", "max"), total=("total_count", "max")).reset_index()
        runs = runs.sort_values("started_at", kind="stable").reset_index(drop=True)
        runs["run_id"] = np.arange(1, len(runs) + 1)
        self.r = pd.DataFrame({"run_id": runs.run_id, "run_type": np.where(runs.api.eq("info"), "STATUS_FULL", "STATUS_DELTA"),
                               "status": "SUCCEEDED", "started_at": utc(runs.started_at), "completed_at": utc(runs.completed_at),
                               "provider_total_count": pd.to_numeric(runs.total), "received_records": 0, "error_code": None})
        rid = {(a, s): i for a, s, i in zip(runs.api, runs.started_at, runs.run_id)}
        self.p = pd.DataFrame({"run_id": [rid[(a, s)] for a, s in zip(l.api, l.started_at)],
                               "page_number": pd.to_numeric(l.page).astype(int),
                               "status": np.where(l.ok.eq("1"), "SUCCEEDED", "FAILED"),
                               "provider_total_count": pd.to_numeric(l.total_count),
                               "received_records": pd.to_numeric(l.n_items).fillna(0).astype(int),
                               "completed_at": utc(l.finished_at), "error_code": l.error})
        cid = {(s, g): i for s, g, i in zip(c.statId, c.chgerId, range(len(c)))}
        e = e.assign(order=pd.to_numeric(e.id)).sort_values("order")
        rng = np.random.default_rng(seed)
        obs = []
        for row in e.itertuples():
            base = (cid[(row.statId, row.chgerId)], row.stat, utc(pd.Series([row.statUpdDt])).iloc[0],
                    utc(pd.Series([row.nowTsdt])).iloc[0], rid[(row.source, row.collected_at)])
            obs.append((2 * row.order, *base))
            if rng.random() < repeat_share:          # an unchanged reading in the same run
                obs.append((2 * row.order + 1, *base))
        self.obs = obs
        self.n_repeats = len(obs) - len(e)

    def chargers(self): return self.c
    def runs(self): return self.r
    def pages(self): return self.p
    def observations(self):
        for o in self.obs:
            yield (o[0], o[1], o[2], None if pd.isna(o[3]) else o[3], None if pd.isna(o[4]) else o[4], o[5])


def comparable(zip_path):
    c, e, runs, audit = ob.prepare_events(*ob.load_export(zip_path))
    cols = ["statId", "chgerId", "prev_stat", "stat", "statUpdDt", "nowTsdt", "collected_at", "source"]
    ev = e[cols].fillna("").astype(str).sort_values(cols).reset_index(drop=True)
    rr = runs[["api", "started_at", "complete"]].sort_values(["api", "started_at"]).reset_index(drop=True)
    return ev, rr, audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", type=Path)
    ap.add_argument("--replay", action="store_true", help="also rebuild the state replay and compare labels")
    a = ap.parse_args()
    src = FrameSource(a.zip)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "export.zip"
        stats = build_zip(src, out)
        ev0, r0, a0 = comparable(a.zip)
        ev1, r1, a1 = comparable(out)
        assert ev0.equals(ev1), "status events differ"
        assert r0.equals(r1), "collection completeness differs"
        result = {"export": stats, "repeats_folded": src.n_repeats, "events": len(ev1),
                  "complete_runs": int(r1.complete.sum()), "incomplete_runs": int((~r1.complete).sum())}
        if a.replay:
            ob.build(a.zip, Path(tmp) / "r0"); ob.build(out, Path(tmp) / "r1")
            for p in ob.PROFILES:
                assert np.array_equal(np.load(Path(tmp) / "r0" / f"{p}_truth.npy"), np.load(Path(tmp) / "r1" / f"{p}_truth.npy"))
            result["replay_labels_identical"] = True
        print("ROUNDTRIP_OK", result)


if __name__ == "__main__":
    main()
