"""Retrain a candidate, compare it with the production model on the newest untouched days, and gate promotion."""
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import tempfile

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from wattup_ml.dataset import (INPUT, IX, PROFILE_NAMES, PROFILE, TICK, STATION, STEP, CURRENT, LABEL, SEED,
                               Replay, brier)
from wattup_ml.priors import PRIOR_NAMES, Priors
from wattup_ml.kepco import KEPCO_NAMES, KepcoHistory
from wattup_ml.predictor import calibrated

FEATURE_VERSION = "daegu-eta-v9-events-37"       # unchanged request contract with Spring Boot
PARAMS = dict(objective="binary", learning_rate=.04, num_leaves=23, min_data_in_leaf=250, lambda_l2=35.,
              seed=SEED, num_threads=2, deterministic=True, force_col_wise=True, verbosity=-1, max_bin=127)
NO_DOW = [n for n in INPUT if n not in ("dowSin", "dowCos")]
VARIANTS = {"base": INPUT, "priors": INPUT + PRIOR_NAMES, "priors_nodow": NO_DOW + PRIOR_NAMES}
# 한전 장기 이력이 있을 때만 추가로 시험하는 후보
KEPCO_VARIANTS = {"priors_kepco": INPUT + PRIOR_NAMES + KEPCO_NAMES,
                  "priors_nodow_kepco": NO_DOW + PRIOR_NAMES + KEPCO_NAMES}
# Promotion gate on the test days (ALL profile, station-cluster bootstrap 95% intervals)
GATE = {"overall_must_improve": True, "now0_max_worsening": .002, "now1_max_worsening": .0005,
        "max_calibration_gap": .01, "min_test_rows": 50000}
KST = timezone(timedelta(hours=9))


def log(*a):
    print(datetime.now(KST).strftime("%H:%M:%S"), *a, flush=True)


class Design:
    def __init__(self, replay, priors, kepco=None):
        self.replay, self.priors, self.kepco = replay, priors, kepco
        self.cache = {}

    def matrix(self, rows, columns, prior_mode, train_end=None):
        x = self.replay.inputs(rows)
        cols = {n: x[:, IX[n]] for n in INPUT}
        if any(c in PRIOR_NAMES for c in columns):
            key = (id(rows), prior_mode)
            if key not in self.cache:
                self.cache[key] = self.priors.for_rows(rows, prior_mode, train_end)
            pv = self.cache[key]
            cols.update({n: pv[:, i] for i, n in enumerate(PRIOR_NAMES)})
        if any(c in KEPCO_NAMES for c in columns):
            key = (id(rows), "kepco")
            if key not in self.cache:
                ids = np.empty(len(rows), object); prof = np.empty(len(rows), object)
                for p, name in enumerate(PROFILE_NAMES):
                    m = rows[:, PROFILE] == p
                    ids[m] = self.replay.stations[p][rows[m, STATION]]
                    prof[m] = name
                self.cache[key] = self.kepco.values(ids, prof, self.replay.clock[rows[:, TICK]], 5 * rows[:, STEP])
            kv = self.cache[key]
            cols.update({n: kv[:, i] for i, n in enumerate(KEPCO_NAMES)})
        h = (5 * rows[:, STEP]).astype(np.float32)
        return np.column_stack([cols[c] for c in columns] + [h]).astype(np.float32)


def lookup_table(replay, spans):
    num = np.zeros((3, 4, 13, 6)); den = np.zeros((3, 4, 13, 6))
    for span in spans:
        r, _ = replay.pairs(span, fit_split=True, every_5min=True)
        a = np.minimum(replay.available(r), 3); b = replay.block[r[:, TICK]]
        np.add.at(den, (r[:, PROFILE], a, r[:, STEP], b), 1); np.add.at(num, (r[:, PROFILE], a, r[:, STEP], b), r[:, LABEL])
    coarse = num.sum(3, keepdims=True) / np.maximum(den.sum(3, keepdims=True), 1)
    return (num + 50 * coarse) / (den + 50)


def lookup_predict(table, replay, rows):
    return table[rows[:, PROFILE], np.minimum(replay.available(rows), 3), rows[:, STEP], replay.block[rows[:, TICK]]]


def fit_calibrators(raw, rows):
    out = {}
    for c in (0, 1):
        m = rows[:, CURRENT] == c
        h = (5 * rows[m, STEP]) / 60
        f = LogisticRegression(C=1., max_iter=1000).fit(np.column_stack([raw[m], h, raw[m] * h]), rows[m, LABEL])
        out[str(c)] = {"coefficients": f.coef_[0].tolist(), "intercept": float(f.intercept_[0])}
    return out


def segments(replay, rows):
    a = replay.available(rows)
    allp = rows[:, PROFILE] == 0
    return {"all": allp, "now0": allp & (a == 0), "now1": allp & (a == 1), "now2plus": allp & (a >= 2),
            "every_profile": np.ones(len(rows), bool)}


def bootstrap_diff(p1, p0, y, stations, mask, reps=400, seed=7):
    S = int(stations.max()) + 1
    e1 = np.bincount(stations[mask], (p1[mask] - y[mask]) ** 2, S)
    e0 = np.bincount(stations[mask], (p0[mask] - y[mask]) ** 2, S)
    n = np.bincount(stations[mask], minlength=S).astype(float)
    has = np.flatnonzero(n > 0)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(reps):
        i = rng.choice(has, len(has))
        draws.append((e1[i].sum() - e0[i].sum()) / n[i].sum())
    point = (e1.sum() - e0.sum()) / n.sum()
    return {"diff": float(point), "ci95": [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))],
            "relative": float(point / max(e0.sum() / n.sum(), 1e-12))}


class Scorer:
    """Score rows with a model folder (v9 or v10 card) using replay inputs and priors known before `cutoff`."""

    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.dir = model_dir
        self.card = json.loads((model_dir / "model_card.json").read_text(encoding="utf-8"))
        self.model = lgb.Booster(model_file=str(model_dir / self.card["model_file"]))
        self.columns = self.card["features"][:-1]

    def __call__(self, design, rows, cutoff):
        if self.card.get("kepco_file") and any(c in KEPCO_NAMES for c in self.columns):
            design = Design(design.replay, design.priors, KepcoHistory.load(self.dir / self.card["kepco_file"]))
        x = design.matrix(rows, self.columns, cutoff)
        raw = self.model.predict(x, raw_score=True, num_threads=2)
        return calibrated(raw, 5 * rows[:, STEP], rows[:, CURRENT], self.card["calibrators"])


def retrain(replay_dir, event_dir, out_dir, production_dir=None, per_step=25000, kepco_file=None):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    replay = Replay(replay_dir, event_dir)
    splits = replay.auto_splits()
    log("splits", splits.as_dict())
    priors = Priors(replay)
    kepco = KepcoHistory.load(kepco_file) if kepco_file else None
    design = Design(replay, priors, kepco)
    variants = VARIANTS | (KEPCO_VARIANTS if kepco else {})
    rng = np.random.default_rng(SEED)
    train, w = replay.pairs(splits.train, True, every_5min=True, per_step=per_step, rng=rng)
    tune, _ = replay.pairs(splits.tune, True)
    calib, _ = replay.pairs(splits.calibrate, True)
    log("rows", len(train), len(tune), len(calib))
    table = lookup_table(replay, (splits.train, splits.tune, splits.calibrate))
    tseg = segments(replay, tune)
    look = {k: brier(lookup_predict(table, replay, tune)[m], tune[m, LABEL]) for k, m in tseg.items()}

    tune_cut = str(splits.tune[0]); calib_cut = str(splits.calibrate[0]); test_cut = str(splits.test[0])
    candidates, models = {}, {}
    for name, cols in variants.items():
        xt = design.matrix(train, cols, "lodo", train_end=tune_cut)
        xv = design.matrix(tune, cols, tune_cut)
        ds = lgb.Dataset(xt, train[:, LABEL], weight=w / w.mean(), feature_name=cols + ["horizonMinutes"])
        dv = lgb.Dataset(xv, tune[:, LABEL], reference=ds)
        m = lgb.train(PARAMS, ds, num_boost_round=900, valid_sets=[dv], callbacks=[lgb.early_stopping(40, verbose=False)])
        p = m.predict(xv, num_threads=2)
        sb = {k: brier(p[mask], tune[mask, LABEL]) for k, mask in tseg.items()}
        candidates[name] = {"tune_brier": sb, "best_iteration": m.best_iteration,
                            "relative_to_lookup": float(np.mean([sb[k] / look[k] for k in ("all", "now0", "now1")]))}
        models[name] = (m, cols)
        log("candidate", name, candidates[name])
    winner = min(candidates, key=lambda k: candidates[k]["relative_to_lookup"])
    model, cols = models[winner]
    cal = fit_calibrators(model.predict(design.matrix(calib, cols, calib_cut), raw_score=True, num_threads=2), calib)

    uses_kepco = any(c in KEPCO_NAMES for c in cols)
    version = ("wattup-eta-v11-" if uses_kepco else "wattup-eta-v10-") + datetime.now(KST).strftime("%Y%m%d%H%M")
    model.save_model(str(out_dir / "model.txt"))
    priors.export(out_dir / "station_priors.json")          # deployment: all collected days
    extra = {}
    if uses_kepco:
        (out_dir / "kepco_history.json").write_text(json.dumps(kepco.doc, ensure_ascii=False), encoding="utf-8")
        extra = {"kepco_file": "kepco_history.json", "kepco_period": kepco.doc.get("period")}
    card = {"model_version": version, "model_file": "model.txt", "features": cols + ["horizonMinutes"],
            "input_features": INPUT, "feature_version": FEATURE_VERSION, "priors_file": "station_priors.json",
            "profiles": {p: i for i, p in enumerate(PROFILE_NAMES)}, "max_state_age_seconds": 450,
            "calibrators": cal, "variant": winner, "trained_through": test_cut,
            "data_sha256": replay.audit.get("source_zip_sha256"), "production_ready": False, **extra}
    (out_dir / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")

    # ------------------------------------------------ single pass on the newest days
    test, _ = replay.pairs(splits.test, False)
    y = test[:, LABEL]
    seg = segments(replay, test)
    held = np.zeros(len(test), bool)
    for p in range(3):
        m = test[:, PROFILE] == p
        held[m] = replay.held[p][test[m, STATION]]
    scored = {"lookup": lookup_predict(table, replay, test), "candidate": Scorer(out_dir)(design, test, test_cut)}
    if production_dir:
        scored["production"] = Scorer(production_dir)(design, test, test_cut)
    station_key = test[:, PROFILE] * 100000 + test[:, STATION]
    report = {"version": version, "splits": splits.as_dict(), "candidates": candidates, "winner": winner,
              "tune_lookup": look, "test_rows": {k: int(m.sum()) for k, m in seg.items()},
              "test_positive_rate": {k: float(y[m].mean()) for k, m in seg.items() if m.any()}, "test": {}}
    for k, p in scored.items():
        r = {"brier": {s: brier(p[m], y[m]) for s, m in seg.items()},
             "brier_heldout_stations": {s: brier(p[m & held], y[m & held]) for s, m in seg.items()},
             "mean_prediction_all": float(p[seg["all"]].mean())}
        n0, n1 = seg["now0"], seg["now1"]
        if n0.any() and 0 < y[n0].mean() < 1:
            r["ap_soon_free_now0"] = float(average_precision_score(y[n0], p[n0]))
        if n1.any() and 0 < y[n1].mean() < 1:
            r["ap_loss_now1"] = float(average_precision_score(1 - y[n1], 1 - p[n1]))
        report["test"][k] = r
    ref = "production" if "production" in scored else "lookup"
    report["candidate_minus_" + ref] = {s: bootstrap_diff(scored["candidate"], scored[ref], y, station_key, m)
                                        for s, m in seg.items() if s != "every_profile"}
    report["candidate_minus_lookup"] = {s: bootstrap_diff(scored["candidate"], scored["lookup"], y, station_key, m)
                                        for s, m in seg.items() if s != "every_profile"}
    # decision layer: thresholds fixed on the calibration day, applied once to the test days (ALL profile)
    cal_scores = {"candidate": Scorer(out_dir)(design, calib, calib_cut)}
    if production_dir:
        cal_scores["production"] = Scorer(production_dir)(design, calib, calib_cut)
    report["decision_layer"] = decision_layer(replay, calib, cal_scores, test, scored)
    report["gate"] = gate(report, ref, splits.mode, y[seg["all"]].mean())
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log("gate", report["gate"])
    return report


def decision_layer(replay, calib, cal_scores, test, test_scores, caution_share=.05, soon_free_precision=.6):
    """'주의' = currently available but in the riskiest 5% (calibration day); '곧 빌 가능성' = 0 free but p high."""
    ac, at = replay.available(calib), replay.available(test)
    yc, yt = calib[:, LABEL], test[:, LABEL]
    allc, allt = calib[:, PROFILE] == 0, test[:, PROFILE] == 0
    out = {"currently_available_false_go": float(1 - yt[allt & (at >= 1)].mean())}
    for k, pc in cal_scores.items():
        pt = test_scores[k]
        one_c, zero_c = allc & (ac >= 1), allc & (ac == 0)
        caution = float(np.quantile(pc[one_c], caution_share))
        order = np.argsort(-pc[zero_c]); hits = np.cumsum(yc[zero_c][order]) / np.arange(1, zero_c.sum() + 1)
        good = np.flatnonzero(hits >= soon_free_precision)
        soon = float(pc[zero_c][order][good.max()]) if len(good) else 1.01
        one, zero = allt & (at >= 1), allt & (at == 0)
        flag1, flag0 = one & (pt <= caution), zero & (pt >= soon)
        out[k] = {"caution_threshold": caution, "caution_share_of_available": float(flag1.sum() / one.sum()),
                  "caution_catches_losses": float((1 - yt[flag1]).sum() / max((1 - yt[one]).sum(), 1)),
                  "false_go_after_caution": float(1 - yt[one & ~flag1].mean()),
                  "soon_free_threshold": soon, "soon_free_flagged": int(flag0.sum()),
                  "soon_free_precision": float(yt[flag0].mean()) if flag0.any() else None,
                  "soon_free_recall": float(yt[flag0].sum() / max(yt[zero].sum(), 1))}
    return out


def gate(report, ref, mode, actual_rate):
    d = report["candidate_minus_" + ref]
    lookup = report["candidate_minus_lookup"]
    cand = report["test"]["candidate"]
    checks = {
        "enough_test_rows": report["test_rows"]["all"] >= GATE["min_test_rows"],
        "beats_lookup_baseline": lookup["all"]["ci95"][1] < 0,
        "overall_better_than_" + ref: d["all"]["ci95"][1] < 0,
        "now0_not_worse": d["now0"]["ci95"][1] < GATE["now0_max_worsening"],
        "now1_not_worse": d["now1"]["ci95"][1] < GATE["now1_max_worsening"],
        "calibrated": abs(cand["mean_prediction_all"] - actual_rate) < GATE["max_calibration_gap"],
        "standard_history": mode == "standard",
    }
    checks = {k: bool(v) for k, v in checks.items()}
    hard = [k for k in checks if k != "standard_history"]
    return {"checks": checks, "passed_quality": all(checks[k] for k in hard), "mode": mode,
            "promote": all(checks.values()),
            "note": "bootstrap mode (<16 complete days): passes quality but needs --allow-bootstrap" if mode != "standard" else ""}
