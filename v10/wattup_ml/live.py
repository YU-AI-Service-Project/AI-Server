"""Live quality: compare predictions the backend actually served with the state later observed."""
import zipfile

import numpy as np
import pandas as pd

from wattup_ml.dataset import PROFILE_NAMES


def live_quality(replay, zip_path, since=None):
    with zipfile.ZipFile(zip_path) as z:
        if "export/prediction_samples.csv" not in z.namelist():
            return {"available": False}
        s = pd.read_csv(z.open("export/prediction_samples.csv"), dtype={"statId": str})
    if not len(s):
        return {"available": True, "rows": 0}
    t = pd.to_datetime(s.forecast_at.astype(str), format="%Y%m%d%H%M%S").to_numpy("datetime64[m]")
    tick = np.searchsorted(replay.clock, t)
    exact = (tick < len(replay.clock)) & (replay.clock[np.minimum(tick, len(replay.clock) - 1)] == t)
    y = np.full(len(s), -1)
    for p, name in enumerate(PROFILE_NAMES):
        index = {sid: i for i, sid in enumerate(replay.stations[p])}
        m = (s.profile.to_numpy() == name) & exact
        st = np.array([index.get(x, -1) for x in s.statId[m]], dtype=np.int64)
        ok = st >= 0
        rows = np.flatnonzero(m)[ok]
        y[rows] = replay.truth[p][tick[rows], st[ok]]
    s = s.assign(actual=y)
    s = s[s.actual >= 0]
    out = {"available": True, "matched_rows": int(len(s)), "by_model": {}}
    for v, g in s.groupby("model_version"):
        out["by_model"][v] = {"rows": int(len(g)), "brier": float(((g.probability - g.actual) ** 2).mean()),
                              "mean_prediction": float(g.probability.mean()), "actual_rate": float(g.actual.mean())}
    return out
