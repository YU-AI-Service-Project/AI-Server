"""Arrival-time availability predictor. Serves v9 cards and v10 cards (station priors) with one contract.

Spring Boot keeps sending feature version daegu-eta-v9-events-37 (36 inputs). A v10 model may use a
subset of those inputs plus station priors that ship with the model, so the backend never changes
when a retrained model is promoted.
"""
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np

from wattup_ml.kepco import KEPCO_NAMES, KepcoHistory

KST = timezone(timedelta(hours=9))
COUNT_FIELDS = ("totalCount", "availableCount", "chargingCount", "otherCount", "unknownCount")


def timestamp(value):
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError):
        raise ValueError("INVALID_TIMESTAMP") from None
    if moment.utcoffset() is None:
        raise ValueError("TIMEZONE_OFFSET_REQUIRED")
    return moment


def forecast_grid(as_of, request_time, eta_seconds, max_age):
    observed = timestamp(as_of)
    age = (request_time - observed).total_seconds()
    if age < 0:
        raise ValueError("FEATURE_TIME_AFTER_REQUEST")
    if age > max_age:
        raise ValueError("STALE_FEATURES")
    if isinstance(eta_seconds, bool) or not isinstance(eta_seconds, (int, float)) or not math.isfinite(eta_seconds) or eta_seconds < 0:
        raise ValueError("INVALID_ETA_SECONDS")
    lead = age + eta_seconds
    if lead > 3600:
        raise ValueError("HORIZON_UNSUPPORTED")
    upper = max(5, 5 * math.ceil(lead / 300))
    lower = max(5, 5 * math.floor(lead / 300))
    fraction = (lead / 60 - lower) / (upper - lower) if upper != lower else 0.
    arrival = request_time + timedelta(seconds=eta_seconds)
    timing = {
        "asOf": observed.isoformat(), "requestAt": request_time.isoformat(),
        "requestedArrivalAt": arrival.isoformat(), "forecastAt": (observed + timedelta(minutes=upper)).isoformat(),
        "forecastWindowStart": (observed + timedelta(minutes=lower)).isoformat(),
        "horizonMinutes": upper, "etaSeconds": float(eta_seconds),
        "forecastRoundingSeconds": (observed + timedelta(minutes=upper) - arrival).total_seconds(),
        "featureAgeSeconds": age,
    }
    return lower, upper, fraction, timing, observed


def calibration_input(raw, horizon_minutes):
    h = np.asarray(horizon_minutes, float) / 60
    return np.column_stack([raw, h, raw * h])


def calibrated(raw, horizon_minutes, current_available, calibrators):
    out = np.empty(len(raw))
    for c in (0, 1):
        keep = np.asarray(current_available) == c
        cfg = calibrators[str(c)]
        z = calibration_input(raw[keep], np.asarray(horizon_minutes)[keep]) @ np.asarray(cfg["coefficients"]) + cfg["intercept"]
        out[keep] = 1 / (1 + np.exp(-np.clip(z, -700, 700)))
    return out


class ArrivalPredictor:
    def __init__(self, model_dir):
        root = Path(model_dir)
        self.root = root
        self.card = json.loads((root / "model_card.json").read_text(encoding="utf-8"))
        self.model = lgb.Booster(model_file=str(root / self.card["model_file"]))
        if self.model.feature_name() != self.card["features"] or self.card["features"][-1] != "horizonMinutes":
            raise ValueError("MODEL_FEATURE_SCHEMA_MISMATCH")
        # v9 cards: every model column is a request input. v10 cards list request inputs separately.
        self.input_names = self.card.get("input_features", self.card["features"][:-1])
        self.priors = None
        if self.card.get("priors_file"):
            doc = json.loads((root / self.card["priors_file"]).read_text(encoding="utf-8"))
            self.prior_names = doc["names"]
            self.priors = doc["profiles"]
        # v11 cards: 한전 장기 이력 특징(대구 수요 곡선·한전 충전소 패턴)을 모델과 함께 배포
        self.kepco = KepcoHistory.load(root / self.card["kepco_file"]) if self.card.get("kepco_file") else None
        self.columns = self.card["features"][:-1]

    def version(self):
        return {"modelVersion": self.card["model_version"], "featureVersion": self.card["feature_version"]}

    def request_values(self, features, profile):
        raw = [features.get(name) for name in [*self.input_names, "coverageLast30m", "historyKnown30m"]]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in raw):
            raise ValueError("INPUT_INCOMPLETE")
        if raw[-2:] != [1, 1] or self.card["profiles"].get(profile, -1) != features.get("profileIndex"):
            raise ValueError("INPUT_INCOMPLETE")
        total, available, charging, other, unknown = [features[name] for name in COUNT_FIELDS]
        if (any(value < 0 or value % 1 for value in (total, available, charging, other, unknown))
                or total == 0 or unknown != 0 or total != available + charging + other):
            raise ValueError("INPUT_INCOMPLETE")
        return dict(zip(self.input_names, raw[:-2]))

    def prior_values(self, station, profile, observed):
        if self.priors is None:
            return {}
        table = self.priors[profile]
        key = station.removeprefix("KECO:")
        block = observed.astimezone(KST).hour // 4
        row = table["stations"].get(key, table["fallback"])[block]
        return dict(zip(self.prior_names, row))

    def kepco_values(self, station, profile, observed, horizon_minutes):
        if self.kepco is None:
            return {}
        anchor = np.datetime64(observed.astimezone(KST).replace(tzinfo=None), "m")
        row = self.kepco.values([station], [profile], np.array([anchor]), np.array([horizon_minutes]))[0]
        return dict(zip(KEPCO_NAMES, row.tolist()))

    def predict_batch(self, request):
        if request.get("featureVersion") != self.card["feature_version"]:
            raise ValueError("FEATURE_VERSION_MISMATCH")
        items = request.get("items", [])
        if not 1 <= len(items) <= 10:
            raise ValueError("BATCH_SIZE_OUT_OF_RANGE")
        ids = [item.get("requestItemId") for item in items]
        if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("INVALID_OR_DUPLICATE_REQUEST_ITEM_ID")
        requested = timestamp(request["requestAt"])
        output, matrix, current, scores = [], [], [], []
        for item in items:
            station = item["stationId"]
            entry = {
                "requestItemId": item["requestItemId"],
                "stationId": station if station.startswith("KECO:") else f"KECO:{station}",
                "profile": item["profile"],
                "etaGeneratedAt": item.get("etaGeneratedAt"), "roadDistanceM": item.get("roadDistanceM"),
                "status": "OK", "probability": None, **self.version(),
            }
            output.append(entry)
            try:
                lower, upper, fraction, timing, observed = forecast_grid(
                    item["asOf"], requested, item["etaSeconds"], self.card["max_state_age_seconds"])
                values = self.request_values(item["features"], item["profile"])
                values.update(self.prior_values(station, item["profile"], observed))
            except ValueError as err:
                entry["status"] = str(err)
                continue
            entry.update(timing)

            def row_for(horizon):
                v = values | self.kepco_values(station, item["profile"], observed, horizon)
                return [v[name] for name in self.columns]

            lo = len(matrix)
            matrix.append([*row_for(lower), lower]); current.append(values["availableCount"] >= 1)
            hi = lo
            if upper != lower:
                hi = len(matrix)
                matrix.append([*row_for(upper), upper]); current.append(values["availableCount"] >= 1)
            scores.append((entry, lo, hi, fraction))
        if matrix:
            x = np.asarray(matrix, dtype=np.float32)
            raw = self.model.predict(x, raw_score=True, num_threads=2)
            p = calibrated(raw, x[:, -1], np.asarray(current, int), self.card["calibrators"])
            for entry, lo, hi, fraction in scores:
                entry["probability"] = float(p[lo] + (p[hi] - p[lo]) * fraction)
        return {"requestId": request.get("requestId"), **self.version(), "items": output}
