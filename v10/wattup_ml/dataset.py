"""Replay arrays (all charger profiles), automatic chronological splits and pair sampling."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np

from wattup_ml.observation_builder import NAMES, PROFILES
from wattup_ml.event_features import EXTRA

INPUT = NAMES + EXTRA                       # the 36 values Spring Boot sends (feature version daegu-eta-v9-events-37)
IX = {n: i for i, n in enumerate(INPUT)}
PROFILE_NAMES = tuple(PROFILES)
STEPS = range(1, 13)                        # 5..60 minutes ahead
PROFILE, TICK, STATION, STEP, CURRENT, LABEL = range(6)
SEED = 20261129
HOLDOUT_PERCENT = 15                         # stations never used for fitting, re-checked every retrain


def is_holdout(station_id):
    return hashlib.sha256(str(station_id).encode()).digest()[0] % 100 < HOLDOUT_PERCENT


@dataclass
class Splits:
    train: tuple
    tune: tuple
    calibrate: tuple
    test: tuple
    mode: str

    def as_dict(self):
        return {k: [str(v[0]), str(v[1])] for k, v in vars(self).items() if k != 'mode'} | {'mode': self.mode}


class Replay:
    def __init__(self, replay_dir, event_dir):
        replay_dir, event_dir = Path(replay_dir), Path(event_dir)
        self.audit = json.loads((replay_dir / 'data_audit.json').read_text(encoding='utf-8'))
        self.clock = np.load(replay_dir / 'clock.npy')
        self.good = np.load(replay_dir / 'collector_good.npy')
        self.stations = [np.load(replay_dir / f'{p}_stations.npy') for p in PROFILE_NAMES]
        self.core = [np.load(replay_dir / f'{p}_features.npy', mmap_mode='r') for p in PROFILE_NAMES]
        self.extra = [np.load(event_dir / f'{p}_events.npy', mmap_mode='r') for p in PROFILE_NAMES]
        self.truth = [np.load(replay_dir / f'{p}_truth.npy') for p in PROFILE_NAMES]
        self.usable = [np.load(replay_dir / f'{p}_usable.npy') for p in PROFILE_NAMES]
        self.held = [np.array([is_holdout(s) for s in ids]) for ids in self.stations]
        self.bad = np.r_[0, np.cumsum(~self.good)]
        self.day = self.clock.astype('datetime64[D]')
        self.hour = (self.clock - self.day).astype(int) // 60          # clock is Korea time
        self.block = self.hour // 4

    # ------------------------------------------------------------------ splits
    def complete_days(self, min_share=.8):
        days, counts = np.unique(self.day, return_counts=True)
        good = np.array([self.good[self.day == d].mean() for d in days])
        # the first and last calendar day may be partial; keep them if mostly collected
        return days[(good >= min_share) & (counts >= 72)]

    def auto_splits(self, test_days=7, min_train_days=3):
        days = self.complete_days()
        if len(days) >= test_days + 2 + 7:
            n_test, mode = test_days, 'standard'
        elif len(days) >= 2 + 2 + min_train_days:
            n_test, mode = 2, 'bootstrap'          # too little history; promotion needs --allow-bootstrap
        else:
            raise ValueError(f'INSUFFICIENT_DAYS: {len(days)} complete days')
        one = np.timedelta64(1, 'D')
        test0 = days[-n_test]
        cal0, tune0 = test0 - one, test0 - 2 * one
        return Splits(train=(days[0], tune0), tune=(tune0, cal0), calibrate=(cal0, test0),
                      test=(test0, days[-1] + one), mode=mode)

    # ------------------------------------------------------------------ pairs
    def pairs(self, span, fit_split, every_5min=False, per_step=None, rng=None, profiles=(0, 1, 2)):
        """Anchor/target pairs whose collection is complete from anchor to target (v7-v9 rule)."""
        start, end = (np.datetime64(span[0], 'm'), np.datetime64(span[1], 'm'))
        rows, weights = [], []
        for p in profiles:
            station_ok = ~self.held[p] if fit_split else np.ones(len(self.stations[p]), bool)
            for step in STEPS:
                ok = (self.clock[:-step] >= start) & (self.clock[step:] < end) & (self.bad[step + 1:] == self.bad[:-step - 1])
                if not every_5min:
                    ok &= self.clock[:-step].astype(int) % 30 == 0
                ticks = np.flatnonzero(ok)
                if not len(ticks):
                    continue
                a, s = np.nonzero(self.usable[p][ticks] & (self.truth[p][ticks + step] >= 0) & station_ok)
                t = ticks[a]
                y = self.truth[p][t + step, s].astype(np.int8)
                cur = self.truth[p][t, s].astype(np.int8)
                w = np.ones(len(y), np.float32)
                if per_step and len(y) > per_step:
                    change = y != cur
                    ch, st = np.flatnonzero(change), np.flatnonzero(~change)
                    n_ch = min(len(ch), max(per_step // 3, per_step - len(st)))
                    n_st = per_step - n_ch
                    i = np.sort(np.r_[rng.choice(ch, n_ch, replace=False), rng.choice(st, n_st, replace=False)])
                    w = np.where(change[i], len(ch) / max(n_ch, 1), len(st) / max(n_st, 1)).astype(np.float32)
                    t, s, cur, y = t[i], s[i], cur[i], y[i]
                r = np.empty((len(y), 6), np.int32)
                r[:, PROFILE], r[:, STEP] = p, step
                r[:, TICK], r[:, STATION], r[:, CURRENT], r[:, LABEL] = t, s, cur, y
                rows.append(r); weights.append(w)
        if not rows:
            return np.empty((0, 6), np.int32), np.empty(0, np.float32)
        return np.concatenate(rows), np.concatenate(weights)

    def inputs(self, rows):
        out = np.empty((len(rows), len(INPUT)), np.float32)
        for p in range(len(PROFILE_NAMES)):
            m = rows[:, PROFILE] == p
            out[m, :len(NAMES)] = self.core[p][rows[m, TICK], rows[m, STATION]]
            out[m, len(NAMES):] = self.extra[p][rows[m, TICK], rows[m, STATION]]
        return out

    def available(self, rows):
        out = np.empty(len(rows), np.int32)
        for p in range(len(PROFILE_NAMES)):
            m = rows[:, PROFILE] == p
            out[m] = self.core[p][rows[m, TICK], rows[m, STATION], IX['availableCount']]
        return out


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - y) ** 2)) if len(y) else None
