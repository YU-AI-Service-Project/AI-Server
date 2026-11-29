"""Shared data access for the WattUp v10 experiments (ALL profile replay)."""
from pathlib import Path
import json
import numpy as np

CORE = ['totalCount', 'availableCount', 'chargingCount', 'otherCount', 'unknownCount', 'hourSin', 'hourCos',
        'dowSin', 'dowCos', 'profileIndex', 'availableRatio', 'chargingRatio', 'availableLag5', 'availableLag15',
        'availableLag30', 'chargingLag15', 'availableMean30', 'availableMin30', 'availableTrend30',
        'observedChanges30m', 'changesPerCharger30m', 'chargingElapsedMeanMin', 'chargingElapsedMaxMin',
        'chargingElapsedValidRatio', 'meanOutputKw', 'acSlowFraction', 'dcComboFraction']
EXTRA = ['availabilityLosses15', 'availabilityGains15', 'chargeStarts30', 'chargeEnds30', 'availableAgeMin',
         'availableAgeKnownFraction', 'chargingElapsedMin', 'recentChargingCount', 'longChargingCount']
INPUT = CORE + EXTRA                      # the 36 values Spring Boot already sends (v9 contract)
IX = {n: i for i, n in enumerate(INPUT)}
STEPS = range(1, 13)                      # 5..60 minutes
SPANS = {'train': ('2026-11-11', '2026-11-16'), 'tune': ('2026-11-16', '2026-11-17'),
         'calibrate': ('2026-11-17', '2026-11-18'), 'test': ('2026-11-18', '2026-11-20')}
TICK, STATION, STEP, CURRENT, LABEL = range(5)
SEED = 20261129


class Data:
    def __init__(self, root):
        root = Path(root)
        self.clock = np.load(root / 'clock.npy')
        self.good = np.load(root / 'collector_good.npy')
        self.stations = np.load(root / 'ALL_stations.npy')
        self.truth = np.load(root / 'ALL_truth.npy')
        self.usable = np.load(root / 'ALL_usable.npy')
        self.x = np.load(root / 'ALL_x36_f16.npy').astype(np.float32)
        hold = json.loads((root / 'v5_split_manifest.json').read_text(encoding='utf-8'))['holdout_stations']
        self.held = np.isin(self.stations, list(hold))
        self.bad = np.r_[0, np.cumsum(~self.good)]
        self.hour = (self.clock - self.clock.astype('datetime64[D]')).astype(int) // 60   # clock is KST
        self.day = self.clock.astype('datetime64[D]')
        self.block = self.hour // 4                                   # six 4-hour blocks

    def pairs(self, split, every_5min=False, stations=None, per_step=None, rng=None):
        """Anchor/target pairs with complete collection in between (same rule as v7-v9)."""
        start, end = np.array(SPANS[split], dtype='datetime64[m]')
        if stations is None:
            stations = np.ones(len(self.stations), bool) if split == 'test' else ~self.held
        out, weights = [], []
        for step in STEPS:
            ok = (self.clock[:-step] >= start) & (self.clock[step:] < end) & (self.bad[step + 1:] == self.bad[:-step - 1])
            if not every_5min:
                ok &= self.clock[:-step].astype(int) % 30 == 0
            ticks = np.flatnonzero(ok)
            a, s = np.nonzero(self.usable[ticks] & (self.truth[ticks + step] >= 0) & stations)
            t = ticks[a]
            y = self.truth[t + step, s].astype(np.int8)
            cur = self.truth[t, s].astype(np.int8)
            w = np.ones(len(y), np.float32)
            if per_step and len(y) > per_step:
                change = y != cur
                ch, st = np.flatnonzero(change), np.flatnonzero(~change)
                n_ch = min(len(ch), max(per_step // 3, per_step - len(st)))
                n_st = per_step - n_ch
                i = np.sort(np.r_[rng.choice(ch, n_ch, replace=False), rng.choice(st, n_st, replace=False)])
                w = np.where(change[i], len(ch) / max(n_ch, 1), len(st) / max(n_st, 1)).astype(np.float32)
                t, s, cur, y = t[i], s[i], cur[i], y[i]
            r = np.empty((len(y), 5), np.int32)
            r[:, TICK], r[:, STATION], r[:, STEP], r[:, CURRENT], r[:, LABEL] = t, s, step, cur, y
            out.append(r); weights.append(w)
        return np.concatenate(out), np.concatenate(weights)

    def inputs(self, rows):
        return self.x[rows[:, TICK], rows[:, STATION]]

    def available(self, rows):
        return self.x[rows[:, TICK], rows[:, STATION], IX['availableCount']].astype(int)


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - y) ** 2))
