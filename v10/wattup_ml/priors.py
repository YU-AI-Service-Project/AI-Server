"""Station history priors (per charger profile), computed only from days a row may know about.

The tables are shipped with each model, so Spring Boot keeps sending the same 36 inputs and
the AI server looks the priors up by profile, stationId and the 4-hour block of asOf.
"""
import json

import numpy as np

from wattup_ml.dataset import IX, PROFILE, TICK, STATION, PROFILE_NAMES

PRIOR_NAMES = ['stationFullRateBlock', 'stationFullRate', 'stationRecover30', 'stationLoseLast30',
               'stationStartsRateBlock', 'stationSupportHoursLog']
K_RATE, K_EVENT = 24.0, 12.0


class DailyCounts:
    """Per day x station x 4-hour block sufficient statistics for one profile."""

    def __init__(self, replay, p):
        self.days = np.unique(replay.day)
        D, S = len(self.days), len(replay.stations[p])
        di = np.searchsorted(self.days, replay.day)
        self.n = np.zeros((D, S, 6)); self.full = np.zeros((D, S, 6)); self.starts = np.zeros((D, S, 6))
        self.n0 = np.zeros((D, S)); self.r0 = np.zeros((D, S)); self.n1 = np.zeros((D, S)); self.l1 = np.zeros((D, S))
        truth = replay.truth[p]
        core, extra = replay.core[p], replay.extra[p]
        T = len(replay.clock)
        for t in range(T):
            if not replay.good[t]:
                continue
            k = truth[t] >= 0
            b = replay.block[t]
            total = np.asarray(core[t, :, IX['totalCount']], float)
            starts = np.asarray(extra[t, :, IX['chargeStarts30'] - core.shape[2]], float)
            avail = np.asarray(core[t, :, IX['availableCount']])
            self.n[di[t], k, b] += 1
            self.full[di[t], k & (truth[t] == 0), b] += 1
            self.starts[di[t], k, b] += np.divide(starts[k], total[k], out=np.zeros(k.sum()), where=total[k] > 0)
            u = t + 6
            if u < T and replay.day[u] == replay.day[t] and replay.bad[u + 1] == replay.bad[t]:
                ok = k & (truth[u] >= 0)
                z = ok & (truth[t] == 0)
                self.n0[di[t], z] += 1; self.r0[di[t], z & (truth[u] == 1)] += 1
                one = ok & (avail == 1)
                self.n1[di[t], one] += 1; self.l1[di[t], one & (truth[u] == 0)] += 1

    def tables(self, day_mask):
        m = np.asarray(day_mask, bool)
        n, full, st = self.n[m].sum(0), self.full[m].sum(0), self.starts[m].sum(0)
        n0, r0, n1, l1 = self.n0[m].sum(0), self.r0[m].sum(0), self.n1[m].sum(0), self.l1[m].sum(0)
        g = {'full': full.sum() / max(n.sum(), 1), 'start': st.sum() / max(n.sum(), 1),
             'rec': r0.sum() / max(n0.sum(), 1), 'lose': l1.sum() / max(n1.sum(), 1)}
        ns = n.sum(1)
        out = np.empty((n.shape[0], 6, len(PRIOR_NAMES)), np.float32)
        out[:, :, 0] = (full + K_RATE * g['full']) / (n + K_RATE)
        out[:, :, 1] = ((full.sum(1) + K_RATE * g['full']) / (ns + K_RATE))[:, None]
        out[:, :, 2] = ((r0 + K_EVENT * g['rec']) / (n0 + K_EVENT))[:, None]
        out[:, :, 3] = ((l1 + K_EVENT * g['lose']) / (n1 + K_EVENT))[:, None]
        out[:, :, 4] = (st + K_RATE * g['start']) / (n + K_RATE)
        out[:, :, 5] = np.log1p(ns / 12.0)[:, None]
        fallback = np.array([[g['full'], g['full'], g['rec'], g['lose'], g['start'], 0.0]] * 6, np.float32)
        return out, fallback


class Priors:
    def __init__(self, replay):
        self.replay = replay
        self.counts = [DailyCounts(replay, p) for p in range(len(PROFILE_NAMES))]

    def for_rows(self, rows, mode, train_end=None):
        """mode='lodo': leave the row's own day out (training rows, days < train_end); otherwise a date cutoff."""
        out = np.empty((len(rows), len(PRIOR_NAMES)), np.float32)
        for p, c in enumerate(self.counts):
            m = rows[:, PROFILE] == p
            if not m.any():
                continue
            r = rows[m]
            b = self.replay.block[r[:, TICK]]
            day = np.searchsorted(c.days, self.replay.day[r[:, TICK]])
            vals = np.empty((len(r), len(PRIOR_NAMES)), np.float32)
            if mode == 'lodo':
                base = c.days < np.datetime64(train_end)
                for k in np.unique(day):
                    mask = base.copy(); mask[k] = False
                    tab, _ = c.tables(mask)
                    sel = day == k
                    vals[sel] = tab[r[sel, STATION], b[sel]]
            else:
                tab, _ = c.tables(c.days < np.datetime64(mode))
                vals[:] = tab[r[:, STATION], b]
            out[m] = vals
        return out

    def export(self, path, cutoff=None):
        """Deployment table: all days (or days < cutoff) -> JSON keyed by profile/stationId."""
        doc = {'names': PRIOR_NAMES, 'blocks_hours': 4, 'profiles': {}}
        for p, c in enumerate(self.counts):
            mask = np.ones(len(c.days), bool) if cutoff is None else c.days < np.datetime64(cutoff)
            tab, fallback = c.tables(mask)
            doc['profiles'][PROFILE_NAMES[p]] = {
                'stations': {str(s): np.round(tab[i], 6).tolist() for i, s in enumerate(self.replay.stations[p])},
                'fallback': np.round(fallback, 6).tolist()}
        doc['days'] = [str(d) for d, k in zip(self.counts[0].days, mask) if k]
        path.write_text(json.dumps(doc), encoding='utf-8')
