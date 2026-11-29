"""Station-level history priors, computed only from days strictly allowed for each row.

The AI server ships these tables with the model, so Spring Boot keeps sending the
same 36 v9 inputs; the server looks priors up by stationId and hour block.
"""
import numpy as np
from common import IX

PRIOR_NAMES = ['stationFullRateBlock', 'stationFullRate', 'stationRecover30', 'stationLoseLast30',
               'stationStartsRateBlock', 'stationSupportHoursLog']
K_RATE, K_EVENT = 24.0, 12.0          # smoothing strength in 5-minute ticks / transition samples


class DailyCounts:
    def __init__(self, d):
        days = np.unique(d.day)
        self.days = days
        D, S, B = len(days), len(d.stations), 6
        di = np.searchsorted(days, d.day)
        self.n = np.zeros((D, S, B)); self.full = np.zeros((D, S, B)); self.starts = np.zeros((D, S, B))
        self.n0 = np.zeros((D, S)); self.r0 = np.zeros((D, S)); self.n1 = np.zeros((D, S)); self.l1 = np.zeros((D, S))
        total = d.x[:, :, IX['totalCount']]
        starts = d.x[:, :, IX['chargeStarts30']]
        avail = d.x[:, :, IX['availableCount']]
        for t in range(len(d.clock)):
            if not d.good[t]:
                continue
            k = d.truth[t] >= 0
            b = d.block[t]
            self.n[di[t], k, b] += 1
            self.full[di[t], k & (d.truth[t] == 0), b] += 1
            self.starts[di[t], k, b] += np.divide(starts[t, k], total[t, k], out=np.zeros(k.sum()), where=total[t, k] > 0)
            u = t + 6
            if u < len(d.clock) and d.day[u] == d.day[t] and d.bad[u + 1] == d.bad[t]:
                ok = k & (d.truth[u] >= 0)
                z = ok & (d.truth[t] == 0)
                self.n0[di[t], z] += 1; self.r0[di[t], z & (d.truth[u] == 1)] += 1
                one = ok & (avail[t] == 1)
                self.n1[di[t], one] += 1; self.l1[di[t], one & (d.truth[u] == 0)] += 1

    def tables(self, day_mask):
        """Smoothed prior tables using only the days in day_mask -> array (S, 6 blocks, len(PRIOR_NAMES))."""
        m = np.asarray(day_mask, bool)
        n, full, st = self.n[m].sum(0), self.full[m].sum(0), self.starts[m].sum(0)
        n0, r0, n1, l1 = self.n0[m].sum(0), self.r0[m].sum(0), self.n1[m].sum(0), self.l1[m].sum(0)
        g_full = full.sum() / max(n.sum(), 1)
        g_start = st.sum() / max(n.sum(), 1)
        g_rec = r0.sum() / max(n0.sum(), 1)
        g_lose = l1.sum() / max(n1.sum(), 1)
        ns = n.sum(1)
        out = np.empty((n.shape[0], 6, len(PRIOR_NAMES)), np.float32)
        out[:, :, 0] = (full + K_RATE * g_full) / (n + K_RATE)
        out[:, :, 1] = ((full.sum(1) + K_RATE * g_full) / (ns + K_RATE))[:, None]
        out[:, :, 2] = ((r0 + K_EVENT * g_rec) / (n0 + K_EVENT))[:, None]
        out[:, :, 3] = ((l1 + K_EVENT * g_lose) / (n1 + K_EVENT))[:, None]
        out[:, :, 4] = (st + K_RATE * g_start) / (n + K_RATE)
        out[:, :, 5] = np.log1p(ns / 12.0)[:, None]
        return out


def prior_features(counts, d, rows, mode):
    """mode='lodo' for training rows (leave the row's own day out); otherwise a fixed day set."""
    t, s = rows[:, 0], rows[:, 1]
    b = d.block[t]
    day = np.searchsorted(counts.days, d.day[t])
    out = np.empty((len(rows), len(PRIOR_NAMES)), np.float32)
    if mode == 'lodo':
        train_days = counts.days < np.datetime64('2026-11-16')
        for k in np.unique(day):
            mask = train_days.copy(); mask[k] = False
            tab = counts.tables(mask)
            sel = day == k
            out[sel] = tab[s[sel], b[sel]]
    else:
        tab = counts.tables(counts.days < np.datetime64(mode))
        out[:] = tab[s, b]
    return out
