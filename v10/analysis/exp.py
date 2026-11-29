"""v10 experiment: honest baselines, station priors, segment metrics, decision layer, ETA noise."""
import json, pickle, time
import numpy as np
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from common import *
from priors import PRIOR_NAMES, prior_features

V9 = '/mnt/user-data/uploads/WattUp/ai-model/2026-11-26-eta-v9/results/'
PARAMS = dict(objective='binary', learning_rate=.04, num_leaves=23, min_data_in_leaf=250, lambda_l2=35.,
              seed=SEED, num_threads=2, deterministic=True, force_col_wise=True, verbosity=-1, max_bin=127)
DROP_DOW = [IX['dowSin'], IX['dowCos'], IX['profileIndex']]
log = {}


def say(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


d = Data('data')
counts = pickle.load(open('counts.pkl', 'rb'))
rng = np.random.default_rng(SEED)
train, w_train = d.pairs('train', every_5min=True, per_step=50000, rng=rng)
tune, _ = d.pairs('tune'); calib, _ = d.pairs('calibrate'); test, _ = d.pairs('test')
say('rows', len(train), len(tune), len(calib), len(test))
prior_of = {'train': prior_features(counts, d, train, 'lodo'), 'tune': prior_features(counts, d, tune, '2026-11-16'),
            'calib': prior_features(counts, d, calib, '2026-11-17'), 'test': prior_features(counts, d, test, '2026-11-18')}
rows_of = {'train': train, 'tune': tune, 'calib': calib, 'test': test}


def design(split, variant):
    r = rows_of[split]
    x = d.inputs(r)
    h = (5 * r[:, STEP]).astype(np.float32)[:, None]
    if variant == 'v9_refit':
        return np.hstack([x, h])
    keep = [i for i in range(x.shape[1]) if variant != 'priors_nodow' or i not in DROP_DOW]
    return np.hstack([x[:, keep], prior_of[split], h])


def names(variant):
    base = INPUT if variant != 'priors_nodow' else [n for i, n in enumerate(INPUT) if i not in DROP_DOW]
    return base + ([] if variant == 'v9_refit' else PRIOR_NAMES) + ['horizonMinutes']


# ---------------- baselines -----------------
def lookup_fit():
    """Empirical rate by (available bucket, horizon, 4-hour block) from all non-test 5-minute pairs."""
    num = np.zeros((4, 13, 6)); den = np.zeros((4, 13, 6))
    for sp in ('train', 'tune', 'calibrate'):
        r, _ = d.pairs(sp, every_5min=True)
        a = np.minimum(d.available(r), 3); b = d.block[r[:, TICK]]
        np.add.at(den, (a, r[:, STEP], b), 1); np.add.at(num, (a, r[:, STEP], b), r[:, LABEL])
    coarse = num.sum(2, keepdims=True) / np.maximum(den.sum(2, keepdims=True), 1)
    return (num + 50 * coarse) / (den + 50)


TABLE = lookup_fit()


def lookup_predict(r):
    return TABLE[np.minimum(d.available(r), 3), r[:, STEP], d.block[r[:, TICK]]]


def calibration_input(raw, h):
    h = np.asarray(h, float) / 60
    return np.column_stack([raw, h, raw * h])


def fit_cal(raw, r):
    cal = {}
    for c in (0, 1):
        m = r[:, CURRENT] == c
        f = LogisticRegression(C=1., max_iter=1000).fit(calibration_input(raw[m], 5 * r[m, STEP]), r[m, LABEL])
        cal[str(c)] = {'coefficients': f.coef_[0].tolist(), 'intercept': float(f.intercept_[0])}
    return cal


def apply_cal(raw, r, cal):
    out = np.empty(len(raw))
    for c in (0, 1):
        m = r[:, CURRENT] == c
        z = calibration_input(raw[m], 5 * r[m, STEP]) @ np.array(cal[str(c)]['coefficients']) + cal[str(c)]['intercept']
        out[m] = 1 / (1 + np.exp(-np.clip(z, -700, 700)))
    return out


def seg_masks(r):
    a = d.available(r)
    return {'all': np.ones(len(r), bool), 'now0': a == 0, 'now1': a == 1, 'now2plus': a >= 2}


def seg_brier(p, r):
    y = r[:, LABEL]
    return {k: brier(p[m], y[m]) for k, m in seg_masks(r).items()}


# ---------------- train variants, select on tune (16 Nov) ----------------
look_tune = seg_brier(lookup_predict(tune), tune)
candidates, models = {}, {}
for variant in ('v9_refit', 'priors', 'priors_nodow'):
    say('fit', variant)
    ds = lgb.Dataset(design('train', variant), train[:, LABEL], weight=w_train / w_train.mean(), feature_name=names(variant))
    dv = lgb.Dataset(design('tune', variant), tune[:, LABEL], reference=ds)
    m = lgb.train(PARAMS, ds, num_boost_round=900, valid_sets=[dv], callbacks=[lgb.early_stopping(40, verbose=False)])
    p = m.predict(design('tune', variant), num_threads=2)
    sb = seg_brier(p, tune)
    rel = float(np.mean([sb[k] / look_tune[k] for k in ('all', 'now0', 'now1')]))
    candidates[variant] = {'tune_brier': sb, 'relative_to_lookup': rel, 'best_iteration': m.best_iteration}
    models[variant] = m
    say(variant, candidates[variant])
winner = min(candidates, key=lambda k: candidates[k]['relative_to_lookup'])
say('WINNER', winner)
log['tune_lookup'] = look_tune; log['candidates'] = candidates; log['winner'] = winner
model = models[winner]
cal = fit_cal(model.predict(design('calib', winner), raw_score=True, num_threads=2), calib)
model.save_model('v10_model.txt')
np.save('v10_prior_table.npy', counts.tables(np.ones(len(counts.days), bool)))  # deployment priors: all days
json.dump({'winner': winner, 'features': names(winner), 'calibrators': cal}, open('v10_card_draft.json', 'w'), indent=1)

# ---------------- v9 on the same rows ----------------
card9 = json.load(open(V9 + 'model_card.json'))
m9 = lgb.Booster(model_file=V9 + 'event_enhanced.txt')


def v9_predict(split):
    r = rows_of[split]
    raw = m9.predict(design(split, 'v9_refit'), raw_score=True, num_threads=2)
    return apply_cal(raw, r, card9['calibrators'])


# ---------------- thresholds for the decision layer, chosen on calibration day ----------------
pc = {'lookup': lookup_predict(calib), 'v9': v9_predict('calib'),
      'v10': apply_cal(model.predict(design('calib', winner), raw_score=True, num_threads=2), calib, cal)}
a_cal = d.available(calib)


def thr_precision(p, y, target):
    """Lowest threshold whose precision for y==1 on calibration rows is >= target (max recall)."""
    order = np.argsort(-p); hits = np.cumsum(y[order]); prec = hits / np.arange(1, len(y) + 1)
    ok = np.flatnonzero(prec >= target)
    return float(p[order][ok.max()]) if len(ok) else 1.01


def thr_share(p, share):
    return float(np.quantile(p, share))


thresholds = {}
for k, p in pc.items():
    z = a_cal == 0; one = a_cal >= 1
    thresholds[k] = {'soon_free': thr_precision(p[z], calib[z, LABEL], .6),
                     'caution': thr_share(p[one], .05)}
log['thresholds'] = thresholds

# ---------------- single test pass (18-19 Nov) ----------------
say('test pass')
y = test[:, LABEL]
pt = {'persistence': test[:, CURRENT].astype(float), 'lookup': lookup_predict(test), 'v9': v9_predict('test'),
      'v10': apply_cal(model.predict(design('test', winner), raw_score=True, num_threads=2), test, cal)}
np.save('test_predictions.npy', np.vstack([pt[k] for k in ('lookup', 'v9', 'v10')]).astype(np.float32))
np.save('test_rows.npy', test)
segs = seg_masks(test)
heldout = d.held[test[:, STATION]]
res = {}
for k, p in pt.items():
    res[k] = {'brier': seg_brier(p, test),
              'brier_heldout_stations': {s: brier(p[m & heldout], y[m & heldout]) for s, m in segs.items()}}
    if k != 'persistence':
        res[k]['ap_soon_free_now0'] = float(average_precision_score(y[segs['now0']], p[segs['now0']]))
        res[k]['ap_loss_now1'] = float(average_precision_score(1 - y[segs['now1']], 1 - p[segs['now1']]))
res['rows'] = {s: int(m.sum()) for s, m in segs.items()}
res['rows_heldout'] = {s: int((m & heldout).sum()) for s, m in segs.items()}
res['positive_rate'] = {s: float(y[m].mean()) for s, m in segs.items()}

# station-cluster bootstrap of Brier differences
S = len(d.stations); B = 400
st = test[:, STATION]
boot = {}
for comp in (('v10', 'v9'), ('v10', 'lookup'), ('v9', 'lookup')):
    out = {}
    for s_name, m in segs.items():
        e1 = np.bincount(st[m], (pt[comp[0]][m] - y[m]) ** 2, S)
        e0 = np.bincount(st[m], (pt[comp[1]][m] - y[m]) ** 2, S)
        n = np.bincount(st[m], minlength=S).astype(float)
        has = np.flatnonzero(n > 0)
        r = np.random.default_rng(7)
        diffs = []
        for _ in range(B):
            i = r.choice(has, len(has))
            diffs.append((e1[i].sum() - e0[i].sum()) / n[i].sum())
        point = (e1.sum() - e0.sum()) / n.sum()
        out[s_name] = {'diff': float(point), 'ci95': [float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))],
                       'relative': float(point / (e0.sum() / n.sum()))}
    boot[f'{comp[0]}_minus_{comp[1]}'] = out
res['bootstrap_station_clusters'] = boot

# decision layer on test with calibration-day thresholds
dec = {}
a_t = d.available(test)
for k in ('lookup', 'v9', 'v10'):
    p = pt[k]; th = thresholds[k]
    z = a_t == 0; one = a_t >= 1
    f0 = z & (p >= th['soon_free'])
    f1 = one & (p <= th['caution'])
    dec[k] = {'soon_free_flagged': int(f0.sum()), 'soon_free_precision': float(y[f0].mean()) if f0.any() else None,
              'soon_free_recall': float(y[f0].sum() / y[z].sum()),
              'caution_flagged': int(f1.sum()), 'caution_precision_loss': float(1 - y[f1].mean()) if f1.any() else None,
              'caution_recall_loss': float((1 - y[f1]).sum() / (1 - y[one]).sum())}
    # false-go rate if we recommend only rows that are not cautioned, versus persistence (all currently available)
    rec = one & ~f1
    dec[k]['false_go_after_caution'] = float(1 - y[rec].mean())
dec['persistence_false_go'] = float(1 - y[a_t >= 1].mean())
res['decision_layer'] = dec
log['test'] = res

# ---------------- ETA noise robustness (v10), on a subsample ----------------
say('eta noise')
r2 = np.random.default_rng(11)
idx = r2.choice(len(test), 200000, replace=False)
sub = test[idx]
true_step = np.clip(np.rint(sub[:, STEP] * np.exp(r2.normal(0, .3, len(sub)))), 1, 12).astype(int)
t_target = sub[:, TICK] + true_step
okk = (t_target < len(d.clock)) & (d.bad[np.minimum(t_target + 1, len(d.bad) - 1)] == d.bad[sub[:, TICK]])
okk &= d.truth[np.minimum(t_target, len(d.clock) - 1), sub[:, STATION]] >= 0
sub, true_step, t_target = sub[okk], true_step[okk], t_target[okk]
y_true = d.truth[t_target, sub[:, STATION]].astype(float)
rows_of['eta'] = sub; prior_of['eta'] = prior_of['test'][idx][okk]


def at_step(step):
    rr = sub.copy(); rr[:, STEP] = np.clip(step, 1, 12)
    rows_of['eta'] = rr
    return apply_cal(model.predict(design('eta', winner), raw_score=True, num_threads=2), rr, cal)


point = at_step(sub[:, STEP])
wts = {-1: .15, 0: .35, 1: .3, 2: .2}
smooth = sum(w * at_step(sub[:, STEP] + k) for k, w in wts.items())
log['eta_noise'] = {'rows': int(len(sub)), 'sigma_log': .3,
                    'brier_point_eta': brier(point, y_true), 'brier_eta_window': brier(smooth, y_true),
                    'now0_point': brier(point[d.available(sub) == 0], y_true[d.available(sub) == 0]),
                    'now0_window': brier(smooth[d.available(sub) == 0], y_true[d.available(sub) == 0]),
                    'window_weights': {str(k): v for k, v in wts.items()}}

# ---------------- suspicious "available" (possible ghost/blocked chargers) ----------------
anch = np.unique(test[:, [TICK, STATION]], axis=0)
xa = d.x[anch[:, 0], anch[:, 1]]
avail_now = xa[:, IX['availableCount']] >= 1
tab = counts.tables(counts.days < np.datetime64('2026-11-18'))
starts_hist = counts.starts[counts.days < np.datetime64('2026-11-18')].sum((0, 2))[anch[:, 1]]
ghost = avail_now & (xa[:, IX['availableAgeMin']] >= 2880) & (xa[:, IX['availableAgeKnownFraction']] == 1) & (starts_hist == 0)
log['suspicious_available'] = {'available_anchor_station_times': int(avail_now.sum()), 'idle48h_no_starts_7days': int(ghost.sum()),
                               'share': float(ghost.sum() / avail_now.sum()),
                               'stations': int(len(np.unique(anch[ghost, 1])))}
json.dump(log, open('v10_results.json', 'w'), indent=1, ensure_ascii=False)
say('DONE')
