"""Independent check of every number added or changed in version 1.2.0 of the article (Sections 4.5-6, Tables 3-6).

Written separately from costs.py / case_study.py / charge.py / threshold_stats.py: per-cell loops, its own decision
rule (explicit comparisons, no argmin), its own cost model. Each check compares a recomputed value with the value
printed in the article (rounded as printed) and prints OK or MISMATCH. Exit code 1 if anything mismatches.
Usage: python3 -I check_revision.py
"""
import json
import math
import sys

import numpy as np
import pandas as pd

THR = 80.0
bad = []


def check(label, value, printed, nd):
    ok = round(value + 1e-12, nd) == printed if nd is not None else value == printed
    print(f"{'OK      ' if ok else 'MISMATCH'} {label}: computed {value:.5f}, article {printed}")
    if not ok:
        bad.append(label)


def ncdf_sf(x, mu, sd):
    return 0.5 * np.array([math.erfc((x - m) / (s * math.sqrt(2))) for m, s in zip(mu, sd)])


def decide(p, mu, cfn, cfp, r, policy):
    """0 = second life, 1 = recycle, 2 = retest; ties resolved as second life < recycle < retest."""
    out = []
    for pi, mi in zip(p, mu):
        sl, rc = (1 - pi) * cfp, pi * cfn
        if policy == 'point':
            out.append(0 if mi >= THR else 1)
        elif policy == 'two-way':
            out.append(0 if sl <= rc else 1)
        elif policy == 'screen':
            out.append(1 if rc <= r else 2)
        elif policy == 'three-way':
            if sl <= rc and sl <= r:
                out.append(0)
            elif rc <= r:
                out.append(1)
            else:
                out.append(2)
    return np.array(out)


def per_cell_cost(cells, y, a, cfn, cfp, q, r, quick=True):
    total = []
    for c in np.unique(cells):
        m = cells == c
        costs = []
        for yi, ai in zip(y[m], a[m]):
            e = yi >= THR
            base = q if quick else 0.0
            if ai == 2:
                costs.append(base + r)
            elif ai == 0:
                costs.append(base + (0.0 if e else cfp))
            else:
                costs.append(base + (cfn if e else 0.0))
        total.append(np.mean(costs))
    return float(np.mean(total))


def per_cell_mean(cells, x):
    return float(np.mean([np.mean(x[cells == c]) for c in np.unique(cells)]))


D = {}
for ds in ['D1', 'D2']:
    X = pd.read_pickle(f'data/preds_step3_{ds}.pkl')
    cells, y = X.cell_id.to_numpy(), X.soh_nom.to_numpy()
    D[ds] = {'cells': cells, 'y': y}
    for m in ['gp', 'xgb']:
        mu = X[m + '_mu'].to_numpy()
        sd = X[m + '_sd'].to_numpy() * X[m + '_s'].to_numpy()
        D[ds][m] = (mu, ncdf_sf(THR, mu, sd), sd)


def cost(ds, m, policy, cfn, cfp, q=0.0, r=1.0):
    mu, p, _ = D[ds][m]
    if policy == 'retest all':
        return 1.0
    if policy == 'untested SL':
        return per_cell_mean(D[ds]['cells'], np.where(D[ds]['y'] >= THR, 0.0, cfp))
    if policy == 'untested RC':
        return per_cell_mean(D[ds]['cells'], np.where(D[ds]['y'] >= THR, cfn, 0.0))
    a = decide(p, mu, cfn, cfp, r, policy)
    return per_cell_cost(D[ds]['cells'], D[ds]['y'], a, cfn, cfp, q, r)


def share(ds, m, policy, cfn, cfp, r):
    mu, p, _ = D[ds][m]
    return per_cell_mean(D[ds]['cells'], (decide(p, mu, cfn, cfp, r, policy) == 2).astype(float))


print('--- Table 5 (illustrative costs, Gaussian process) ---')
T5 = {(0.0, 1.0): {'point': (0.57, 0.39), 'two-way': (0.52, 0.39), 'screen': (0.79, 0.82), 'three-way': (0.27, 0.20)},
      (0.5, 0.5): {'point': (1.07, 0.89), 'two-way': (1.02, 0.89), 'screen': (0.91, 0.92), 'three-way': (0.66, 0.63)},
      (0.7, 0.3): {'point': (1.27, 1.09), 'two-way': (1.22, 1.09), 'screen': (0.95, 0.96), 'three-way': (0.80, 0.79)}}
SH = {(0.0, 1.0): {'three-way': (16, 15), 'screen': (76, 82)}, (0.5, 0.5): {'three-way': (20, 19), 'screen': (78, 84)},
      (0.7, 0.3): {'three-way': (23, 22), 'screen': (80, 85)}}
for (q, r), pols in T5.items():
    for pol, vals in pols.items():
        for ds, v in zip(['D1', 'D2'], vals):
            check(f'Table 5 {pol} q={q} {ds}', cost(ds, 'gp', pol, 5, 20, q, r), v, 2)
    for pol, vals in SH[(q, r)].items():
        for ds, v in zip(['D1', 'D2'], vals):
            check(f'Table 5 share {pol} q={q} {ds}', 100 * share(ds, 'gp', pol, 5, 20, r), v, 0)
for ds, (sl, rc) in zip(['D1', 'D2'], [(5.76, 3.56), (4.50, 3.88)]):
    check(f'Table 5 untested SL {ds}', cost(ds, 'gp', 'untested SL', 5, 20), sl, 2)
    check(f'Table 5 untested RC {ds}', cost(ds, 'gp', 'untested RC', 5, 20), rc, 2)

print('--- grid claims (48 settings) ---')
GRID = [(a, b) for a in (2, 5, 10) for b in (5, 10, 20, 50)]
POLS = ['point', 'two-way', 'screen', 'retest all', 'untested SL', 'untested RC']
for (q, r), wins_printed in [((0.5, 0.5), 48), ((0.7, 0.3), 48), ((0.5, 1.0), 47), ((0.0, 1.0), 47)]:
    wins, cheapest_gp, sav_ra = 0, [], []
    for ds in ['D1', 'D2']:
        for m in ['gp', 'xgb']:
            for a, b in GRID:
                ours = cost(ds, m, 'three-way', a, b, q, r)
                others = [cost(ds, m, pol, a, b, q, r) for pol in POLS]
                wins += ours < min(others)
                if m == 'gp':
                    cheapest_gp.append(min([ours] + others)); sav_ra.append(100 * (1 - ours))
    check(f'three-way cheapest settings q={q} r={r}', wins, wins_printed, 0)
    if r != 1.0 or q == 0.0:
        lo, hi = {0.0: (0.11, 0.34), 0.5: (0.58, 0.70), 0.7: (0.76, 0.85)}[q]
        check(f'passport value min q={q}', min(cheapest_gp), lo, 2)
        check(f'passport value max q={q}', max(cheapest_gp), hi, 2)
    if (q, r) in [(0.5, 0.5), (0.7, 0.3)]:
        lo, hi = {0.5: (30, 42), 0.7: (15, 24)}[q]
        check(f'saving vs retest all min q={q}', min(sav_ra), lo, 0)
        check(f'saving vs retest all max q={q}', max(sav_ra), hi, 0)
n_ra = sum(cost(ds, m, 'retest all', a, b, 0.7, 1.0) < cost(ds, m, 'three-way', a, b, 0.7, 1.0)
           for ds in ['D1', 'D2'] for m in ['gp', 'xgb'] for a, b in GRID)
check('retest all cheaper at q=0.7, r=1 (settings)', n_ra, 6, 0)
unt = [cost(ds, 'gp', p, 5, 20) for ds in ['D1', 'D2'] for p in ['untested SL', 'untested RC']]
check('untested at illustrative costs, min', min(unt), 3.6, 1)
check('untested at illustrative costs, max', max(unt), 5.8, 1)

print('--- literature prices (Section 4.7) ---')
NEW = 151.0
def lit(share_new, R, V, Dc):
    P = share_new * NEW; ct = R / 2
    return max(0.0, P - R + ct - V) / ct, (R + Dc) / ct, P - (R - ct) - V
cases = {'central refund': lit(0.5, 37, 27, 0), 'central price': lit(0.5, 37, 27, 0.5 * NEW),
         'high refund': lit(0.7, 25, 23, 0), 'high price': lit(0.7, 25, 23, 0.7 * NEW), 'low refund': lit(0.3, 49, 31, 0),
         'low price': lit(0.3, 49, 31, 0.3 * NEW)}
check('C_FN central', cases['central refund'][0], 1.62, 2); check('C_FP central price', cases['central price'][1], 6.1, 1)
check('C_FN high', cases['high refund'][0], 5.6, 1); check('C_FP high price', cases['high price'][1], 10.5, 1)
check('C_FP low price', cases['low price'][1], 3.8, 1); check('C_FP refund', cases['central refund'][1], 2.0, 1)
check('margin central', cases['central refund'][2], 30, 0); check('margin high', cases['high refund'][2], 70, 0)
check('margin low', cases['low refund'][2], -10, 0)
best_names = {'central refund': ((0.078, 0.054)), 'central price': (0.159, 0.120), 'high refund': (0.139, 0.084),
              'high price': (0.355, 0.245)}
for k, vals in best_names.items():
    cfn, cfp, _ = cases[k]
    for ds, v in zip(['D1', 'D2'], vals):
        best = min(cost(ds, 'gp', p, cfn, cfp) for p in POLS)
        check(f'Table 4 best other cost {k} {ds}', best, v, 3)
for ds, v in zip(['D1', 'D2'], (0.524, 0.390)):
    check(f'Table 4 best other cost illustrative {ds}', min(cost(ds, 'gp', p, 5, 20) for p in POLS), v, 3)
# with the charge counted (r = 1 - q)
def rng(vals):
    return min(vals), max(vals)
for ds, v in zip(['D1', 'D2'], (0.58, 0.45)):
    check(f'untested SL refund-only {ds}', cost(ds, 'gp', 'untested SL', *cases['central refund'][:2]), v, 2)
for q, (d1, d2) in [(0.5, ((0.57, 0.60), (0.55, 0.57))), (0.7, ((0.76, 0.77), (0.74, 0.75)))]:
    for ds, (lo, hi) in zip(['D1', 'D2'], (d1, d2)):
        v = [cost(ds, 'gp', 'three-way', *cases[k][:2], q, 1 - q) for k in ['central refund', 'high refund']]
        check(f'quick test refund-only q={q} {ds} min', min(v), lo, 2); check(f'quick test refund-only q={q} {ds} max', max(v), hi, 2)
v = [cost(ds, 'gp', 'three-way', *cases[k][:2], q, 1 - q) for k in ['central price', 'high price'] for ds in ['D1', 'D2'] for q in (0.5, 0.7)]
check('quick test refund+price min', min(v), 0.58, 2); check('quick test refund+price max', max(v), 0.80, 2)
v = [min(cost(ds, 'gp', p, *cases[k][:2]) for p in ['untested SL', 'untested RC']) for k in ['central price', 'high price'] for ds in ['D1', 'D2']]
check('untested refund+price min', min(v), 1.15, 2)
v = []
for k in ['central refund', 'central price', 'high refund', 'high price']:
    for ds in ['D1', 'D2']:
        for q in (0.5, 0.7):
            v.append(min([cost(ds, 'gp', p, *cases[k][:2], q, 1 - q) for p in POLS + ['three-way']]))
check('passport value, literature, charge counted, min', min(v), 0.45, 2)
check('passport value, literature, charge counted, max', max(v), 0.80, 2)

print('--- Section 5.1 (per-cell loops) ---')
for ds, (a, b, c, d) in zip(['D1', 'D2'], [(62, 31, 0.8, 0.09), (82, 31, 0.01, None)]):
    P = pd.read_pickle(f'data/preds_step2_{ds}.pkl')
    yy, gp, cc = P.soh_nom.to_numpy(), P.gp.to_numpy(), P.cell_id.to_numpy()
    err_near, err_all, near_n, near_err, far_n, far_err = 0, 0, 0, 0, 0, 0
    for cell in np.unique(cc):
        m = cc == cell; n = m.sum(); wr = (yy[m] >= THR) != (gp[m] >= THR); dist = np.abs(yy[m] - THR)
        err_all += wr.sum() / n; err_near += (wr & (dist < 1)).sum() / n
        near_n += (dist < 1).sum() / n; near_err += (wr & (dist < 1)).sum() / n
        far_n += (dist >= 3).sum() / n; far_err += (wr & (dist >= 3)).sum() / n
    check(f'errors within 1 pt {ds} (%)', 100 * err_near / err_all, a, 0)
    check(f'misrouted within 1 pt {ds} (%)', 100 * near_err / near_n, b, 0)
    check(f'misrouted beyond 3 pt {ds} (%)', 100 * far_err / far_n, c, 1 if c >= 0.1 else 2)
    if d is not None:
        wr = (yy >= THR) != (gp >= THR); far = np.abs(yy - THR) >= 3
        check(f'per cycle beyond 3 pt {ds} (%)', 100 * (wr & far).sum() / far.sum(), d, 2)
for ds, (cg, cx, mp, el) in zip(['D1', 'D2'], [(89, 93, 0.56, 0.56), (93, 92, 0.59, 0.60)]):
    y, cells = D[ds]['y'], D[ds]['cells']
    sel = np.abs(y - THR) < 3
    for m, printed in [('gp', cg), ('xgb', cx)]:
        mu, p, sd = D[ds][m]
        cov = (np.abs(y - mu) <= 1.6449 * sd).astype(float)
        vals = [np.mean(cov[(cells == c) & sel]) for c in np.unique(cells) if ((cells == c) & sel).any()]
        wts = [((cells == c) & sel).sum() / (cells == c).sum() for c in np.unique(cells) if ((cells == c) & sel).any()]
        check(f'near-threshold coverage {m} {ds} (%)', 100 * np.average(vals, weights=wts), printed, 0)
    mu, p, sd = D[ds]['gp']
    w = np.array([1.0 / (cells == c).sum() for c in cells])
    check(f'near-threshold mean p {ds}', np.sum(w * p * sel) / np.sum(w * sel), mp, 2)
    check(f'near-threshold share eligible {ds}', np.sum(w * (y >= THR) * sel) / np.sum(w * sel), el, 2)
tails = []
for ds in ['D1', 'D2']:
    y, cells = D[ds]['y'], D[ds]['cells']; w = np.array([1.0 / (cells == c).sum() for c in cells])
    for m in ['gp', 'xgb']:
        p = D[ds][m][1]
        for lo, hi in [(0.98, 1.01), (0.95, 0.98)]:
            b = (p >= lo) & (p < hi)
            tails.append((lo, np.sum(w * (y >= THR) * b) / np.sum(w * b), np.sum(w * p * b) / np.sum(w * b)))
hi_t = [t for t in tails if t[0] == 0.98]; mid_t = [t for t in tails if t[0] == 0.95]
check('p>=0.98 eligible min (%)', 100 * min(t[1] for t in hi_t), 99.6, 1); check('p>=0.98 eligible max (%)', 100 * max(t[1] for t in hi_t), 99.8, 1)
check('p>=0.98 mean p min', min(t[2] for t in hi_t), 0.999, 3)
check('0.95<=p<0.98 eligible min (%)', 100 * min(t[1] for t in mid_t), 94, 0); check('0.95<=p<0.98 eligible max (%)', 100 * max(t[1] for t in mid_t), 97, 0)
check('0.95<=p<0.98 mean p', np.mean([t[2] for t in mid_t]), 0.97, 2)

print('--- result files (Figure 4 map, cold start, retired cells) ---')
CS = json.load(open('data/results_case_study.json'))
allS = np.concatenate([np.array(CS[d]['map']['saving_pct']).ravel() for d in ['D1', 'D2']])
check('map saving min (%)', allS.min(), -13, 0); check('map saving max (%)', allS.max(), 69, 0)
check('map largest loss', max(np.array(CS[d]['map']['loss_abs']).max() for d in ['D1', 'D2']), 0.008, 3)
check('literature box min (%)', min(CS[d]['map']['lit_saving_min'] for d in ['D1', 'D2']), -13, 0)
check('literature box max (%)', max(CS[d]['map']['lit_saving_max'] for d in ['D1', 'D2']), 30, 0)
m2 = CS['D2']['map']
check('map at (2, 5), Dataset 2 (%)', np.array(m2['saving_pct'])[m2['C_FP'].index(5.0)][m2['C_FN'].index(2.0)], -0.2, 1)
ex = abs(cost('D2', 'gp', 'three-way', 2, 5) - cost('D2', 'gp', 'point', 2, 5))
check('exception at (2, 5), full tests', ex, 0.0002, 4)
C = pd.read_csv('data/results_coldstart.csv')
g = C[C.target == 'D1'].groupby(['cells', 'per_cell'])[['cover90_cal', 'target_cover90_cal', 'balanced_cover90_cal',
                                                       'cost_ours_5_20', 'target_cost_ours_5_20']].mean()
check('cold start 40x1 pooled coverage (%)', 100 * g.loc[(40, 1), 'cover90_cal'], 86, 0)
check('cold start 40x1 target-only coverage (%)', 100 * g.loc[(40, 1), 'target_cover90_cal'], 88, 0)
check('cold start 40x1 balanced coverage (%)', 100 * g.loc[(40, 1), 'balanced_cover90_cal'], 87, 0)
check('cold start 4x10 pooled coverage (%)', 100 * g.loc[(4, 10), 'cover90_cal'], 76, 0)
check('cold start 4x10 target-only coverage (%)', 100 * g.loc[(4, 10), 'target_cover90_cal'], 78, 0)
check('cold start 40x1 target-only cost', g.loc[(40, 1), 'target_cost_ours_5_20'], 0.37, 2)
check('cold start Dataset 2 40x1 pooled coverage (%)', 100 * C[(C.target == 'D2') & (C.cells == 40) & (C.per_cell == 1)].cover90_cal.mean(), 91, 0)
S = pd.read_csv('data/results_step5_salinas_clf.csv')
pairs = [(a, b) for a in (2, 5, 10) for b in (5, 10, 20, 50)]
above = int(sum((S[f'cost_ours_{a}_{b}'] > 1.0005).sum() for a, b in pairs))
above_g = int(sum((S[f'cost_guarded_{a}_{b}'] > 1.0005).sum() for a, b in pairs))
check('retired cells: settings above full testing, rule', above, 24, 0)
check('retired cells: settings above full testing, safeguard', above_g, 14, 0)
row = S[(S.threshold == 80) & (S.inputs == 'physical + BMS data') & (S.model == 'xgboost')].iloc[0]
check('retired cells: guarded cost, 80%, BMS, XGBoost', row['cost_guarded_5_20'], 1.06, 2)

T = pd.read_csv('data/results_step5_time.csv')
t2 = T[(T.data == 'D1') & (T.rest_min == 2)].iloc[0]
check('2-min rest, Dataset 1, charge counted q=0.5', t2.cost_ours_5_20 + 0.5 * (1 - t2.retest_ours_5_20), 1.16, 2)
TH = json.load(open('data/results_threshold.json'))
cyc = [v['cycles'] for v in TH['D1']['beyond_3pt_top4_cells'].values()]
check('short-lived cells, min cycles', min(cyc), 28, 0); check('short-lived cells, max cycles', max(cyc), 32, 0)
check('share of the 0.8% from those four cells', sum(v['contribution'] for v in TH['D1']['beyond_3pt_top4_cells'].values())
      / TH['D1']['misrouted_beyond_3pt'], 0.98, 2)
log = open('results/logs/charge_time_log.txt').read().split('all files: ')[1]
nums = [float(x) for x in __import__('re').findall(r'[0-9.]+', log)]
check('raw cycles used for q', nums[0], 282, 0); check('median charge (h)', nums[1], 1.84, 2)
check('median discharge (h)', nums[2], 0.88, 2); check('median q', nums[3], 0.68, 2)

print()
print('ALL CHECKS PASSED' if not bad else f'{len(bad)} MISMATCHES: {bad}')
sys.exit(1 if bad else 0)
