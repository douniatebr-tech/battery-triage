"""Cost case study, savings map and cell-level bootstrap confidence intervals (Gaussian process, step-3 predictions).

Literature-based costs per kWh of nameplate capacity (Dong et al. [3]); every money flow is stated in the paper (Section 4.7):
  repurposing (collection, testing and packaging) R = $25-49/kWh; one full test taken as half of it, C_T = R/2
  second-life price P = 30-70% of a $151/kWh new pack; recycling value V = $23-31/kWh (retired-battery purchase price)
  C_FN = max(0, P - (R - C_T) - V) / C_T   margin lost when an eligible battery is recycled (the direct route skips the test)
  C_FP = (R + D) / C_T                     wasted repurposing (R - C_T) plus one test to check the returned battery (C_T),
                                           price refunded, battery recycled as it would have been; D = further compensation
                                           of the buyer, bounded by D = 0 (refund only) and D = P (compensation equal to the price)
All costs here are beyond the charge of the quick test (q = 0) with a retest priced as one full test (r = 1);
charge.py counts the charge. The untested policies (all to second life, recycle all) are included among the
alternatives; beyond the charge they are never the cheapest.
Usage: python3 -I case_study.py
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from costs import prob_eligible, row_costs  # noqa: E402

NEW = 151.0
OURS = 'three-way (ours)'


def case(P, R, V, D):
    ct = R / 2
    return {'C_T_usd': ct, 'margin_usd': P - (R - ct) - V, 'C_FN': max(P - R + ct - V, 0) / ct, 'C_FP': (R + D) / ct}


CASES = {}
for name, (share, R, V) in {'central': (0.5, 37, 27), 'high margin': (0.7, 25, 23), 'low margin': (0.3, 49, 31)}.items():
    P = share * NEW
    CASES[f'{name}, refund only'] = case(P, R, V, 0.0)
    CASES[f'{name}, refund + price'] = case(P, R, V, P)
CASES['illustrative'] = {'C_T_usd': None, 'margin_usd': None, 'C_FN': 5.0, 'C_FP': 20.0}


def load(ds):
    X = pd.read_pickle(f'data/preds_step3_{ds}.pkl')
    mu = X.gp_mu.to_numpy()
    return X, mu, prob_eligible(mu, X.gp_sd.to_numpy(), X.gp_s.to_numpy()), X.soh_nom.to_numpy()


def cell_means(X, mu, p, y, cfn, cfp, q=0.0, r=1.0):
    df = pd.DataFrame(row_costs(mu, p, y, cfn, cfp, q, r))
    df['cell'] = X.cell_id.to_numpy()
    return df.groupby('cell').mean()          # one row per cell: equal weight per cell


def summarise(C, rng, B=2000):
    ours = C[OURS].to_numpy()
    others = C.drop(columns=OURS)
    out = {'ours': ours.mean(), 'policy_costs': others.mean().to_dict()}
    idx = rng.integers(0, len(C), size=(B, len(C)))
    boot_ours = ours[idx].mean(1)
    out['ours_ci'] = np.percentile(boot_ours, [2.5, 97.5]).tolist()
    for name in others.columns:
        o = others[name].to_numpy()
        out[f'saving_vs_{name}'] = o.mean() - ours.mean()
        out[f'saving_vs_{name}_ci'] = np.percentile(o[idx].mean(1) - boot_ours, [2.5, 97.5]).tolist()
    best = others.mean().idxmin()
    ob = others[best].to_numpy()
    out['best_other'], out['best_other_cost'] = best, ob.mean()
    if ob.mean() > 0:
        out['saving_vs_best_other_pct'] = 100 * (1 - ours.mean() / ob.mean())
        out['saving_vs_best_other_pct_ci'] = np.percentile(100 * (1 - boot_ours / ob[idx].mean(1)), [2.5, 97.5]).tolist()
    return out


# map axes: a 25-point log grid plus the exact cost settings of the paper, so that every reported setting is a map cell
FN_AXIS = np.unique(np.round(np.concatenate([np.geomspace(0.5, 20, 25), [2, 5, 10]]), 6))
FP_AXIS = np.unique(np.round(np.concatenate([np.geomspace(1, 60, 25), [2, 5, 10, 20, 50]]), 6))
LIT_BOX = {'C_FN': [0.5, 5.616], 'C_FP': [2.0, 10.456]}   # literature range on the map (C_FN = 0 lies off the axis)

if __name__ == '__main__':
    res = {'cases': {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in CASES.items()}}
    for ds in ['D1', 'D2']:
        X, mu, p, y = load(ds)
        res[ds] = {}
        for name, c in CASES.items():
            s = summarise(cell_means(X, mu, p, y, c['C_FN'], c['C_FP']), np.random.default_rng(0))
            a = (1 - p) * c['C_FP'], p * c['C_FN']
            s['retest_share'] = float(np.mean(pd.Series((np.minimum(a[0], a[1]) > 1.0).astype(float)).groupby(X.cell_id.to_numpy()).mean()))
            res[ds][name] = s
            sv = s.get('saving_vs_best_other_pct')
            print(f"{ds} | {name}: C_FN {c['C_FN']:.2f}, C_FP {c['C_FP']:.2f} -> ours {s['ours']:.3f} "
                  f"[{s['ours_ci'][0]:.3f}, {s['ours_ci'][1]:.3f}], retest {s['retest_share']:.3f}; best other = {s['best_other']} "
                  f"({s['best_other_cost']:.3f})" + (f", saving {sv:.0f}% [{s['saving_vs_best_other_pct_ci'][0]:.0f}, "
                  f"{s['saving_vs_best_other_pct_ci'][1]:.0f}]" if sv is not None else '') +
                  f"; vs screen {s['saving_vs_screen then test']:.2f} [{s['saving_vs_screen then test_ci'][0]:.2f}, "
                  f"{s['saving_vs_screen then test_ci'][1]:.2f}]", flush=True)
        M = np.zeros((len(FP_AXIS), len(FN_AXIS))); L = np.zeros_like(M); Cst = np.zeros_like(M)
        for i, b in enumerate(FP_AXIS):
            for j, a in enumerate(FN_AXIS):
                C = cell_means(X, mu, p, y, a, b).mean()
                others = C.drop(OURS)
                M[i, j] = 100 * (1 - C[OURS] / others.min())
                L[i, j] = C[OURS] - others.min()          # absolute loss (> 0) or saving (< 0), full tests per battery
                Cst[i, j] = C[OURS]
        box = np.ix_((FP_AXIS >= LIT_BOX['C_FP'][0] - 1e-9) & (FP_AXIS <= LIT_BOX['C_FP'][1] + 1e-9),
                     (FN_AXIS >= LIT_BOX['C_FN'][0] - 1e-9) & (FN_AXIS <= LIT_BOX['C_FN'][1] + 1e-9))
        res[ds]['map'] = {'C_FN': FN_AXIS.tolist(), 'C_FP': FP_AXIS.tolist(), 'saving_pct': M.round(3).tolist(),
                          'loss_abs': L.round(5).tolist(), 'cost_ours': Cst.round(4).tolist(),
                          'lit_box': LIT_BOX, 'lit_saving_min': float(M[box].min()), 'lit_saving_max': float(M[box].max()),
                          'lit_saving_median': float(np.median(M[box]))}
        print(f'{ds} map: saving vs best other {M.min():.1f}% to {M.max():.1f}%; largest absolute loss {L.max():.4f}; '
              f'literature box {M[box].min():.1f}% to {M[box].max():.1f}% (median {np.median(M[box]):.1f}%)', flush=True)
    json.dump(res, open('data/results_case_study.json', 'w'), indent=1, default=float)
    print('EXIT OK')
