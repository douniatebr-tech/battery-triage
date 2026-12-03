"""Counting the charge of the quick test (Section 5.3, Table 5) and the no-measurement alternatives.

q = share of a full test taken by the charge and rest of the quick test (paid by every policy that runs it);
r = cost of a retest: 1 - q on the same channel right after the rest, or 1 as a separate full test.
Every expected-cost rule (two-way, screen then test, three-way) compares against r, so r replaces 1 in its thresholds.
Policies without any measurement: retest all (cost 1), untested all to second life, untested recycle all.
Outputs data/results_charge.json:
  table5           costs and retest shares at the illustrative costs (C_FN 5, C_FP 20), Gaussian process
  grid             for every (q, r): where the three-way rule is the cheapest of all policies over the 48 settings
                   (12 cost pairs x Gaussian process and XGBoost x Datasets 1 and 2), its savings, and the cheapest cost
                   of any policy (the value of an exact passport SoH)
  literature       the literature price cases of case_study.py at q = 0, 0.5, 0.7 with r = 1 - q, all policies
Usage: python3 -I charge.py
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from case_study import CASES  # noqa: E402
from costs import prob_eligible, retest_share, row_costs, wmean  # noqa: E402

OURS = 'three-way (ours)'
GRID = [(a, b) for a in (2, 5, 10) for b in (5, 10, 20, 50)]
QR = [(0.0, 1.0), (0.5, 0.5), (0.7, 0.3), (0.5, 1.0), (0.7, 1.0)]
Q_REPORTED = [0.5, 0.7]


def preds(ds, m):
    X = pd.read_pickle(f'data/preds_step3_{ds}.pkl')
    mu = X[m + '_mu'].to_numpy()
    return mu, prob_eligible(mu, X[m + '_sd'].to_numpy(), X[m + '_s'].to_numpy()), X.soh_nom.to_numpy(), X.w.to_numpy()


def costs_at(mu, p, y, w, cfn, cfp, q, r):
    C = {k: wmean(v, w) for k, v in row_costs(mu, p, y, cfn, cfp, q, r).items()}
    C['passport (exact SoH)'] = 0.0
    return C


if __name__ == '__main__':
    P = {(ds, m): preds(ds, m) for ds in ['D1', 'D2'] for m in ['gp', 'xgb']}
    out = {'table5': {}, 'grid': {}, 'literature': {}}
    # Table 5: illustrative costs, Gaussian process
    for q, r in QR:
        key = f'q={q},r={r}'
        out['table5'][key] = {}
        for ds in ['D1', 'D2']:
            mu, p, y, w = P[(ds, 'gp')]
            C = costs_at(mu, p, y, w, 5, 20, q, r)
            C['three-way retest share'] = retest_share(mu, p, 5, 20, w, r)
            C['screen-then-test retest share'] = retest_share(mu, p, 5, 20, w, r, 'screen then test')
            out['table5'][key][ds] = C
    # grid claims
    for q, r in QR:
        rows = []
        for (ds, m), (mu, p, y, w) in P.items():
            for cfn, cfp in GRID:
                C = costs_at(mu, p, y, w, cfn, cfp, q, r)
                others = {k: v for k, v in C.items() if k not in (OURS, 'passport (exact SoH)')}
                best = min(others, key=others.get)
                rows.append({'data': ds, 'model': m, 'C_FN': cfn, 'C_FP': cfp, 'ours': C[OURS], 'best_other': best,
                             'best_other_cost': others[best], 'retest all': C['retest all'],
                             'screen then test': C['screen then test'],
                             'cheapest_any': min(others[best], C[OURS]), 'share': retest_share(mu, p, cfn, cfp, w, r)})
        G = pd.DataFrame(rows)
        win = G.ours < G.best_other_cost
        gp = G.model == 'gp'
        out['grid'][f'q={q},r={r}'] = {
            'n_settings': int(len(G)), 'three_way_cheapest': int(win.sum()),
            'exceptions': G[~win][['data', 'model', 'C_FN', 'C_FP', 'best_other']].assign(
                gap=(G.ours - G.best_other_cost)[~win].round(5)).to_dict('records'),
            'saving_vs_best_pct_where_cheapest': [float((100 * (1 - G.ours / G.best_other_cost))[win].min()),
                                                  float((100 * (1 - G.ours / G.best_other_cost))[win].max())],
            'saving_vs_screen_pct': [float((100 * (1 - G.ours / G['screen then test'])).min()),
                                     float((100 * (1 - G.ours / G['screen then test'])).max())],
            'saving_vs_retest_all_pct_gp': [float((100 * (1 - G.ours / G['retest all']))[gp].min()),
                                            float((100 * (1 - G.ours / G['retest all']))[gp].max())],
            'retest_share': [float(G.share.min()), float(G.share.max())],
            'retest_share_gp': [float(G.share[gp].min()), float(G.share[gp].max())],
            'value_of_passport_gp': [float(G.cheapest_any[gp].min()), float(G.cheapest_any[gp].max())],
            'untested_ever_cheapest': int(G.best_other.str.startswith('untested').sum()),
        }
        g = out['grid'][f'q={q},r={r}']
        print(f"q={q} r={r}: three-way cheapest in {g['three_way_cheapest']}/48; exceptions {g['exceptions']}; "
              f"passport value (GP) {g['value_of_passport_gp'][0]:.3f}-{g['value_of_passport_gp'][1]:.3f}; "
              f"saves {g['saving_vs_retest_all_pct_gp'][0]:.0f}-{g['saving_vs_retest_all_pct_gp'][1]:.0f}% vs retest all (GP)", flush=True)
    # literature cases with the charge counted, all policies including the untested ones
    for name, c in CASES.items():
        out['literature'][name] = {}
        for q in [0.0] + Q_REPORTED:
            r = 1 - q
            for ds in ['D1', 'D2']:
                mu, p, y, w = P[(ds, 'gp')]
                C = costs_at(mu, p, y, w, c['C_FN'], c['C_FP'], q, r)
                C['three-way retest share'] = retest_share(mu, p, c['C_FN'], c['C_FP'], w, r)
                C['cheapest'] = min((k for k in C if k not in ('passport (exact SoH)', 'three-way retest share')), key=C.get)
                out['literature'][name][f'q={q},{ds}'] = C
                print(f"{name:28s} q={q} {ds}: three-way {C[OURS]:.3f} (retest {C['three-way retest share']:.3f}), "
                      f"all to second life untested {C['untested: all to second life']:.3f}, recycle all {C['untested: recycle all']:.3f}"
                      f" -> cheapest: {C['cheapest']} ({C[C['cheapest']]:.3f})", flush=True)
    json.dump(out, open('data/results_charge.json', 'w'), indent=1, default=float)
    print('EXIT OK')
