"""Section 5.1 statistics: where routing errors sit (Figure 2) and how well p is calibrated near the threshold and in the tails.

Every battery (cell) weighs the same: each cycle has weight 1/n, n = the cell's number of cycles (Section 4.6).
Per-cycle counts are also reported, for comparison.
Writes data/results_threshold.json.
Usage: python3 -I threshold_stats.py
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from costs import prob_eligible  # noqa: E402

Z90 = 1.6449


def wshare(mask_num, mask_den, w):
    return float(np.sum(w * mask_num) / np.sum(w * mask_den))


if __name__ == '__main__':
    out = {}
    for ds in ['D1', 'D2']:
        r = {}
        P = pd.read_pickle(f'data/preds_step2_{ds}.pkl')          # point-rule routing of Figure 2 (Gaussian process)
        y, w = P.soh_nom.to_numpy(), P.w.to_numpy()
        dist = np.abs(y - 80)
        wrong = (y >= 80) != (P.gp.to_numpy() >= 80)
        near, far = dist < 1, dist >= 3
        r['errors_within_1pt_share_of_errors'] = wshare(wrong & near, wrong, w)
        r['misrouted_within_1pt'] = wshare(wrong & near, near, w)
        r['misrouted_beyond_3pt'] = wshare(wrong & far, far, w)
        r['per_cycle'] = {'errors_within_1pt_share_of_errors': float((wrong & near).sum() / wrong.sum()),
                          'misrouted_within_1pt': float((wrong & near).sum() / near.sum()),
                          'misrouted_beyond_3pt': float((wrong & far).sum() / far.sum())}
        contrib = pd.Series(w * (wrong & far)).groupby(P.cell_id.to_numpy()).sum() / np.sum(w * far)
        n_cyc = P.groupby('cell_id').size()
        top = contrib.sort_values(ascending=False).head(4)
        r['beyond_3pt_top4_cells'] = {c: {'contribution': float(v), 'cycles': int(n_cyc[c])} for c, v in top.items()}
        X = pd.read_pickle(f'data/preds_step3_{ds}.pkl')         # calibrated predictions (Section 5.1)
        y, w = X.soh_nom.to_numpy(), X.w.to_numpy()
        for m in ['gp', 'xgb']:
            mu, sd, s = X[m + '_mu'].to_numpy(), X[m + '_sd'].to_numpy(), X[m + '_s'].to_numpy()
            p = prob_eligible(mu, sd, s)
            cover = np.abs(y - mu) <= Z90 * s * sd
            sel = np.abs(y - 80) < 3                                # true SoH within 3 points of the threshold
            r[m] = {'near_cover90': wshare(cover & sel, sel, w), 'near_mean_p': wshare(p * sel, sel, w),
                    'near_share_eligible': wshare((y >= 80) & sel, sel, w),
                    'quantile_crossing_rows': int(np.sum(sd <= 1.0001e-3)) if m == 'xgb' else None}
            for lo, hi in [(0.98, 1.01), (0.95, 0.98)]:
                b = (p >= lo) & (p < hi)
                r[m][f'p_{lo}_{hi}'] = {'mean_p': wshare(p * b, b, w), 'share_eligible': wshare((y >= 80) & b, b, w),
                                        'n_rows': int(b.sum())}
        out[ds] = r
        print(ds, json.dumps(r, indent=1), flush=True)
    json.dump(out, open('data/results_threshold.json', 'w'), indent=1)
    print('EXIT OK')
