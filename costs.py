"""Shared cost model for the decision policies (used by charge.py, case_study.py and figures.py).

Units: one full capacity test (charge + discharge on a test channel) costs 1.
  q  share of a full test taken by the charge (and short rest) of the quick test; every policy that runs the
     quick test pays q per battery. q = 0 gives the costs "beyond the charge" used in most of the paper.
  r  cost of a retest after the quick test: r = 1 for a separate full test, r = 1 - q when the discharge runs on
     the same channel right after the rest.
Error costs: C_FN for recycling an eligible battery (SoH >= 80%), C_FP for sending an unsuitable one to second life.
Every expected-cost rule compares against the retest cost r, so r replaces 1 in all thresholds.
Policies
  point            second life if the SoH estimate >= 80% (classifiers: p >= 0.5), else recycle   (quick test)
  two-way by cost  second life if (1-p) C_FP <= p C_FN, else recycle                               (quick test)
  screen then test recycle if p C_FN <= r, else retest; never second life untested                 (quick test)
  three-way (ours) cheapest of (1-p) C_FP, p C_FN and r                                            (quick test)
  retest all       full test of every battery, no quick test: cost 1
  untested: all to second life / recycle all   no measurement at all: cost C_FP per unsuitable / C_FN per eligible
  passport (exact SoH)                         cost 0 (reference)
"""
import numpy as np
from scipy.stats import norm

THR = 80.0
SL, RC, RT = 0, 1, 2
QUICK = ['point', 'two-way by cost', 'screen then test', 'three-way (ours)']
UNTESTED = ['untested: all to second life', 'untested: recycle all']


def prob_eligible(mu, sd, s):
    return norm.sf(THR, loc=mu, scale=s * sd)


def actions(mu, p, c_fn, c_fp, r=1.0, point_on_p=False):
    exp_sl, exp_rc = (1 - p) * c_fp, p * c_fn
    point = np.where(p >= 0.5, SL, RC) if point_on_p else np.where(mu >= THR, SL, RC)
    return {
        'point': point,
        'two-way by cost': np.where(exp_sl <= exp_rc, SL, RC),
        'screen then test': np.where(exp_rc <= r, RC, RT),
        'three-way (ours)': np.argmin(np.column_stack([exp_sl, exp_rc, np.full_like(p, r)]), axis=1),
    }


def realised(a, elig, c_fn, c_fp, q=0.0, r=1.0):
    """Cost per battery of a quick-test policy with actions a."""
    err = np.where((a == SL) & ~elig, c_fp, np.where((a == RC) & elig, c_fn, 0.0))
    return q + np.where(a == RT, r, err)


def row_costs(mu, p, y, c_fn, c_fp, q=0.0, r=1.0, point_on_p=False):
    """Realised cost per row (battery snapshot) for every policy."""
    elig = y >= THR
    out = {k: realised(a, elig, c_fn, c_fp, q, r) for k, a in actions(mu, p, c_fn, c_fp, r, point_on_p).items()}
    out['retest all'] = np.ones(len(y))
    out['untested: all to second life'] = np.where(elig, 0.0, c_fp)
    out['untested: recycle all'] = np.where(elig, c_fn, 0.0)
    return out


def retest_share(mu, p, c_fn, c_fp, w, r=1.0, policy='three-way (ours)', point_on_p=False):
    a = actions(mu, p, c_fn, c_fp, r, point_on_p)[policy]
    return float(np.sum(w * (a == RT)) / np.sum(w))


def wmean(x, w):
    return float(np.sum(w * x) / np.sum(w))
