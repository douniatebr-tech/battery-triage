"""Share of a full capacity test taken by the charge (q, Section 4.5), from the raw Zhu et al. CSV files.

For every complete cycle: charge time (current > 50 mA), discharge time (current < -50 mA); q = charge / (charge + discharge).
The raw files are not in this repository (6 GB); download them from Zenodo (see data/README.md).
Usage: python3 -I charge_time.py <raw csv> [<raw csv> ...]
       e.g. the nine Dataset 1 cells charged at 1C: Dataset_1_NCA_battery/CY25-1_1-#*.csv
"""
import sys

import numpy as np
import pandas as pd

rows = []
for f in sys.argv[1:]:
    d = pd.read_csv(f, usecols=['time/s', '<I>/mA', 'cycle number'])
    t, i, c = d['time/s'].to_numpy(), d['<I>/mA'].to_numpy(), d['cycle number'].to_numpy()
    dt = np.diff(t, append=t[-1])
    for cyc in np.unique(c):
        m = c == cyc
        rows.append({'file': f.replace('\\', '/').split('/')[-1], 'cycle': int(cyc),
                     'charge_h': float(np.sum(dt[m] * (i[m] > 50)) / 3600),
                     'discharge_h': float(np.sum(dt[m] * (i[m] < -50)) / 3600)})
R = pd.DataFrame(rows)
R = R[(R.charge_h > 0.3) & (R.discharge_h > 0.3)]          # complete cycles only
R['q'] = R.charge_h / (R.charge_h + R.discharge_h)
print(R.groupby('file')[['charge_h', 'discharge_h', 'q']].median().round(3).to_string())
print(f'all files: {len(R)} complete cycles; median charge {R.charge_h.median():.2f} h, '
      f'median discharge {R.discharge_h.median():.2f} h, median q {R.q.median():.3f}')
