from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def statistics(values):
    values = np.asarray(values, dtype=np.float64)
    return {'mean':float(values.mean()) if len(values) else None,'std':float(values.std(ddof=1)) if len(values)>1 else None,'minimum':float(values.min()) if len(values) else None,'maximum':float(values.max()) if len(values) else None,'median':float(np.median(values)) if len(values) else None,'range':float(np.ptp(values)) if len(values) else None,'runs_completed':len(values)}


def mean_contributions(seed_contributions):
    arrays = [np.asarray(x, dtype=np.float64) for x in seed_contributions]
    if len(arrays)!=3 or len({x.shape for x in arrays})!=1:
        raise ValueError('Require exactly three aligned seed contribution arrays')
    return np.stack(arrays, axis=0).mean(axis=0)


def write_csv(path, rows):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
