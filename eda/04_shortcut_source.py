"""DIAGNOSTIC ONLY: which intensity statistic drives the class separation?"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
O = Path(__file__).resolve().parent / "out"; d = pd.read_csv(O / "cases.csv", dtype={"case": str}); y = d.cls.values
F = ["p1","p5","p25","p50","p75","p95","p99","p99.9","imin","imax"]
rf = lambda c: roc_auc_score(y, cross_val_predict(RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=6), d[c], y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1])
for f in F: a = roc_auc_score(y, d[f]); print(f"{f:6s} direct {max(a,1-a):.3f}  RF alone {rf([f]):.3f}  without it {rf([x for x in F if x!=f]):.3f}")
print("imin value bins"); print(pd.crosstab(pd.cut(d.imin, [-1e4,-100,-20,-10,-7,-5,-3,-1,0]), d.cls))
print("fg_frac bins"); print(pd.crosstab(pd.cut(d.fg_frac, 8), d.cls))
