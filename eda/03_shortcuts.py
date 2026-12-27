"""DIAGNOSTIC ONLY (never a model input, see rule 6): can crude non-tumour statistics predict the class?"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
O = Path(__file__).resolve().parent / "out"; d = pd.read_csv(O / "cases.csv", dtype={"case": str}); y = d.cls.values
G = {"intensity percentiles": ["p1","p5","p25","p75","p95","p99","p99.9","imin","imax"], "body extent": ["fg_frac","z_filled","x_extent","y_extent"], "sharpness": ["grad_xy","grad_z"], "file size": ["size_mb"]}
G["all"] = sum(G.values(), [])
for k, c in G.items():
    a = [roc_auc_score(y, cross_val_predict(RandomForestClassifier(300, min_samples_leaf=5, random_state=s, n_jobs=4), d[c], y, cv=StratifiedKFold(5, shuffle=True, random_state=s), method="predict_proba")[:, 1]) for s in range(3)]
    print(f"{k:24s} AUROC {np.mean(a):.3f} (seeds {min(a):.3f}-{max(a):.3f})")
print("volume bins <4.2 / 4.2-33.5 / >33.5:", pd.cut(d.ml.dropna(), [0,4.2,33.5,1e9]).value_counts(sort=False).tolist())
print("darker>5%:", (d.contrast < -.05).sum(), " within 5%:", (d.contrast.abs() <= .05).sum(), " brighter>5%:", (d.contrast > .05).sum())
i = d.case.str.removesuffix("_MRI"); print("id lengths by class\n", pd.crosstab(i.str.len(), d.cls)); v = i.astype(int)
print(pd.crosstab(pd.cut(v, 12), d.cls)); print("exams with 2 comps / border:", d.case[d.ncomp > 1].tolist(), d.case[d.touch_border == True].tolist())
print("negative voxels fraction-ish: imin<-100:", (d.imin < -100).sum()); print(d.nlargest(4, "ml")[["case","ml"]].values.tolist(), d.nsmallest(4, "ml")[["case","ml","nslices"]].values.tolist())
