"""Statistics for the report. Usage: 07_stats.py describe|shortcut|prior"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
O = Path(__file__).resolve().parent / "out"
c = pd.read_csv(O / "cases.csv", dtype={"case": str}); d = pd.read_csv(O / "deep.csv", dtype={"case": str}); assert (c.case == d.case).all()
A = np.load(O / "arrays.npz"); y = d.cls.values; P = d[d.cls == 1]; cp = c[c.cls == 1]
def describe():
    for k in ("sform", "qform", "units", "slope", "pad_bottom", "pad_top", "edge_lr", "edge_ap", "gap_slices"): print(k, pd.crosstab(d[k], d.cls).to_dict("index") if d[k].nunique() < 12 else d[k].describe().to_dict())
    print("any pad", pd.crosstab((d.pad_bottom + d.pad_top) > 0, d.cls).to_dict("index"))
    f = ["neg_pct", "zero_pct", "body_w_mm", "body_ap_mm", "noise", "t_x", "t_y", "t_z", "t_hp"] + [k for k in d if k[0] == "o" and k[1:].isdigit()]
    from sklearn.metrics import roc_auc_score
    for k in f: v = d[k].fillna(d[k].median()); print(f"{k:11s} neg med {v[y==0].median():9.4f} [{v[y==0].quantile(.05):.4f},{v[y==0].quantile(.95):.4f}]  pos med {v[y==1].median():9.4f} [{v[y==1].quantile(.05):.4f},{v[y==1].quantile(.95):.4f}]  AUC {roc_auc_score(y, v):.3f}")
    print(P[["ml", "eq_diam", "axial_diam", "elong", "max_area_cm2", "d_dil", "d_ero", "d_z1", "d_xy5", "tum_med", "tum_cv", "contrast", "sep_auc", "edge_mm_z"]].describe(percentiles=[.05, .25, .5, .75, .95]).T.round(3).to_string())
    b = pd.cut(P.ml, [0, 4.2, 33.5, 1e9], labels=["<4.2", "4.2-33.5", ">33.5"]); print(P.groupby(b, observed=True)[["axial_diam", "eq_diam", "max_area_cm2", "d_dil", "d_ero", "d_z1", "d_xy5", "contrast", "sep_auc", "tum_cv"]].median().round(3).to_string()); print(b.value_counts(sort=False).to_dict(), "slices", cp.nslices.groupby(b, observed=True).median().to_dict())
    print("axial diam <20/20-40/>40:", pd.cut(P.axial_diam, [0, 20, 40, 1e3]).value_counts(sort=False).tolist(), "sep_auc<.6:", (P.sep_auc < .6).sum(), ">.8:", (P.sep_auc > .8).sum())
    print("tumour voxel share of volume %", (cp.vox / 3833856 * 100).describe().round(4).to_dict(), "all exams", cp.vox.sum() / 3833856 / 486 * 100)
    print("spearman ml vs contrast, sep_auc", P.ml.corr(P.contrast, method="spearman"), P.ml.corr(P.sep_auc, method="spearman"))
    print("centroid x mm rel. to midline (left +)", ((128 - cp.cx) * -1.25).describe().round(1).to_dict(), "| right side of centre:", (cp.cx > 128).sum(), (cp.cx <= 128).sum())
    B = A["bbox"]; u = A["union"]; print("union", u, "mm", (u[3:] - u[:3] + 1) * [1.25, 1.25, 3], "vol share", np.prod(u[3:] - u[:3] + 1) / 3833856)
    for q in (.01, .025, .05): lo, hi = np.quantile(B[:, :3], q, axis=0, method="lower"), np.quantile(B[:, 3:], 1 - q, axis=0, method="higher"); print("box q", q, lo, hi, "fully inside", ((B[:, :3] >= lo) & (B[:, 3:] <= hi)).all(1).sum())
    ext = B[:, 3:] - B[:, :3] + 1; print("bbox extents p95/max", np.quantile(ext, .95, axis=0), ext.max(0))
    X = A["small"].reshape(486, -1); X = X - X.mean(0); X /= np.linalg.norm(X, axis=1, keepdims=True); G = X @ X.T; np.fill_diagonal(G, -1); i, j = np.triu_indices(486, 1); o = np.argsort(-G[i, j])[:8]; print("top similar pairs", [(d.case[i[k]], d.case[j[k]], y[i[k]], y[j[k]], round(float(G[i[k], j[k]]), 3)) for k in o])
    def se(a, m, n): q1, q2 = a / (2 - a), 2 * a * a / (1 + a); return ((a * (1 - a) + (m - 1) * (q1 - a * a) + (n - 1) * (q2 - a * a)) / m / n) ** .5
    for a in (.7, .8, .9): print("AUROC", a, "95% half-width public", round(1.96 * se(a, 25, 25), 3), "final", round(1.96 * se(a, 85, 75), 3), "dev", round(1.96 * se(a, 211, 275), 3), "dev ICM", round(1.96 * se(a, 119, 180), 3))
def shortcut():
    from sklearn.ensemble import RandomForestClassifier as RF
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline as mp
    from sklearn.preprocessing import StandardScaler as SS
    from sklearn.model_selection import StratifiedKFold as K, cross_val_predict as cvp
    from sklearn.metrics import roc_auc_score as auc
    from multiprocessing.pool import ThreadPool
    raw = ["p1", "p5", "p25", "p50", "p75", "p95", "p99", "p99.9", "imin", "imax"]; o = [k for k in d if k[0] == "o" and k[1:].isdigit()]
    F = {"raw brightness (10 stats)": c[raw], "raw, minimum excluded": c[[k for k in raw if k != "imin"]], "raw, min and max excluded": c[raw[:8]], "median-scaled, outside tumour box": d[o], "texture, rank-normalised, outside box": d[["t_x", "t_y", "t_z", "t_hp"]],
         "body size/coverage/padding": d[["body_w_mm", "body_ap_mm", "pad_bottom", "pad_top", "zero_pct"]].fillna(d.body_w_mm.median()), "negative-voxel stats only": pd.concat([c.imin, d.neg_pct], axis=1), "shuffled labels (control)": None}
    rng = np.random.default_rng(0)
    def one(a):
        k, s = a; yy = np.random.default_rng(s).permutation(y) if F[k] is None else y; X = c[raw] if F[k] is None else F[k]
        return auc(yy, cvp(RF(200, min_samples_leaf=5, random_state=s), X, yy, cv=K(5, shuffle=True, random_state=s), method="predict_proba")[:, 1])
    J = [(k, s) for k in F for s in range(3)]; r = ThreadPool(4).map(one, J)
    for i, k in enumerate(F): v = r[3 * i:3 * i + 3]; print(f"{k:42s} {np.mean(v):.3f} ({min(v):.3f}-{max(v):.3f})")
    for n, X in (("thumbnail, rank-normalised, box blanked", A["smallo"]), ("thumbnail, rank-normalised, whole", A["small"])):
        v = [auc(y, cvp(mp(PCA(40, random_state=0), SS(), LR(C=.05, max_iter=500)), X.reshape(486, -1), y, cv=K(5, shuffle=True, random_state=s), method="predict_proba")[:, 1]) for s in range(3)]; print(f"{n:42s} {np.mean(v):.3f} ({min(v):.3f}-{max(v):.3f})")
def prior():
    from sklearn.model_selection import KFold
    M = A["masks"].reshape(211, -1); D = []; T = []
    for tr, te in KFold(5, shuffle=True, random_state=0).split(M):
        m = M[tr].mean(0); best = max(((np.mean([2 * (M[i] & (m > t)).sum() / (M[i].sum() + (m > t).sum()) for i in tr[::3]])), t) for t in (.03, .05, .08, .1, .13, .16, .2))[1]; T.append(best); q = m > best
        D += [(i, 2 * (M[i] & q).sum() / (M[i].sum() + q.sum())) for i in te]
    v = pd.Series(dict(D)).sort_index().values; ml = P.ml.values; print("thresholds", T, "location-only Dice", v.mean().round(3), "Dice>=.1 rate", (v >= .1).mean().round(3), "small", (v[ml < 4.2] >= .1).mean().round(3), "mid", (v[(ml >= 4.2) & (ml < 33.5)] >= .1).mean().round(3), "large", (v[ml >= 33.5] >= .1).mean().round(3)); np.save(O / "prior_dice.npy", v)
globals()[sys.argv[1]]()
