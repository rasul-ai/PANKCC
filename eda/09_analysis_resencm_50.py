"""Analysis of the 50-epoch ResEnc-M baseline, from the CSV files in the repository only.
Prints every number used in docs/ANALYSIS_resencm_50_2026-12-27.md and writes docs/figures_2026_12_26/resencm_50_*.png.
Usage: python eda/09_analysis_resencm_50.py   (under a minute)
Image properties are used here for diagnosis only, never as model inputs."""
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as st
from scipy.optimize import minimize

R = Path(__file__).resolve().parents[1]
X, FIG = R / "experiments/resencm_50", R / "docs/figures_2026_12_26"
FIG.mkdir(parents=True, exist_ok=True)
N_BOOT, N_PERM = 4000, 20000
rng = np.random.default_rng(20261227)
BLUE, ORANGE, AQUA, INK, GREY, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
                     "axes.edgecolor": "#c2c2c2", "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                     "axes.titlesize": 10, "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 160})


def title(s): print(f"\n===== {s}")


def auc(a, b):
    r = st.rankdata(np.r_[a, b])
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / len(a) / len(b)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p)
    out = np.empty_like(p); out[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return out


# ------------------------------------------------------------------ setup
spec = importlib.util.spec_from_file_location("metrics", next((R / "pinkcc-challenge-starter-kit").rglob("metrics.py")))
kit = importlib.util.module_from_spec(spec); spec.loader.exec_module(kit)
d = pd.read_csv(X / "cases.csv"); S = json.loads((X / "summary.json").read_text())
splits = json.loads((R / "splits/splits_3fold.json").read_text())
assert len(d) == 486 and d.label.sum() == 211 and not d.case.duplicated().any() and (d.fold.value_counts() == 162).all()
assert all(set(d.case[d.fold == k]) == set(s["val"]) for k, s in enumerate(splits))
for g, ref in [(d, S["all"])] + [(d[d.fold == k], S["per_fold"][str(k)]) for k in range(3)]:
    dices = [None if np.isnan(x) else x for x in g.dice]
    own = dict(localized_auroc=kit.localized_auroc(g.label, g.probability, dices), dice=g.dice.mean(), auroc_standard=kit.auroc(g.label, g.probability),
               localization_rate=(g.dice.dropna() >= .1).mean(), false_positive_masks=((g.label == 0) & (g.predicted_ml > 0)).sum())
    assert all(abs(own[k] - ref[k]) < 1e-4 for k in own), own
title("SETUP: counts, folds and scores match summary.json")
deep = pd.read_csv(R / "eda/out/deep.csv").drop(columns=["cls", "ml"])
scan = pd.read_csv(R / "eda/out/cases.csv")[["case", "ncomp", "largest_frac", "cx", "cy", "cz", "touch_border", "nslices"]]
m = d.merge(deep, on="case", validate="1:1").merge(scan, on="case", validate="1:1"); assert len(m) == 486
y, pr, f = m.label.values, m.probability.values, m.fold.values
hit = (m.dice >= .1).values; loc = np.where((y == 1) & ~hit, 0, pr); dice = m.dice.values
ip, iq = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
P, Q = m.iloc[ip].copy(), m.iloc[iq].copy(); H = hit[ip]
METRICS = ["localized AUROC", "Dice", "plain AUROC", "localization rate"]
met = lambda a, b: np.array([auc(loc[a], loc[b]), dice[a].mean(), auc(pr[a], pr[b]), hit[a].mean()])

# ------------------------------------------------------------------ 1 folds
title("1 FOLDS")
def show(name, a, b):
    B = np.array([met(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(N_BOOT)]); lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    print(name, " | ".join(f"{k} {v:.3f} [{l:.3f}, {h:.3f}]" for k, v, l, h in zip(METRICS, met(a, b), lo, hi)))
show("all", ip, iq)
for k in range(3): show(f"fold {k}", ip[f[ip] == k], iq[f[iq] == k])
per_fold = lambda g: np.array([met(ip[g[ip] == k], iq[g[iq] == k]) for k in range(3)])
obs = per_fold(f); print("mean of the three folds", dict(zip(METRICS, obs.mean(0).round(3))))
cnt = np.zeros(4)
for _ in range(N_PERM):
    g = f.copy(); g[ip] = rng.permutation(g[ip]); g[iq] = rng.permutation(g[iq]); cnt += np.ptp(per_fold(g), axis=0) >= np.ptp(obs, axis=0) - 1e-12
p = (cnt + 1) / (N_PERM + 1); print("permutation p of the range over folds", dict(zip(METRICS, p.round(3))), "Holm", holm(p).round(3))
for v in ["reference_ml", "contrast", "sep_auc", "neg_pct", "zero_pct", "noise", "body_w_mm"]:
    for l, G in ((1, P), (0, Q)):
        if G[v].notna().any(): print(f"  {v:13s} label {l} medians", G.groupby("fold")[v].median().round(4).tolist(), "Kruskal p", round(st.kruskal(*[x[v].dropna() for _, x in G.groupby("fold")]).pvalue, 3))
print("small tumours per fold", P[P.reference_ml < 4.2].fold.value_counts().sort_index().tolist())

# ------------------------------------------------------------------ 2 training
title("2 TRAINING")
logs = [pd.read_csv(X / f"training_log_fold_{k}.csv") for k in range(3)]
for k, t in enumerate(logs):
    a, b = t[t.epoch.between(30, 39)], t[t.epoch >= 40]; c = ["train_loss", "val_loss", "train_dice_patch", "val_dice_patch"]
    e = t.iloc[-1]; s = S["per_fold"][str(k)]
    print(f"fold {k} epochs 30-39", a[c].mean().round(3).tolist(), "40-49", b[c].mean().round(3).tolist(), c)
    print(f"   last-epoch exam check, no mirroring: Dice {e.val_case_dice:.3f}, localized {e.val_case_localized_auroc:.3f} | final, mirroring: {s['dice']:.3f}, {s['localized_auroc']:.3f}")

# ------------------------------------------------------------------ 3 positives
title("3 POSITIVES")
order = ["nothing", "wrong place", "poor outline", "good"]
P["group"] = np.select([P.predicted_ml == 0, P.dice < .1, P.dice < .5], order[:3], order[3])
P["ratio"] = P.predicted_ml / P.reference_ml
P["abs_contrast"] = P.contrast.abs()
u = np.array([((x > pr[iq]) + .5 * (x == pr[iq])).mean() for x in loc[ip]])
T = P.groupby("group")[["reference_ml", "predicted_ml", "contrast", "sep_auc", "cx", "cy", "cz", "noise", "probability", "hd95_mm"]].median().loc[order]
T.insert(0, "n", P.group.value_counts()); T["dice_points_lost"] = ((1 - P.dice) / 211).groupby(P.group).sum(); T["loc_auroc_lost"] = pd.Series((1 - u) / 211, P.index).groupby(P.group).sum()
print(T.round(3).to_string()); print("losses sum to", T.dice_points_lost.sum().round(4), T.loc_auroc_lost.sum().round(4))
a_hit = auc(pr[ip][H], pr[iq]); a_miss = auc(pr[ip][~H], pr[iq])
B = [(auc(rng.choice(pr[ip][H], H.sum()), q := rng.choice(pr[iq], 275)), auc(rng.choice(pr[ip][~H], (~H).sum()), q)) for _ in range(N_BOOT)]
print(f"located vs healthy AUROC {a_hit:.3f}, missed vs healthy {a_miss:.3f}, 95%", np.percentile(B, [2.5, 97.5], axis=0).T.round(3).tolist(), f"; {H.mean():.4f} x {a_hit:.4f} = {H.mean()*a_hit:.4f}")
P["size"] = pd.cut(P.reference_ml, [0, 4.2, 33.5, np.inf], labels=["<4.2", "4.2-33.5", ">33.5"], right=False)
print(pd.crosstab(P["size"], P.group)[order]); print("ratio predicted/true, located tumours\n", P[H].groupby("size", observed=True).ratio.describe().round(2).to_string())
print("largest predicted mask", m.predicted_ml.max().round(1), "mL; missed exams with a mask under 0.5 mL", int((P[~H].predicted_ml < .5).sum()))
def logit(cols):
    Z = np.column_stack([np.ones(211)] + [st.zscore(c) for c in cols]); s = np.where(H, 1, -1)
    r = minimize(lambda w: np.logaddexp(0, -s * (Z @ w)).sum(), np.zeros(Z.shape[1])); return -r.fun, r.x
lv = np.log(P.reference_ml); base = logit([lv])[0]; rows = []
for v in ["contrast", "abs_contrast", "sep_auc", "cx", "cy", "cz", "elong", "tum_cv", "noise", "edge_mm_z", "neg_pct"]:
    L, w = logit([lv, P[v]]); rows.append((v, auc(P[v][H], P[v][~H]), w[2], st.chi2.sf(max(0, 2 * (L - base)), 1)))
A = pd.DataFrame(rows, columns=["property", "AUROC located", "coef after volume", "p"]); A["holm"] = holm(A.p)
print("volume alone: AUROC", auc(lv[H], lv[~H]).round(3), "p", st.mannwhitneyu(lv[H], lv[~H]).pvalue); print(A.round(4).to_string())
P["tone"] = pd.cut(P.contrast, [-9, -.05, .05, 9], labels=["darker >5%", "similar", "brighter >5%"])
print(P.assign(hit=H, small=P.reference_ml < 4.2).groupby(["small", "tone"], observed=True).hit.agg(["mean", "sum", "size"]).round(2).to_string())
print("brighter vs not, located, per fold", [(round(H[(P.fold == k) & (P.contrast > .05)].mean(), 2), round(H[(P.fold == k) & (P.contrast <= .05)].mean(), 2)) for k in range(3)])
print("contrast vs neg_pct in positives", st.spearmanr(P.contrast, P.neg_pct))
print(P[(P.ncomp > 1) | (P.touch_border == True)][["case", "reference_ml", "ncomp", "touch_border", "dice"]].to_string())

# ------------------------------------------------------------------ 4 negatives
title("4 NEGATIVES")
print("quantiles", Q.probability.quantile([.05, .25, .5, .75, .95]).round(4).to_dict(), "| >=0.5:", (Q.probability >= .5).sum(), ">=0.9:", (Q.probability >= .9).sum(), "non-empty:", (Q.predicted_ml > 0).sum(), "median mL", Q.predicted_ml.median())
print("positives >=0.5:", (P.probability >= .5).sum(), "| highest probability per fold", m.groupby("fold").probability.max().round(5).tolist())
print("positives / negatives at 0.99 or more:", (P.probability >= .99).sum(), (Q.probability >= .99).sum())
C = ["case", "fold", "probability", "predicted_ml", "neg_pct", "zero_pct", "noise"]
print(Q.nlargest(15, "probability")[C].round(5).to_string()); print("fold 2 top 5\n", Q[Q.fold == 2].nlargest(5, "probability")[C].round(5).to_string()); print("largest masks\n", Q.nlargest(6, "predicted_ml")[C].round(4).to_string())

# ------------------------------------------------------------------ 5 shortcut
title("5 SHORTCUT")
rows = []
for v in ["neg_pct", "zero_pct", "pad_bottom", "noise", "body_w_mm"]:
    for l, G in (("neg", Q), ("pos", P)): r = st.spearmanr(G[v], G.probability, nan_policy="omit"); rows.append((v, l, r.statistic, r.pvalue))
A = pd.DataFrame(rows, columns=["property", "class", "rho", "p"]); A["holm"] = holm(A.p); print(A.round(4).to_string())
print("neg_pct within negatives, per fold", [tuple(np.round(st.spearmanr(g.neg_pct, g.probability), 4)) for _, g in Q.groupby("fold")])
v = m.neg_pct.values
def strat(a, b, ed, s=pr):
    ba, bb = np.digitize(v[a], ed), np.digitize(v[b], ed); num = den = 0
    for k in np.intersect1d(ba, bb): w = (ba == k).sum() * (bb == k).sum(); num += w * auc(s[a[ba == k]], s[b[bb == k]]); den += w
    return num / den
res = []
for k in (3, 4, 5, 6, 8, 10, 20):
    ed = np.quantile(v, np.arange(1, k) / k); B = []
    for _ in range(2000): a, b = rng.choice(ip, 211), rng.choice(iq, 275); s = strat(a, b, ed); B.append((s, s - auc(pr[a], pr[b])))
    (l, dl), (h, dh) = np.percentile(B, [2.5, 97.5], axis=0); res.append((k, strat(ip, iq, ed), l, h, dl, dh, strat(ip, iq, ed, loc)))
R5 = pd.DataFrame(res, columns=["groups", "auroc", "lo", "hi", "change_lo", "change_hi", "localized"]); print(R5.round(3).to_string())
ed = np.quantile(v, [.2, .4, .6, .8]); print("5 groups, positives/negatives", [(int((np.digitize(v[ip], ed) == k).sum()), int((np.digitize(v[iq], ed) == k).sum())) for k in range(5)])

# ------------------------------------------------------------------ 6 review list
title("6 REVIEW")
print(P[~H].nlargest(8, "reference_ml")[["case", "fold", "reference_ml", "predicted_ml", "probability", "contrast", "hd95_mm"]].round(3).to_string())
print(P[P.reference_ml > 33.5].nsmallest(4, "dice")[["case", "reference_ml", "predicted_ml", "dice"]].round(3).to_string())
sw = pd.read_csv(X / "postprocessing_sweep.csv"); print((sw.assign(located=sw.localization_rate * 211)[["threshold", "min_peak", "single", "score", "localized_auroc", "dice", "located"]]).round(4).to_string())

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.3), layout="constrained")
bins = [0, 2, 4.2, 8, 15, 33.5, np.inf]; names = ["<2", "2-4.2", "4.2-8", "8-15", "15-33.5", ">33.5"]
g = pd.Series(H, P.index).groupby(pd.cut(P.reference_ml, bins, labels=names, right=False), observed=True).agg(["mean", "sum", "size"])
ax[0].bar(names, g["mean"] * 100, .6, color=BLUE)
for i, r in enumerate(g.itertuples()): ax[0].text(i, r.mean * 100 + 2, f"{int(r.sum)} of {r.size}", ha="center", color=INK)
ax[0].set(title="Tumours located, by true volume", xlabel="True tumour volume (mL)", ylabel="Located (% with Dice ≥ 0.1)", ylim=(0, 108)); ax[0].grid(axis="y", color=GRID, lw=.7)
q = P[P.predicted_ml > 0]; h = q.dice >= .1
for s, c, n in ((h, BLUE, "Located"), (~h, ORANGE, "Wrong place")): ax[1].scatter(q.reference_ml[s], q.predicted_ml[s], s=26, color=c, edgecolor="white", lw=.7, label=n)
ax[1].plot([.4, 300], [.4, 300], color=GREY, lw=1, ls="--"); ax[1].text(150, 200, "equal", color=GREY, ha="right")
ax[1].set(xscale="log", yscale="log", title="Large tumours are outlined too small", xlabel="True volume (mL)", ylabel="Predicted volume (mL)"); ax[1].legend(loc="lower right"); ax[1].grid(color=GRID, lw=.7)
fig.savefig(FIG / "resencm_50_errors.png"); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(9.5, 2.9), sharey=True, layout="constrained")
for k, t in enumerate(logs):
    for c, col, n in (("train_dice_patch", ORANGE, "Training"), ("val_dice_patch", BLUE, "Validation")): ax[k].plot(t.epoch + 1, t[c].rolling(5, min_periods=1).mean(), color=col, lw=2, label=n)
    ax[k].set(title=f"Fold {k}", xlabel="Epoch"); ax[k].grid(axis="y", color=GRID, lw=.7)
ax[0].set_ylabel("Patch Dice (5-epoch mean)"); ax[0].legend(loc="upper left"); fig.savefig(FIG / "resencm_50_training.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.2, 3), layout="constrained")
ax.axhline(S["all"]["auroc_standard"], color=GREY, lw=1, ls="--"); ax.text(len(R5) - .3, S["all"]["auroc_standard"] + .006, "all exams: 0.757", color=GREY)
ax.errorbar(range(len(R5)), R5.auroc, [R5.auroc - R5.lo, R5.hi - R5.auroc], fmt="o", ms=8, color=BLUE, lw=2)
for i, a in enumerate(R5.auroc): ax.text(i + .12, a - .004, f"{a:.3f}", va="top", color=INK)
ax.set(xticks=range(len(R5)), xticklabels=R5.groups, xlim=(-.4, len(R5) + .9), xlabel="Number of equal-sized neg_pct groups", ylabel="Plain AUROC within groups", title="The drop depends on the grouping (bars: 95% intervals)"); ax.grid(axis="y", color=GRID, lw=.7)
fig.savefig(FIG / "resencm_50_shortcut.png"); plt.close(fig)
