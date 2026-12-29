"""Analysis of the 250-epoch ResEnc-M baseline, folds 0 and 1 only, paired with the 50-epoch run on the same 324 exams.
Prints the numbers used in docs/ANALYSIS_resencm_250_2026-12-29.md and writes docs/figures_2026_12_29/resencm_250_*.png.

    python eda/10_analysis_resencm_250.py                       from the CSV files in the repository
    python eda/10_analysis_resencm_250.py --maps FOLD0 FOLD1    first rebuild postprocessing_sweep.csv and missed_tumours.csv
                                                                from the two oof_final folders (needs the images' labels)
Image properties are used for diagnosis only, never as model inputs."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy import stats as st

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from pankcc import config as c  # noqa: E402
from pankcc.evaluate import _bootstrap, summarize  # noqa: E402
from pankcc.probmaps import PostProcessing, load_probability, postprocess  # noqa: E402

X, X50, FIG = R / "experiments/resencm_250", R / "experiments/resencm_50", R / "docs/figures_2026_12_29"
N = 5000
SWEEP = {"default": {}, "threshold 0.3": dict(threshold=.3), "threshold 0.1": dict(threshold=.1), "no fallback": dict(min_peak=2.),
         "all regions": dict(single=False), "all regions, 0.3": dict(single=False, threshold=.3),
         "top_ml": dict(score="top_ml"), "mean": dict(score="mean"), "all regions, top_ml": dict(single=False, score="top_ml"),
         "all regions, mean": dict(single=False, score="mean")}


def auc(a, b):
    r = st.rankdata(np.r_[a, b])
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / len(a) / len(b)


def title(s): print(f"\n===== {s}")


# ------------------------------------------------------------------ from the probability maps
def one_exam(file):
    dice = c.starter_kit("metrics").dice
    prob, case = load_probability(file), file.stem
    path = c.data_root() / "labelsTr" / f"{case}.nii.gz"
    truth = np.asanyarray(nib.load(path).dataobj) > 0 if path.is_file() else np.zeros(prob.shape, bool)
    rows = []
    for name, kw in SWEEP.items():
        mask, score = postprocess(prob, PostProcessing(**kw))
        rows.append(dict(setting=name, case=case, label=int(truth.any()), probability=score, predicted_ml=mask.sum() * 1.25 * 1.25 * 3 / 1000,
                         dice=dice(mask, truth) if truth.any() else np.nan))
    if not truth.any():
        return rows, None
    mask, _ = postprocess(prob)
    if rows[0]["dice"] >= .1:
        return rows, None
    regions, n = ndi.label(prob >= .5, np.ones((3, 3, 3)))
    mm = np.array([1.25, 1.25, 3.])
    gap = np.nan
    if mask.any():  # shortest distance from the marked region to the tumour
        gap = ndi.distance_transform_edt(~truth, sampling=mm)[mask > 0].min()
    return rows, dict(case=case, reference_ml=truth.sum() * 1.25 * 1.25 * 3 / 1000, peak_in_tumour=float(prob[truth].max()),
                      peak_anywhere=float(prob.max()), regions=n, regions_on_tumour=len(np.setdiff1d(np.unique(regions[truth]), 0)), gap_mm=gap)


def from_maps(folders):
    files = sorted(f for d in folders for f in Path(d).glob("*_MRI.npz"))
    fold = pd.read_csv(X / "cases.csv").set_index("case").fold
    assert {f.stem for f in files} == set(fold.index)
    with ProcessPoolExecutor(10) as pool:
        out = list(pool.map(one_exam, files, chunksize=4))
    t = pd.DataFrame([r for rows, _ in out for r in rows]); t["fold"] = t.case.map(fold)
    t.to_csv(X / "postprocessing_cases.csv", index=False, float_format="%.6f")
    miss = pd.DataFrame([r for _, r in out if r]); miss.insert(1, "fold", miss.case.map(fold))
    miss.to_csv(X / "missed_tumours.csv", index=False, float_format="%.4f")


a = argparse.ArgumentParser(); a.add_argument("--maps", nargs=2); a = a.parse_args()
if a.maps:
    from_maps(a.maps)

# ------------------------------------------------------------------ setup
new = pd.read_csv(X / "cases.csv").sort_values("case", ignore_index=True)
old = pd.read_csv(X50 / "cases.csv"); old = old[old.fold < 2].sort_values("case", ignore_index=True)
assert len(new) == 324 and new.label.sum() == 140 and new[["case", "fold", "label"]].equals(old[["case", "fold", "label"]])
HIT = c.starter_kit("metrics").LOCALIZATION_DICE


def stats(d):
    p, q = d[d.label == 1], d[d.label == 0]; h = p.dice >= HIT
    return np.array([auc(np.where(h, p.probability, 0), q.probability), p.dice.mean(), h.mean(), auc(p.probability, q.probability),
                     auc(p.probability[h], q.probability), auc(p.probability[~h], q.probability), p.dice[p.reference_ml < 4.2].mean()])


NAMES = ["localized AUROC", "Dice", "localization rate", "plain AUROC", "located vs healthy", "missed vs healthy", "Dice <4.2 mL"]
def paired(x, y, seed=0):
    """Values of x and y and the 95% bootstrap intervals of x, y and x - y, on the same resampled exams."""
    rng = np.random.default_rng(seed); i, j = np.flatnonzero(x.label == 1), np.flatnonzero(x.label == 0); B = []
    for _ in range(N):
        k = np.r_[rng.choice(i, len(i)), rng.choice(j, len(j))]; B.append((stats(x.iloc[k]), stats(y.iloc[k])))
    B = np.array(B); ci = lambda z: np.nanpercentile(z, [2.5, 97.5], axis=0).T.round(3).tolist()
    return stats(x), stats(y), ci(B[:, 0]), ci(B[:, 1]), ci(B[:, 0] - B[:, 1])


title("1 SCORES: 250 against 50 epochs, same exams")
parts = {"both folds": new.fold < 2, "fold 0": new.fold == 0, "fold 1": new.fold == 1}
with ProcessPoolExecutor(3) as pool:
    results = list(pool.map(paired, [new[s].reset_index(drop=True) for s in parts.values()], [old[s].reset_index(drop=True) for s in parts.values()]))
for name, (u, v, cu, cv, cd) in zip(parts, results):
    print(name)
    for k, n in enumerate(NAMES): print(f"   {n:20s} 50: {v[k]:.3f} {cv[k]}  250: {u[k]:.3f} {cu[k]}  change {u[k]-v[k]:+.3f} {cd[k]}")
rng = np.random.default_rng(1); obs = [abs(stats(new[new.fold == 0]) - stats(new[new.fold == 1]))]; cnt = 0; n_perm = 5000
for _ in range(n_perm):
    g = new.fold.to_numpy().copy()
    for l in (0, 1): w = np.flatnonzero(new.label == l); g[w] = rng.permutation(g[w])
    cnt = cnt + (abs(stats(new[g == 0]) - stats(new[g == 1])) >= obs[0] - 1e-12)
print("permutation p, fold 0 against fold 1", dict(zip(NAMES, ((cnt + 1) / (n_perm + 1)).round(4))))

title("2 TRAINING")
logs = [pd.read_csv(X / f"training_log_fold_{k}.csv") for k in (0, 1)]
cols = ["train_loss", "val_loss", "train_dice_patch", "val_dice_patch", "train_auroc_patch", "val_auroc_patch"]
for k, t in enumerate(logs):
    print(f"fold {k}: median {t.epoch_seconds.median():.0f} s per epoch, {t.epoch_seconds.sum()/3600:.1f} h in total")
    print(t.groupby(t.epoch // 25 * 25)[cols].mean().round(3).to_string())
    print(t.dropna(subset=["val_case_dice"])[["epoch", "val_case_localized_auroc", "val_case_dice", "val_case_localization_rate", "val_case_auroc"]].to_string())

title("3 POSITIVES")
P, O = new[new.label == 1].reset_index(drop=True), old[old.label == 1].reset_index(drop=True); Q, OQ = new[new.label == 0], old[old.label == 0]
group = lambda d: np.select([d.predicted_ml == 0, d.dice < .1, d.dice < .5], ["1 nothing", "2 wrong place", "3 poor outline"], "4 good")
P["group"], O["group"] = group(P), group(O)
print("rows: 50 epochs, columns: 250 epochs"); print(pd.crosstab(O.group, P.group, margins=True).to_string())
T = P.groupby("group").agg(n=("dice", "size"), true_ml=("reference_ml", "median"), predicted_ml=("predicted_ml", "median"))
u = np.array([((x > Q.probability) + .5 * (x == Q.probability)).mean() for x in np.where(P.dice >= .1, P.probability, 0)])
T["dice_lost"] = ((1 - P.dice) / 140).groupby(P.group).sum(); T["loc_auroc_lost"] = pd.Series((1 - u) / 140).groupby(P.group).sum(); print(T.round(3).to_string())
size = pd.cut(P.reference_ml, [0, 2, 4.2, 8, 15, 33.5, np.inf], labels=["<2", "2-4.2", "4.2-8", "8-15", "15-33.5", ">33.5"], right=False)
G = pd.DataFrame({"n": size.groupby(size, observed=True).size(), "located_50": (O.dice >= .1).groupby(size, observed=True).sum(), "located_250": (P.dice >= .1).groupby(size, observed=True).sum(),
                  "dice_50": O.dice.groupby(size, observed=True).mean(), "dice_250": P.dice.groupby(size, observed=True).mean()}); print(G.round(3).to_string())
h = P.dice >= .1; print("predicted / true volume, located\n", (P.predicted_ml / P.reference_ml)[h].groupby(size, observed=True).median().round(2).to_dict(), "| largest mask", new.predicted_ml.max().round(1))
deep = pd.read_csv(R / "eda/out/deep.csv").set_index("case"); con = P.case.map(deep.contrast)
tone = pd.cut(con, [-9, -.05, .05, 9], labels=["darker", "similar", "brighter"])
print(pd.DataFrame({"small": P.reference_ml < 4.2, "tone": tone, "hit": h, "hit50": O.dice >= .1}).groupby(["small", "tone"], observed=True).agg(["sum", "size"]).to_string())
r = np.linalg.lstsq(np.column_stack([np.ones(140), np.log(P.reference_ml)]), con, rcond=None)[0]; print("contrast after volume, located against missed: p", st.mannwhitneyu((con - r[0] - r[1] * np.log(P.reference_ml))[h], (con - r[0] - r[1] * np.log(P.reference_ml))[~h]).pvalue.round(4))

title("4 HEALTHY EXAMS")
for n, d, q in (("50", old, OQ), ("250", new, Q)):
    for k, g in [("both", q), (0, q[q.fold == 0]), (1, q[q.fold == 1])]:
        print(n, "fold", k, "n", len(g), "median", round(g.probability.median(), 3), ">=0.5:", (g.probability >= .5).sum(), ">=0.99:", (g.probability >= .99).sum(), "non-empty:", (g.predicted_ml > 0).sum(), "median mL", g.predicted_ml.median())
print(Q.nlargest(12, "probability")[["case", "fold", "probability", "predicted_ml"]].to_string())
top = lambda q: set(q.nlargest(30, "probability").case); print("top 30 false alarms shared by both runs", len(top(Q) & top(OQ)))

title("5 SHORTCUT")
nd = new.assign(neg_pct=new.case.map(deep.neg_pct)); od = old.assign(neg_pct=nd.neg_pct)
def strat(d, k):
    b = np.digitize(d.neg_pct, np.quantile(d.neg_pct, np.arange(1, k) / k)); num = den = 0
    for i in range(k):
        p, q = d.probability[(b == i) & (d.label == 1)], d.probability[(b == i) & (d.label == 0)]
        if len(p) and len(q): num += len(p) * len(q) * auc(p, q); den += len(p) * len(q)
    return num / den
for n, s in (("both", nd.fold < 2), ("fold 0", nd.fold == 0), ("fold 1", nd.fold == 1)):
    print(n, "plain AUROC within neg_pct groups (3, 4, 5, 6, 8, 10): 50", [round(strat(od[s], k), 3) for k in (3, 4, 5, 6, 8, 10)], "250", [round(strat(nd[s], k), 3) for k in (3, 4, 5, 6, 8, 10)])
    for l in (0, 1): g = nd[s & (nd.label == l)]; print("    label", l, "neg_pct against probability", np.round(st.spearmanr(g.neg_pct, g.probability), 3), "noise", np.round(st.spearmanr(g.case.map(deep.noise), g.probability), 4))
q0 = nd[(nd.fold == 0) & (nd.label == 0)]; b = pd.qcut(q0.neg_pct.rank(method="first"), 4, labels=False)
print("fold 0 healthy, median probability by neg_pct quarter, 50:", od.probability[q0.index].groupby(b).median().round(3).tolist(), "250:", q0.probability.groupby(b).median().round(3).tolist())

title("6 SETTINGS (from the maps)")
sw = pd.read_csv(X / "postprocessing_cases.csv").merge(new[["case", "reference_ml"]], on="case"); tabs = {k: g.sort_values("case", ignore_index=True) for k, g in sw.groupby("setting")}
boot = _bootstrap(tabs, N); rows = []
for k in SWEEP:
    t = tabs[k]; s = stats(t); e = boot[k] - boot["default"]; ci = np.percentile(e, [2.5, 97.5], axis=0).round(3)
    rows.append(dict(setting=k, localized_auroc=s[0], d_auroc=s[0] - stats(tabs["default"])[0], auroc_ci=ci[:, 0].tolist(), dice=s[1], d_dice=s[1] - stats(tabs["default"])[1], dice_ci=ci[:, 1].tolist(),
                     located=int((t.dice >= .1).sum()), auroc_fold0=stats(t[t.fold == 0])[0], auroc_fold1=stats(t[t.fold == 1])[0], masks_on_healthy=int(((t.label == 0) & (t.predicted_ml > 0)).sum())))
sweep = pd.DataFrame(rows).round(4); sweep.to_csv(X / "postprocessing_sweep.csv", index=False); print(sweep.to_string())

title("7 MISSED TUMOURS (from the maps)")
M = pd.read_csv(X / "missed_tumours.csv"); M["seen"] = np.select([M.peak_in_tumour >= .5, M.peak_in_tumour >= .05], ["marked, other region chosen or too small", "weak signal"], "no signal")
print(M.groupby("seen").agg(n=("case", "size"), median_ml=("reference_ml", "median"), gap=("gap_mm", "median")).to_string()); print(M.groupby(["fold", "seen"]).size().to_string())
print("gap to the tumour, mm", M.gap_mm.describe().round(1).to_dict(), "within 10 mm:", (M.gap_mm <= 10).sum(), "over 30 mm:", (M.gap_mm > 30).sum())
print(M.nlargest(10, "reference_ml").to_string())
prob, qv, near = new.set_index("case").probability, Q.probability.to_numpy(), M.gap_mm <= 10
for n, s in (("mark within 10 mm", near), ("no signal, and mark further away or absent", (M.peak_in_tumour < .05) & ~near)):
    x = prob[M.case[s]].to_numpy(); B = [auc(rng.choice(x, len(x)), rng.choice(qv, len(qv))) for _ in range(3000)]
    print(n, len(x), "missed cancers against healthy, AUROC", round(auc(x, qv), 3), np.percentile(B, [2.5, 97.5]).round(3))

# ------------------------------------------------------------------ figures
BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True, "axes.titlesize": 10, "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 160})
FIG.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(2, 2, figsize=(9.5, 5.2), sharex=True, sharey="row", layout="constrained")
for k, t in enumerate(logs):
    for i, m in enumerate(("dice", "auroc")):
        for s, col, n in (("train", ORANGE, "Training"), ("val", BLUE, "Validation")): ax[i, k].plot(t.epoch + 1, t[f"{s}_{m}_patch"].rolling(9, min_periods=1).mean(), color=col, lw=2, label=n)
        ax[i, k].grid(axis="y", color=GRID, lw=.7)
    ax[0, k].set_title(f"Fold {k}"); ax[1, k].set_xlabel("Epoch")
ax[0, 0].set_ylabel("Patch Dice"); ax[1, 0].set_ylabel("Patch AUROC"); ax[0, 0].legend(loc="upper left")
fig.suptitle("9-epoch means", fontsize=9, color=GREY, x=.99, ha="right"); fig.savefig(FIG / "resencm_250_training.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
x = np.arange(len(G))
for dx, k, col, n in ((-.2, "located_50", "#a9c9f0", "50 epochs"), (.2, "located_250", BLUE, "250 epochs")):
    ax[0].bar(x + dx, G[k] / G.n * 100, .38, color=col, label=n)
    for i, v in enumerate(G[k]): ax[0].text(i + dx, v / G.n.iloc[i] * 100 + 1.5, v, ha="center", color=INK, fontsize=8)
ax[0].set(xticks=x, xticklabels=[f"{i}\nn={n}" for i, n in zip(G.index, G.n)], title="Tumours located, by true volume (mL)", ylabel="Located (% with Dice ≥ 0.1)", ylim=(0, 118)); ax[0].legend(loc="upper left", ncols=2); ax[0].grid(axis="y", color=GRID, lw=.7)
box = [d[(d.label == 0) & (d.fold == k)].probability for k in (0, 1) for d in (old, new)]
for i, b in enumerate(box):
    ax[1].scatter(i + np.random.default_rng(i).uniform(-.22, .22, len(b)), b, s=9, color=[BLUE, BLUE][i % 2], alpha=.35, lw=0); ax[1].hlines(b.median(), i - .32, i + .32, color=ORANGE, lw=2.5)
    ax[1].text(i + .34, b.median(), f"{b.median():.2f}", color=INK, va="center", fontsize=8)
ax[1].set(xticks=range(4), xticklabels=["Fold 0\n50 epochs", "Fold 0\n250 epochs", "Fold 1\n50 epochs", "Fold 1\n250 epochs"], xlim=(-.5, 3.8), title="Probability of healthy exams (line: median)", ylabel="Probability"); ax[1].grid(axis="y", color=GRID, lw=.7)
fig.savefig(FIG / "resencm_250_errors.png"); plt.close(fig)
