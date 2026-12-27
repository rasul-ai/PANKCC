"""Montages and summary charts -> eda/out/*.png (needs out/cases.csv)"""
from pathlib import Path
import nibabel as nib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[1] / "dataset/training_ds"; O = Path(__file__).resolve().parent / "out"
d = pd.read_csv(O / "cases.csv", dtype={"case": str}); P = d[d.cls == 1].sort_values("ml").reset_index(drop=True); N = d[d.cls == 0]
B, OR, INK, MUT = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc", "text.color": INK,
                     "axes.labelcolor": MUT, "xtick.color": MUT, "ytick.color": MUT, "axes.titleweight": "bold", "axes.titlelocation": "left"})
L = lambda k, c: np.asanyarray(nib.load(R / k / f"{c}.nii.gz").dataobj)
win = lambda a: dict(cmap="gray", vmin=0, vmax=np.percentile(a[a > 0], 99))

def positives(n=12, k=3, size=(16, 11.8), name="positives", title=True, fs=9):
    q = P.iloc[np.linspace(3, len(P) - 4, n).round().astype(int)]
    fig, ax = plt.subplots(n // k, 2 * k, figsize=size)
    for i, r in enumerate(q.itertuples()):
        a, m = L("imagesTr", r.case), L("labelsTr", r.case) > 0
        z = m.sum((0, 1)).argmax(); s, t = a[:, :, z].T, m[:, :, z].T
        cy, cx = np.argwhere(t).mean(0).astype(int); h = 40
        x0, y0 = np.clip(cx - h, 0, 256 - 2*h), np.clip(cy - h, 0, 208 - 2*h)
        A, Z = ax[i // k, 2 * (i % k)], ax[i // k, 2 * (i % k) + 1]
        A.imshow(s, origin="lower", **win(a)); A.contour(t, [.5], colors=OR, linewidths=1.2)
        Z.imshow(s, origin="lower", **win(a)); Z.contour(t, [.5], colors=OR, linewidths=1.4)
        Z.set_xlim(x0, x0 + 2*h); Z.set_ylim(y0, y0 + 2*h); A.invert_xaxis(); Z.invert_xaxis()
        A.set_title(f"{r.case}  z={z}", fontsize=fs); Z.set_title(f"zoom  {r.ml:.1f} mL", fontsize=fs)
    for x in ax.flat: x.axis("off")
    if title: fig.suptitle("12 positive exams, smallest to largest tumour (orange = label; patient's right is on the left)", x=.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .97 if title else 1)); fig.savefig(O / f"{name}.png", dpi=85 if title else 200); plt.close(fig)

def negatives(rows=3, cols=6, size=(16, 7.4), name="negatives", title=True, fs=9):
    fig, ax = plt.subplots(rows, cols, figsize=size)
    for x, r in zip(ax.flat, N.sample(rows * cols, random_state=0).itertuples()):
        a = L("imagesTr", r.case); x.imshow(a[:, :, 30].T, origin="lower", **win(a)); x.invert_xaxis(); x.set_title(r.case, fontsize=fs)
    for x in ax.flat: x.axis("off")
    if title: fig.suptitle("18 random negative exams, slice z=30", x=.01, ha="left")
    fig.tight_layout(); fig.savefig(O / f"{name}.png", dpi=85 if title else 200); plt.close(fig)

def charts(rows=2, cols=3, size=(15, 8), name="charts", dpi=90):
    fig, ax = plt.subplots(rows, cols, figsize=size); ax = ax.ravel()
    ax[0].hist(P.ml, np.geomspace(.4, 300, 28), color=B, ec="white"); ax[0].set_xscale("log")
    for v in (4.2, 33.5): ax[0].axvline(v, color=MUT, lw=1, ls="--")
    ax[0].set(title="Tumour volume (dashed: 4.2, 33.5 mL)", xlabel="mL, log scale", ylabel="exams")
    ax[1].hist(P.nslices, np.arange(.5, 34.5), color=B, ec="white"); ax[1].set(title="Slices each tumour spans (3 mm each)", xlabel="slices", ylabel="exams")
    ax[2].hist(100 * P.contrast.clip(-.5, 1), 30, color=B, ec="white"); ax[2].axvline(0, color=INK, lw=1)
    ax[2].set(title="Tumour brightness vs surrounding ring", xlabel="% difference (clipped at +100)", ylabel="exams")
    h = np.zeros((256, 208))
    for c in P.case: h += (L("labelsTr", c) > 0).any(2)
    im = ax[3].imshow(100 * h.T / len(P), origin="lower", cmap="Blues"); ax[3].invert_xaxis(); ax[3].set_title("Where tumours are (axial projection)")
    ax[3].set_xticks([]); ax[3].set_yticks([]); fig.colorbar(im, ax=ax[3], label="% of positive exams", shrink=.8)
    for k, t, x in ((4, "p99", "99th percentile intensity"), (5, "grad_z", "through-plane gradient / median")):
        b = np.linspace(d[t].min(), d[t].quantile(.995), 32)
        for c, col, l in ((0, B, "negative"), (1, OR, "positive")): ax[k].hist(d[t][d.cls == c], b, density=True, histtype="step", lw=2, color=col, label=l)
        ax[k].legend(frameon=False); ax[k].set(title=f"{x}, by class", xlabel=x, ylabel="density")
    fig.tight_layout(); fig.savefig(O / f"{name}.png", dpi=dpi); plt.close(fig)

if __name__ == "__main__":
    from multiprocessing import Process
    ps = [Process(target=f) for f in (positives, negatives, charts)]
    [p.start() for p in ps]; [p.join() for p in ps]; assert not any(p.exitcode for p in ps)
