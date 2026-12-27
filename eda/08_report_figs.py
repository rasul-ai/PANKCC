"""Print-size figures for the detailed report -> out/fig_*.png"""
import importlib
from multiprocessing import Process
import numpy as np, pandas as pd
F = importlib.import_module("02_figures"); plt, O, L, win, B, OR, INK, MUT = F.plt, F.O, F.L, F.win, F.B, F.OR, F.INK, F.MUT
AQ = "#00b894"; plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5}); W = 6.6
c = pd.read_csv(O / "cases.csv", dtype={"case": str}); d = pd.read_csv(O / "deep.csv", dtype={"case": str}); A = dict(np.load(O / "arrays.npz")); P = d[d.cls == 1].reset_index(drop=True); CP = c[c.cls == 1].reset_index(drop=True)
def save(f, n): f.tight_layout(); f.savefig(O / f"fig_{n}.png", dpi=200); plt.close(f)
def zoom(x, s, t, a, h=38, col=OR):
    x.imshow(s.T, origin="lower", **win(a)); q = np.argwhere(t); m = q.mean(0).astype(int)
    if t.any(): x.contour(t.T, [.5], colors=col, linewidths=1.1)
    h = max(h, int(np.ptp(q, 0).max() / 2) + 8); x.set_xlim(m[0] + h, m[0] - h); x.set_ylim(m[1] - h, m[1] + h); x.axis("off")
def slices():
    k = CP.case[(CP.ml - CP.ml.median()).abs().where((CP.nslices == 8) & (CP.ncomp == 1)).idxmin()]; a, m = L("imagesTr", k), L("labelsTr", k) > 0; z = np.flatnonzero(m.any((0, 1))); mid = m.any(2); f, ax = plt.subplots(2, 5, figsize=(W, 3))
    q = np.argwhere(mid).mean(0).astype(int)
    for x, s in zip(ax.flat, range(z[0] - 1, z[0] + 9)):
        x.imshow(a[:, :, s].T, origin="lower", **win(a)); x.set_xlim(q[0] + 36, q[0] - 36); x.set_ylim(q[1] - 36, q[1] + 36); x.axis("off"); x.set_title(f"z={s}", fontsize=7.5)
        if m[:, :, s].any(): x.contour(m[:, :, s].T, [.5], colors=OR, linewidths=1.1)
    save(f, "slices"); print("slices", k, float(CP.ml[CP.case == k].iloc[0]))
def planes():
    k = P.case[(P.ml - 15).abs().idxmin()]; a, m = L("imagesTr", k), L("labelsTr", k) > 0; q = np.argwhere(m).mean(0).round().astype(int); f, ax = plt.subplots(1, 3, figsize=(W, 2.1), width_ratios=[320, 320, 260])
    for x, i, t, asp in zip(ax, ((slice(None), slice(None), q[2]), (slice(None), q[1]), (q[0],)), ("Axial", "Coronal", "Sagittal"), (1, 2.4, 2.4)):
        x.imshow(a[i].T, origin="lower", aspect=asp, **win(a)); x.contour(m[i].T, [.5], colors=OR, linewidths=1.1); x.invert_xaxis(); x.axis("off"); x.set_title(t)
    save(f, "planes"); print("planes", k)
def extremes():
    it = [(P.ml.idxmin(), "smallest"), (P.ml.idxmax(), "largest"), (P.contrast.idxmin(), "darkest"), (P.contrast.idxmax(), "brightest"), (P.sep_auc.idxmin(), "least visible"), (P.elong.where(CP.ncomp == 1).idxmax(), "most elongated"), (int(CP.index[CP.touch_border == True][0]), "touches volume edge"), (CP.largest_frac.idxmin(), "two separate parts")]
    f, ax = plt.subplots(2, 4, figsize=(W, 4.3))
    for x, (i, t) in zip(ax.flat, it):
        a, m = L("imagesTr", P.case[i]), L("labelsTr", P.case[i]) > 0; z = m.sum((0, 1)).argmax(); zoom(x, a[:, :, z], m[:, :, z], a); x.set_title(f"{t}\n{P.case[i][:6]}, {P.ml[i]:.1f} mL", fontsize=7.5)
        print(t, P.case[i], round(P.ml[i], 2), "contrast", round(P.contrast[i], 2), "sep", round(P.sep_auc[i], 2), "elong", round(P.elong[i], 1), "parts", CP.largest_frac[i])
    save(f, "extremes")
def coverage():
    it = [(d.pad_bottom + d.pad_top).idxmax(), d.zero_pct.idxmax(), d.zero_pct.idxmin(), (d.zero_pct - d.zero_pct.median()).abs().idxmin()]; f, ax = plt.subplots(2, 4, figsize=(W, 3.1), height_ratios=[208, 173])
    for j, (i, t) in enumerate(zip(it, ("most padded slices", "most background", "least background", "typical"))):
        a = L("imagesTr", d.case[i]); ax[0, j].imshow(a[:, :, 36].T, origin="lower", **win(a)); ax[1, j].imshow(a[:, 104].T, origin="lower", aspect=2.4, **win(a)); ax[0, j].set_title(f"{t}\n{d.case[i][:6]}", fontsize=7.5); print(t, d.case[i], d.zero_pct[i], d.pad_bottom[i], d.pad_top[i])
        for x in ax[:, j]: x.invert_xaxis(); x.axis("off")
    save(f, "coverage")
def intensity():
    f, ax = plt.subplots(1, 2, figsize=(W, 2.6)); b = np.linspace(0, 6, 121); b = (b[1:] + b[:-1]) / 2
    for k, col, l in ((0, B, "negative"), (1, OR, "positive")):
        h = A["hist"][d.cls == k]; ax[0].plot(b, h.mean(0), color=col, lw=1.8, label=l); ax[0].fill_between(b, *np.quantile(h, (.1, .9), axis=0), color=col, alpha=.15, lw=0)
        ax[1].hist(d.neg_pct[d.cls == k].clip(1e-5, 1), np.geomspace(1e-5, 1, 31), histtype="step", lw=1.8, color=col, label=l)
    ax[0].set(title="Voxel brightness (mean, 10–90% band)", xlabel="intensity / exam median", ylabel="density"); ax[1].set(xscale="log", title="Voxels below zero, per exam", xlabel="% of voxels (none = leftmost bar)", ylabel="exams"); [x.legend(frameon=False) for x in ax]
    save(f, "intensity"); print("neg_pct>=.02", pd.crosstab(d.neg_pct >= .02, d.cls).to_dict("index"), "<.0005", pd.crosstab(d.neg_pct < .0005, d.cls).to_dict("index"))
def shortcut():
    r = [("Below-zero voxel statistics only", .937), ("Raw brightness (10 statistics)", .936), ("Raw brightness without min and max", .891), ("Thumbnail, brightness equalized,\ntumour area blanked", .850), ("Brightness outside tumour area,\nscaled to exam median", .832), ("Texture outside tumour area,\nbrightness equalized", .797), ("Body size, coverage, padding", .583), ("Control: shuffled labels", .513)][::-1]
    f, ax = plt.subplots(figsize=(W, 3.1)); ax.barh([a for a, _ in r], [v - .5 for _, v in r], left=.5, color=[MUT if "Control" in a else B for a, _ in r], height=.62); [ax.text(v + .006, i, f"{v:.2f}", va="center") for i, (_, v) in enumerate(r)]; ax.set(xlim=(.5, 1), xlabel="cross-validated AUROC (0.5 = chance)"); save(f, "shortcut")
def tumour():
    f, ax = plt.subplots(2, 2, figsize=(W, 4.3)); ax = ax.ravel(); h = dict(color=B, ec="white", lw=.5)
    ax[0].hist(P.ml, np.geomspace(.4, 300, 28), **h); ax[0].set(xscale="log", title="Volume (dashed: 4.2 and 33.5 mL)", xlabel="mL, log scale", ylabel="tumours"); [ax[0].axvline(v, color=MUT, ls="--", lw=.9) for v in (4.2, 33.5)]
    ax[1].hist(P.axial_diam, np.arange(10, 136, 5), **h); ax[1].set(title="Longest axial diameter", xlabel="mm", ylabel="tumours"); [ax[1].axvline(v, color=MUT, ls="--", lw=.9) for v in (20, 40)]
    ax[2].hist(CP.nslices, np.arange(1.5, 34.5), **h); ax[2].set(title="Slices spanned (3 mm each)", xlabel="slices", ylabel="tumours")
    ax[3].hist(P.elong.clip(1, 5), np.arange(1, 5.01, .2), **h); ax[3].set(title="Elongation (1 = round, clipped at 5)", xlabel="longest / shortest axis", ylabel="tumours"); save(f, "tumour")
def visibility():
    f, ax = plt.subplots(1, 2, figsize=(W, 2.5)); h = dict(color=B, ec="white", lw=.5)
    ax[0].hist(100 * P.contrast.clip(-.5, 1), 30, **h); ax[0].axvline(0, color=INK, lw=.9); ax[0].set(title="Tumour vs surrounding tissue", xlabel="brightness difference, % (clipped at 100)", ylabel="tumours")
    ax[1].hist(P.sep_auc, np.arange(.5, .941, .02), **h); ax[1].set(title="Voxel separability from surroundings", xlabel="AUROC (0.5 = indistinguishable)", ylabel="tumours"); save(f, "visibility")
def location():
    H = np.zeros((256, 208, 72), np.float32); u = A["union"]; H[u[0]:u[3]+1, u[1]:u[4]+1, u[2]:u[5]+1] = A["masks"].mean(0); f, ax = plt.subplots(1, 3, figsize=(W, 2.2), width_ratios=[320, 320, 300]); lo, hi = np.array([53, 71, 7]), np.array([173, 157, 51])
    for x, drop, t, asp in zip(ax, (2, 1, 0), ("Axial", "Coronal", "Sagittal"), (1, 2.4, 2.4)):
        k = [i for i in range(3) if i != drop]; im = x.imshow(100 * H.max(drop).T, origin="lower", cmap="Blues", aspect=asp, vmin=0, vmax=100 * H.max())
        for a, b, ls in ((u[:3], u[3:], "--"), (lo, hi, "-")): x.add_patch(plt.Rectangle((a[k[0]] - .5, a[k[1]] - .5), b[k[0]] - a[k[0]] + 1, b[k[1]] - a[k[1]] + 1, fill=False, ec=INK, ls=ls, lw=.9))
        x.invert_xaxis(); x.set_xticks([]); x.set_yticks([]); x.set_title(t); [s.set_visible(True) for s in x.spines.values()]
    f.colorbar(im, ax=ax[2], label="% of tumours", shrink=.8); save(f, "location")
def sensitivity():
    b = pd.cut(P.ml, [0, 4.2, 33.5, 1e9], labels=["under 4.2 mL", "4.2–33.5 mL", "over 33.5 mL"]); g = P.groupby(b, observed=True)[["d_dil", "d_ero", "d_xy5", "d_z1"]].median(); f, ax = plt.subplots(figsize=(W, 2.7)); n = ["One voxel too big", "One voxel too small", "Shifted 3.75 mm\nsideways", "Shifted one slice\n(3 mm)"]
    for i, (s, col) in enumerate(zip(g.index, (B, OR, AQ))):
        r = ax.bar(np.arange(4) + (i - 1) * .27, g.loc[s], .25, color=col, label=s); ax.bar_label(r, fmt="%.2f", fontsize=7.5, padding=1)
    ax.set_xticks(range(4), n); ax.set(ylim=(0, 1.02), ylabel="median Dice with the true mask"); ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.16)); save(f, "sensitivity")
if __name__ == "__main__":
    ps = [Process(target=x) for x in (slices, planes, extremes, coverage, intensity, shortcut, tumour, visibility, location, sensitivity)]
    [p.start() for p in ps]; [p.join() for p in ps]; assert not any(p.exitcode for p in ps)
