"""Detailed per-exam measurements -> out/deep.csv, out/arrays.npz"""
import json
from multiprocessing import Pool
from pathlib import Path
import nibabel as nib, numpy as np, pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist
R = Path(__file__).resolve().parents[1] / "dataset/training_ds"; O = Path(__file__).resolve().parent / "out"
SP = np.array([1.25, 1.25, 3.0]); Q = (1, 5, 10, 25, 50, 75, 90, 95, 99)
S = json.load(open(R / "dataset.json"))["samples"]
arr = lambda p: np.asanyarray(nib.load(R / p).dataobj)
def bbox(s):
    c = np.argwhere(arr(s["label"]["path"]) > 0); return *c.min(0), *c.max(0)
def dice(a, b): return 2 * (a & b).sum() / (a.sum() + b.sum())
def scan(t):
    s, B = t; im = nib.load(R / s["image"]["path"]); h = im.header; a = np.asanyarray(im.dataobj); f = a.astype(np.float32); fg = a > 0
    r = dict(case=Path(s["image"]["path"]).name.removesuffix(".nii.gz"), cls=s["class"], sform=int(h["sform_code"]), qform=int(h["qform_code"]), units="/".join(h.get_xyzt_units()),
             slope=float(h["scl_slope"]), neg_pct=100 * float((a < 0).mean()), zero_pct=100 * float((a == 0).mean()))
    e = fg.any((0, 1)); w = np.flatnonzero(e); r["pad_bottom"], r["pad_top"] = int(w[0]), int(71 - w[-1])
    r["edge_lr"] = bool(fg[0].mean() > .05 or fg[-1].mean() > .05); r["edge_ap"] = bool(fg[:, 0].mean() > .05 or fg[:, -1].mean() > .05)
    body = ndi.binary_opening(f[:, :, 36] > 250, iterations=2); lab, n = ndi.label(body)
    if n:
        c = np.argwhere(lab == np.bincount(lab.ravel())[1:].argmax() + 1); lo, hi = c.min(0), c.max(0)
        r["body_w_mm"], r["body_ap_mm"] = (hi - lo + 1) * 1.25
    out = fg.copy(); out[B] = False; med = np.median(f[out])
    for q, v in zip(Q, np.percentile(f[out], Q)): r[f"o{q}"] = float(v / med)
    # rank-normalised image: the global histogram is identical for every exam, only texture/anatomy remain
    ref = np.sort(f[fg][::50]); u = np.where(fg, np.searchsorted(ref, f) / len(ref), 0).astype(np.float32)
    core = ndi.binary_erosion(out[::2, ::2], iterations=2)
    g = lambda x, ax: float(np.abs(np.diff(x, axis=ax, append=0))[::2, ::2][core].mean())
    r["t_x"], r["t_y"], r["t_z"] = (g(u, k) for k in range(3)); r["t_hp"] = float(np.abs(u - ndi.uniform_filter(u, (3, 3, 1)))[::2, ::2][core].mean())
    r["noise"] = float(np.median(np.abs(f - ndi.uniform_filter(f, (3, 3, 1)))[::2, ::2][core]) / med)
    th = lambda x: ndi.uniform_filter(x, (8, 8, 4))[4::8, 4::8, 2::4].astype(np.float32)
    small = th(u); o2 = u.copy(); o2[B] = 0; smallo = th(o2); m = None
    if s["class"]:
        m = arr(s["label"]["path"]) > 0; c = np.argwhere(m); mm = c * SP
        r["ml"] = m.sum() * SP.prod() / 1000; r["eq_diam"] = 2 * (3 * r["ml"] * 1000 / 4 / np.pi) ** (1 / 3)
        def diam(p):
            try: p = p[ConvexHull(p).vertices]
            except QhullError: pass
            return float(pdist(p).max())
        per = m.sum((0, 1)); z = per.argmax(); r["max_area_cm2"] = per[z] * 1.5625 / 100
        r["axial_diam"] = max(diam(np.argwhere(m[:, :, k]) * 1.25) for k in np.flatnonzero(per > 3))
        ev = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(mm.T)), 1e-6)); r["elong"] = ev[-1] / ev[0]
        r["gap_slices"] = int(np.ptp(np.flatnonzero(per)) + 1 - (per > 0).sum())
        b = tuple(slice(max(l - 8, 0), k + 9) for l, k in zip(c.min(0), c.max(0))); x = np.pad(m[b], 3)
        st = ndi.generate_binary_structure(2, 1)[:, :, None]
        r["d_dil"] = dice(x, ndi.binary_dilation(x, st)); r["d_ero"] = dice(x, ndi.binary_erosion(x, st)); r["d_z1"] = dice(x, np.roll(x, 1, 2)); r["d_xy5"] = dice(x, np.roll(x, 3, 0))
        t_ = f[m]; ring = ndi.binary_dilation(x, iterations=4) & ~ndi.binary_dilation(x, iterations=1); ring = ring[3:-3, 3:-3, 3:-3] & fg[b]
        r["tum_med"] = float(np.median(t_) / np.median(f[fg])); r["tum_cv"] = float(t_.std() / t_.mean()); r["contrast"] = float(t_.mean() / f[b][ring].mean() - 1)
        ov = t_; rg = f[b][ring]; k = np.random.default_rng(0); p1, p2 = k.choice(ov, 4000), k.choice(rg, 4000); r["sep_auc"] = float(max((p1 > p2).mean() + .5 * (p1 == p2).mean(), 1 - (p1 > p2).mean() - .5 * (p1 == p2).mean()))
        r["edge_mm_z"] = float(min(c[:, 2].min(), 71 - c[:, 2].max()) * 3)
        m = m[B]
    H = np.histogram(f[fg] / np.median(f[fg]), np.linspace(0, 6, 121), density=True)[0]
    return r, small, smallo, H, m
if __name__ == "__main__":
    with Pool(8) as p:
        bb = np.array(p.map(bbox, [s for s in S if s["class"]], chunksize=8)); lo, hi = bb[:, :3].min(0), bb[:, 3:].max(0)
        B = tuple(slice(int(a), int(b) + 1) for a, b in zip(lo, hi)); res = p.map(scan, [(s, B) for s in S], chunksize=4)
    pd.DataFrame([r[0] for r in res]).to_csv(O / "deep.csv", index=False)
    np.savez_compressed(O / "arrays.npz", small=np.stack([r[1] for r in res]), smallo=np.stack([r[2] for r in res]), hist=np.stack([r[3] for r in res]), masks=np.stack([r[4] for r in res if r[4] is not None]), bbox=bb, union=np.r_[lo, hi])
    print("union tumour box", lo, hi)
