"""Scan every exam: integrity, geometry, intensity, tumour statistics -> eda/out/cases.csv"""
import json, hashlib
from multiprocessing import Pool
from pathlib import Path
import nibabel as nib, numpy as np, pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1] / "dataset/training_ds"
OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)

def scan(s):
    p = ROOT / s["image"]["path"]
    im = nib.load(p); a = np.asanyarray(im.dataobj); h = im.header
    fg = a > 0
    body = a[fg]
    r = dict(case=p.name.removesuffix(".nii.gz"), cls=s["class"], shape=str(a.shape), dtype=str(a.dtype),
             spacing=str(tuple(round(float(z), 4) for z in h.get_zooms()[:3])), orient="".join(nib.aff2axcodes(im.affine)),
             affine=hashlib.md5(np.round(im.affine, 3).tobytes()).hexdigest()[:6], descrip=str(h["descrip"].tobytes().rstrip(b"\0")),
             voxhash=hashlib.md5(a.tobytes()).hexdigest(), size_mb=p.stat().st_size / 1e6,
             imin=int(a.min()), imax=int(a.max()), fg_frac=float(fg.mean()),
             has_label=int("label" in s))
    for q in (1, 5, 25, 50, 75, 95, 99, 99.9): r[f"p{q}"] = float(np.percentile(body, q))
    zz = np.flatnonzero(fg.mean(axis=(0, 1)) > .02); r["z_filled"] = len(zz)
    xx = np.flatnonzero(fg.mean(axis=(1, 2)) > .02); r["x_extent"] = len(xx)
    yy = np.flatnonzero(fg.mean(axis=(0, 2)) > .02); r["y_extent"] = len(yy)
    # sharpness proxies inside the body: in-plane vs through-plane gradient, normalised by median
    core = ndi.binary_erosion(fg[::2, ::2, ::2], iterations=3)
    f = a.astype(np.float32); med = np.median(body)
    gx = np.abs(np.gradient(f, axis=0))[::2, ::2, ::2][core]; gz = np.abs(np.gradient(f, axis=2))[::2, ::2, ::2][core]
    r["grad_xy"] = float(gx.mean() / med); r["grad_z"] = float(gz.mean() / med)
    if "label" in s:
        li = nib.load(ROOT / s["label"]["path"]); m = np.asanyarray(li.dataobj)
        r["lab_values"] = str(np.unique(m).tolist()); r["lab_geom_ok"] = bool(m.shape == a.shape and np.allclose(li.affine, im.affine, atol=1e-3))
        m = m > 0; sp = np.array(h.get_zooms()[:3], float)
        r["vox"] = int(m.sum()); r["ml"] = r["vox"] * sp.prod() / 1000
        if r["vox"]:
            lab, n = ndi.label(m, np.ones((3, 3, 3))); sz = np.bincount(lab.ravel())[1:]
            r["ncomp"] = n; r["largest_frac"] = sz.max() / sz.sum()
            c = np.argwhere(m); ext = (c.max(0) - c.min(0) + 1)
            r.update(dx=ext[0]*sp[0], dy=ext[1]*sp[1], dz=ext[2]*sp[2], nslices=int(ext[2]))
            ctr = c.mean(0); r.update(cx=ctr[0], cy=ctr[1], cz=ctr[2])
            r["touch_border"] = bool((c.min(0) == 0).any() or (c.max(0) == np.array(a.shape) - 1).any())
            r["outside_body"] = float((~fg[m]).mean())
            b = tuple(slice(max(l-8, 0), u+9) for l, u in zip(c.min(0), c.max(0)))
            mb = m[b]; ring = ndi.binary_dilation(mb, iterations=4) & ~ndi.binary_dilation(mb, iterations=1) & fg[b]
            t, g = f[b][mb], f[b][ring]
            r["tum_mean"] = t.mean(); r["ring_mean"] = g.mean(); r["contrast"] = t.mean() / g.mean() - 1
            r["cnr"] = (t.mean() - g.mean()) / (g.std() + 1e-6)
    return r

if __name__ == "__main__":
    S = json.load(open(ROOT / "dataset.json"))["samples"]
    with Pool(6) as p: d = pd.DataFrame(p.map(scan, S, chunksize=4))
    d.to_csv(OUT / "cases.csv", index=False)
    imgs = {p.name for p in (ROOT/"imagesTr").glob("*")}; labs = {p.name for p in (ROOT/"labelsTr").glob("*")}
    print(len(d), "json; img match", imgs == {c+".nii.gz" for c in d.case}, "lab match", labs == {c+".nii.gz" for c in d.case[d.has_label == 1]})
    print(d.groupby(["cls", "has_label"]).size())
    for c in ["shape","dtype","spacing","orient","affine","descrip","lab_values","lab_geom_ok","ncomp","touch_border"]: print(c, d[c].value_counts(dropna=False).head(8).to_dict())
    print("dup images", int(d.voxhash.duplicated(keep=False).sum()))
    print(d.select_dtypes("number").describe(percentiles=[.05,.25,.5,.75,.95]).T.round(3).to_string())
    print(d.groupby("cls")[["size_mb","p1","p5","p95","p99","p99.9","fg_frac","z_filled","x_extent","y_extent","grad_xy","grad_z"]].median().T.round(3).to_string())
