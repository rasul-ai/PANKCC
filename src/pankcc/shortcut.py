"""E1: does the model look at the tumour, or at something else that differs between the hospitals?

Main check, no image is changed: take the original prediction, remove every region that touches the tumour, and score what
is left. In negative exams the same is done at the place of a tumour from another exam. A model that scores all exams of
one hospital higher would still rank the positive exams higher.

Second check: hide the tumour behind tissue copied from the same exam and predict again. Negative exams get such a hole
too, and positive exams a control hole beside the tumour. This only counts if the model does not take the filling itself
for a tumour, so the share of holes that light up is reported and decides whether the check is used.

Both are repeated among exams with a similar share of below-zero voxels (neg_pct), which almost identifies the hospital.
Neither check can exclude that the hospital changes how strongly the model marks the pancreas."""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from . import config as c
from .probmaps import PostProcessing, load_probability, postprocess, save_probability

SPACING = (1.25, 1.25, 3.0)
GROUPS = (3, 4, 5, 6, 8, 10, 20)
BOOTSTRAPS = 2000
MAX_FALSE_HOLES = 0.1  # filling may add at most this share of lit holes in negative exams


# ------------------------------------------------------------------ hiding a region; arrays are (x, y, z)
def grow(mask: np.ndarray, margin_mm: float) -> np.ndarray:
    """The mask and everything within margin_mm of it."""
    return ndi.distance_transform_edt(~mask, sampling=SPACING) <= margin_mm if mask.any() else mask


def tissue_mask(volume: np.ndarray) -> np.ndarray:
    """Body without air, lung and gas-filled bowel."""
    smooth = ndi.uniform_filter(volume.astype(np.float32), (5, 5, 1))
    return smooth > 0.25 * np.percentile(smooth, 75)


def shift(mask: np.ndarray, offset) -> np.ndarray | None:
    """Move a mask by whole voxels; None if it would leave the image."""
    voxels = np.argwhere(mask) + np.asarray(offset)
    if (voxels < 0).any() or (voxels >= mask.shape).any():
        return None
    out = np.zeros_like(mask)
    out[tuple(voxels.T)] = True
    return out


def neighbours(hole: np.ndarray, tissue: np.ndarray, rng: np.random.Generator, avoid: np.ndarray | None = None):
    """The same shape at free places in the tissue around it, nearest first."""
    avoid = hole if avoid is None else avoid
    size = np.ptp(np.argwhere(hole), axis=0) + 1
    angles = rng.permutation(np.linspace(0, 2 * np.pi, 16, endpoint=False))
    for share in (0.95, 0.8):
        for distance in (1.0, 1.25, 1.5, 2.0):
            for dz in (0, size[2] // 2, -(size[2] // 2)):
                for a in angles:
                    moved = shift(hole, np.round([distance * size[0] * np.cos(a), distance * size[1] * np.sin(a), dz]).astype(int))
                    if moved is not None and not (moved & avoid).any() and tissue[moved].mean() >= share:
                        yield moved


def hide(volume: np.ndarray, hole: np.ndarray, donors: list[np.ndarray]) -> np.ndarray:
    """
    Fill the hole: brightness interpolated from the tissue around it, fine texture copied from the calmest of `donors`
    (the same shape elsewhere). Voxels outside the hole are not touched.
    """
    volume = volume.astype(np.float32)
    outside = (~hole).astype(np.float32)
    box = tuple(slice(max(0, i.min() - 40), i.max() + 41) for i in np.nonzero(hole))
    v, o, h = volume[box], outside[box], hole[box]
    fill, open_ = np.zeros_like(v), h.copy()
    for sigma in (3.0, 6.0, 12.0, 24.0):  # the smallest neighbourhood that reaches the voxel
        s = [sigma * SPACING[0] / x for x in SPACING]
        weight = ndi.gaussian_filter(o, s, truncate=3)
        ready = open_ & (weight > 0.05)
        fill[ready] = (ndi.gaussian_filter(v * o, s, truncate=3) / np.maximum(weight, 1e-6))[ready]
        open_ &= ~ready
    fill[open_] = v[~h].mean()
    out = volume.copy()
    out[box][h] = fill[h]
    if donors:  # all masks hold the same shape, so their voxels correspond one to one
        texture = volume - ndi.gaussian_filter(volume, [3.0 * SPACING[0] / x for x in SPACING])
        values = min((texture[d] for d in donors), key=np.std)
        values = values - np.median(values)
        limit = 3 * 1.4826 * np.median(np.abs(values))  # a vessel in the donor must not become a bright spot here
        out[hole] += np.clip(values, -limit, limit)
    return np.maximum(out, 0)


# ------------------------------------------------------------------ the holes of every exam
def negative_hole(case: str, tissue: np.ndarray, holes: list, rng: np.random.Generator) -> np.ndarray:
    """A tumour-shaped hole from another exam, at its original position, inside the tissue."""
    best, inside = None, -1.0
    for i in rng.permutation(len(holes))[:30]:
        hole = holes[i]()
        share = tissue[hole].mean()
        if share > inside:
            best, inside = hole, share
        if inside >= 0.95:
            break
    if inside < 0.5:
        raise ValueError(f"{case}: no tumour position lies in tissue")
    return best


def exam_variants(case: str, volume: np.ndarray, tumour: np.ndarray, holes: list, margin_mm: float):
    """Yield (kind, image, hole). Reproducible: the random choices depend on the exam only."""
    rng = np.random.default_rng(int(case.split("_")[0]))
    tissue = tissue_mask(volume)
    donors = lambda hole, avoid=None: list(islice(neighbours(hole, tissue, rng, avoid), 12))
    if tumour.any():
        hole = grow(tumour, margin_mm)
        beside = donors(hole)
        yield "hidden", hide(volume, hole, beside), hole
        if beside:
            yield "control", hide(volume, beside[0], donors(beside[0], hole | beside[0])), beside[0]
    else:
        hole = negative_hole(case, tissue, holes, rng)
        yield "hidden", hide(volume, hole, donors(hole)), hole


def predict(model: Path, splits: list[dict], folds: list[int], images: Path, labels: Path, margin_mm: float) -> None:
    """Predict every exam with the fold that did not train on it. Finished exams are skipped."""
    import nibabel as nib
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    tumour_of = lambda case: np.asanyarray(nib.load(labels / f"{case}.nii.gz").dataobj) > 0
    for fold in folds:
        target = model / f"fold_{fold}" / folder_name(margin_mm)
        cases = splits[fold]["val"]
        tumours = {case: tumour_of(case) for case in cases}
        positive = [case for case in cases if tumours[case].any()]
        holes = [lambda case=case: grow(tumours[case], margin_mm) for case in positive]
        predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True,
                                    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"), allow_tqdm=False)
        predictor.initialize_from_trained_model_folder(str(model), use_folds=[fold], checkpoint_name="checkpoint_final.safetensors")
        reader, channel = predictor.plans_manager.image_reader_writer_class(), predictor.dataset_json["labels"][c.TUMOUR_LABEL]
        for i, case in enumerate(cases, 1):
            done = target / "done" / case
            if done.exists():
                continue
            volume, properties = reader.read_images([str(images / f"{case}_0000.nii.gz")])  # (1, z, y, x)
            for kind, changed, _ in exam_variants(case, volume[0].transpose(2, 1, 0), tumours[case], holes, margin_mm):
                _, probs = predictor.predict_single_npy_array(changed.transpose(2, 1, 0)[None], properties, None, None, True)
                save_probability(target / kind / f"{case}.npz", probs[channel].transpose(2, 1, 0))
            done.parent.mkdir(parents=True, exist_ok=True)
            done.touch()
            if i % 10 == 0 or i == len(cases):
                print(f"fold {fold}: {i}/{len(cases)}", flush=True)


def folder_name(margin_mm: float) -> str:
    return f"shortcut_{margin_mm:g}mm"


# ------------------------------------------------------------------ scores
def outside(prob: np.ndarray, hole: np.ndarray, params: PostProcessing) -> float:
    """Exam probability after removing the hole and every region that touches it."""
    regions, _ = ndi.label(prob >= params.min_peak, np.ones((3, 3, 3)))
    touching = np.setdiff1d(np.unique(regions[hole]), [0])
    return postprocess(np.where(hole | np.isin(regions, touching), 0, prob), params)[1]


def _collect_exam(case: str, base: Path, images: Path, labels: Path, positive: list[str], margin_mm: float, params: PostProcessing) -> dict:
    import nibabel as nib
    metrics = c.starter_kit("metrics")
    tumour_of = lambda name: np.asanyarray(nib.load(labels / f"{name}.nii.gz").dataobj) > 0
    volume, tumour = np.asanyarray(nib.load(images / f"{case}_0000.nii.gz").dataobj), tumour_of(case)
    original = load_probability(base / "oof_final" / f"{case}.npz")
    mask, score = postprocess(original, params)
    row = {"case": case, "label": int(tumour.any()), "original": score}
    if tumour.any():
        row["located"] = metrics.dice(mask, tumour) >= metrics.LOCALIZATION_DICE
    holes = [lambda name=name: grow(tumour_of(name), margin_mm) for name in positive]
    for kind, _, hole in exam_variants(case, volume, tumour, holes, margin_mm):  # the same holes as in predict()
        prob = load_probability(base / folder_name(margin_mm) / kind / f"{case}.npz")
        row[kind] = postprocess(prob, params)[1]
        row[f"{kind}_hole_before"], row[f"{kind}_hole_after"] = float(original[hole].max()), float(prob[hole].max())
        if kind == "hidden":
            row["outside"] = outside(original, hole, params)
    return row


def collect(model: Path, splits: list[dict], folds: list[int], images: Path, labels: Path, margin_mm: float, params: PostProcessing) -> pd.DataFrame:
    """One row per exam: its probability before, after and without the tumour area, and the highest probability in the holes."""
    import nibabel as nib
    rows = []
    with ProcessPoolExecutor(min(10, os.cpu_count() or 1)) as pool:
        for fold in folds:
            base, cases = model / f"fold_{fold}", splits[fold]["val"]
            missing = [x for x in cases for f in (base / "oof_final", base / folder_name(margin_mm) / "hidden") if not (f / f"{x}.npz").is_file()]
            if missing:
                raise SystemExit(f"fold {fold}: predictions are missing for {missing[:5]}")
            positive = [x for x in cases if np.any(nib.load(labels / f"{x}.nii.gz").dataobj)]
            job = partial(_collect_exam, base=base, images=images, labels=labels, positive=positive, margin_mm=margin_mm, params=params)
            rows += [{"fold": fold} | row for row in pool.map(job, cases, chunksize=4)]
    columns = ["case", "fold", "label", "located", "original", "outside", "hidden", "control",
               "hidden_hole_before", "hidden_hole_after", "control_hole_before", "control_hole_after"]
    return pd.DataFrame(rows).reindex(columns=columns)


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    return float(((positive[:, None] > negative).mean() + (positive[:, None] >= negative).mean()) / 2)


def grouped_auroc(sp: np.ndarray, sn: np.ndarray, gp: np.ndarray, gn: np.ndarray) -> float:
    """AUROC over pairs of exams from the same group."""
    total = weight = 0.0
    for g in np.intersect1d(gp, gn):
        a, b = sp[gp == g], sn[gn == g]
        total, weight = total + auroc(a, b) * len(a) * len(b), weight + len(a) * len(b)
    return total / weight if weight else float("nan")


def analyse(d: pd.DataFrame, neg_pct: pd.Series, seed: int = 0) -> dict:
    """All numbers of the test, with 95% bootstrap intervals over exams."""
    rng = np.random.default_rng(seed)
    pos, neg = d[d.label == 1], d[d.label == 0]
    if pos.empty or neg.empty:
        raise SystemExit("the test needs positive and negative exams")
    share = neg_pct.reindex(d.case)
    if share.isna().any():
        raise SystemExit(f"neg_pct is missing for {int(share.isna().sum())} exams")
    group = {k: np.digitize(share, np.quantile(share, np.arange(1, k) / k)) for k in GROUPS}
    is_pos = d.label.to_numpy() == 1
    draws = [(rng.integers(len(pos), size=len(pos)), rng.integers(len(neg), size=len(neg))) for _ in range(BOOTSTRAPS)]

    def with_interval(statistic) -> dict:
        everyone = statistic(np.arange(len(pos)), np.arange(len(neg)))
        low, high = np.nanpercentile([statistic(a, b) for a, b in draws], [2.5, 97.5])
        return {"value": round(float(everyone), 4), "low": round(float(low), 4), "high": round(float(high), 4)}

    def lit(g: pd.DataFrame, kind: str) -> dict:
        g = g[g[f"{kind}_hole_after"].notna()]
        share = lambda column: round(float((g[column] >= 0.5).mean()), 3) if len(g) else None
        return {"exams": len(g), "before": share(f"{kind}_hole_before"), "after": share(f"{kind}_hole_after")}

    rest_p, rest_n = pos.outside.to_numpy(), neg.outside.to_numpy()
    before_p, before_n = pos.original.to_numpy(), neg.original.to_numpy()
    after_p, after_n = pos.hidden.to_numpy(), neg.hidden.to_numpy()
    out = {
        "exams": len(d), "positive": len(pos),
        "auroc_original": with_interval(lambda a, b: auroc(before_p[a], before_n[b])),
        "auroc_outside_tumour": with_interval(lambda a, b: auroc(rest_p[a], rest_n[b])),
        "auroc_tumour_hidden": with_interval(lambda a, b: auroc(after_p[a], after_n[b])),
        "auroc_change": with_interval(lambda a, b: auroc(after_p[a], after_n[b]) - auroc(before_p[a], before_n[b])),
        "within_similar_neg_pct": {
            str(k): {"original": with_interval(lambda a, b: grouped_auroc(before_p[a], before_n[b], g[is_pos][a], g[~is_pos][b])),
                     "outside_tumour": with_interval(lambda a, b: grouped_auroc(rest_p[a], rest_n[b], g[is_pos][a], g[~is_pos][b])),
                     "tumour_hidden": with_interval(lambda a, b: grouped_auroc(after_p[a], after_n[b], g[is_pos][a], g[~is_pos][b]))}
            for k, g in group.items()},
    }
    located = pos[pos.located.astype(bool)]
    missed = pos.drop(located.index)
    medians = lambda g: {"exams": len(g)} | {k: round(float(g[k].median()), 4) for k in ("original", "outside", "control", "hidden") if g[k].notna().any()}
    out["median_probability"] = {"located": medians(located), "missed": medians(missed), "negative": medians(neg)}
    out["share_of_holes_at_0.5_or_more"] = {"negative": lit(neg, "hidden"), "located_tumour": lit(located, "hidden"),
                                            "missed_tumour": lit(missed, "hidden"), "beside_tumour": lit(pos, "control")}
    healthy = out["share_of_holes_at_0.5_or_more"]["negative"]
    if len(missed):  # a model that found the tumour marks little elsewhere, so these exams are the more sensitive group
        m = missed.outside.to_numpy()
        low, high = np.percentile([auroc(rng.choice(m, len(m)), rng.choice(rest_n, len(rest_n))) for _ in range(BOOTSTRAPS)], [2.5, 97.5])
        out["auroc_outside_tumour_missed_only"] = {"value": round(auroc(m, rest_n), 4), "low": round(float(low), 4), "high": round(float(high), 4)}
    out["filling_usable"] = healthy["after"] - healthy["before"] <= MAX_FALSE_HOLES
    out["conclusion"] = conclude(out)
    return out


def conclude(out: dict) -> str:
    show = lambda x: f"{x['value']:.3f} [{x['low']:.3f}, {x['high']:.3f}]"
    rest, hidden, holes = out["auroc_outside_tumour"], out["auroc_tumour_hidden"], out["share_of_holes_at_0.5_or_more"]
    text = f"Without the tumour area, AUROC is {show(rest)}. "
    if rest["low"] > 0.5:
        text += "Positive exams score higher even away from the tumour: a warning sign for a shortcut, or real signs elsewhere. "
    else:
        text += "No sign that the model scores all exams of one hospital higher. It could still use the hospital to decide how strongly it marks the pancreas. "
    if missed := out.get("auroc_outside_tumour_missed_only"):
        text += f"Exams with a missed tumour only: {show(missed)}{', a warning sign' if missed['low'] > 0.5 else ''}. "
    if not out["filling_usable"]:
        return text + (f"Do not use auroc_tumour_hidden: the model takes the filling for a tumour. In negative exams {holes['negative']['after']:.0%} of the "
                       f"holes reach 0.5, against {holes['negative']['before']:.0%} before filling.")
    text += f"With the tumours hidden, AUROC is {show(hidden)}. "
    return text + ("The classes can still be told apart: the hospital, real signs around the tumour, or tumour left at the edges."
                   if hidden["low"] > 0.5 else "The classes can no longer be clearly told apart.")


def report(name: str, d: pd.DataFrame, output: Path, margin_mm: float, params: PostProcessing) -> dict:
    neg_pct = pd.read_csv(c.REPO / "eda" / "out" / "deep.csv").set_index("case").neg_pct
    result = {"name": name, "folds": sorted(int(f) for f in d.fold.unique()), "margin_mm": margin_mm, "postprocessing": asdict(params)} | analyse(d, neg_pct)
    output.mkdir(parents=True, exist_ok=True)
    d.to_csv(output / "shortcut_cases.csv", index=False, float_format="%.6f")
    (output / "shortcut.json").write_text(json.dumps(result, indent=2))
    return result
