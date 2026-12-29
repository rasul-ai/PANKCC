"""Score probability maps with the official metrics, and compare models on the same exams."""
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .config import starter_kit
from .probmaps import PostProcessing, load_probability, postprocess

BOOTSTRAPS = 5000


def localized_scores(label, probability, dice) -> np.ndarray:
    """
    Exam scores for the localization-aware AUROC. A positive exam with a Dice below 0.10 ranks below every negative
    exam, also those submitted as exactly 0 (rule announced by the organizers on 28 December 2026). The starter kit of
    18 December still gives half credit for such ties. The two only differ when a negative exam scores exactly 0.
    """
    label, probability, dice = (np.asarray(x, float) for x in (label, probability, dice))
    return np.where((label == 1) & ~(dice >= starter_kit("metrics").LOCALIZATION_DICE), -1.0, probability)


def _score_case(item: tuple[str, Path], labels: Path, params: PostProcessing) -> dict:
    metrics = starter_kit("metrics")
    case, file = item
    reference = nib.load(labels / f"{case}.nii.gz")
    truth, spacing = np.asanyarray(reference.dataobj) > 0, reference.header.get_zooms()[:3]
    prob = load_probability(file)
    if prob.shape != truth.shape:
        raise ValueError(f"{case}: prediction {prob.shape}, reference {truth.shape}")
    mask, score = postprocess(prob, params)
    row = dict(case=case, label=int(truth.any()), probability=score, predicted_ml=mask.sum() * np.prod(spacing) / 1000)
    if truth.any():
        row |= dict(reference_ml=truth.sum() * np.prod(spacing) / 1000, dice=metrics.dice(mask, truth),
                    nsd=metrics.nsd(mask, truth, spacing), hd95_mm=metrics.hd95(mask, truth, spacing))
    return row


def summarize(d: pd.DataFrame) -> dict:
    """Same numbers as `evaluate` of the starter kit (checked in tests), with the new rule for missed tumours."""
    metrics = starter_kit("metrics")
    pos = d[d.label == 1]
    localized = localized_scores(d.label, d.probability, d.dice)
    loc_auroc = metrics.auroc(d.label, localized)
    out = {"exams": len(d), "positive": len(pos), "localized_auroc": loc_auroc, "dice": pos.dice.mean(),
           "aggregated": metrics.aggregated_score(loc_auroc, pos.dice.mean()),
           "auroc_standard": metrics.auroc(d.label, d.probability),
           "sensitivity_at_90_specificity": metrics.sensitivity_at_specificity(d.label, localized),
           "localization_rate": (pos.dice >= metrics.LOCALIZATION_DICE).mean(), "nsd": pos.nsd.mean(), "hd95_mm": pos.hd95_mm.mean(),
           "false_positive_masks": int((d[d.label == 0].predicted_ml > 0).sum())}
    bins = metrics.TUMOUR_SIZE_BINS_ML
    for low, high in zip(bins[:-1], bins[1:], strict=True):
        group = pos[(pos.reference_ml >= low) & (pos.reference_ml < high)]
        out[f"dice_{low:g}-{high:g}_ml"] = group.dice.mean() if len(group) else None
    return {k: v if v is None or isinstance(v, int) else round(float(v), 4) for k, v in out.items()}


def evaluate(name: str, folders: list[Path], labels: Path, splits: list[dict], output: Path, params: PostProcessing) -> dict:
    """`folders` hold <case>.npz maps. Whole folds must be present; each exam is scored once."""
    files: dict[str, Path] = {}
    for folder in folders:
        for f in sorted(folder.glob("*_MRI.npz")):
            if f.stem in files:
                raise SystemExit(f"{f.stem} is in {files[f.stem].parent} and in {folder}")
            files[f.stem] = f
    fold_of = {c: k for k, s in enumerate(splits) for c in s["val"]}
    folds = sorted({fold_of[c] for c in files if c in fold_of})
    expected = {c for c, k in fold_of.items() if k in folds}
    if not files or set(files) != expected:
        raise SystemExit(f"{len(files)} predictions, expected {len(expected)} for folds {folds}: "
                         f"missing {sorted(expected - set(files))[:5]}, unknown {sorted(set(files) - expected)[:5]}")
    with ProcessPoolExecutor(min(10, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(partial(_score_case, labels=labels, params=params), sorted(files.items()), chunksize=4))
    d = pd.DataFrame(rows).reindex(columns=["case", "label", "probability", "dice", "nsd", "hd95_mm", "reference_ml", "predicted_ml"])
    d.insert(1, "fold", d.case.map(fold_of))
    summary = {"name": name, "folds": folds, "postprocessing": asdict(params), "all": summarize(d),
               "per_fold": {str(k): summarize(g) for k, g in d.groupby("fold")}}
    output.mkdir(parents=True, exist_ok=True)
    d.to_csv(output / "cases.csv", index=False, float_format="%.6f")
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    for folder in folders:
        if (log := folder.parent / "training_log.csv").is_file():
            shutil.copyfile(log, output / f"training_log_{folder.parent.name}.csv")
    return summary


# ------------------------------------------------------------------------------------------------------- comparison
def _bootstrap(tables: dict[str, pd.DataFrame], n: int, seed: int = 0) -> dict[str, np.ndarray]:
    """(n, 2) array of localized AUROC and Dice per model. All models see the same resampled exams."""
    rng = np.random.default_rng(seed)
    first = next(iter(tables.values()))
    pos, neg = np.flatnonzero(first.label == 1), np.flatnonzero(first.label == 0)
    p_idx, n_idx = rng.choice(pos, (n, len(pos))), rng.choice(neg, (n, len(neg)))
    out = {}
    for name, d in tables.items():
        dice = d.dice.to_numpy()
        prob = localized_scores(d.label, d.probability, dice)
        ranks = rankdata(np.concatenate([prob[p_idx], prob[n_idx]], axis=1), axis=1)[:, : len(pos)]
        auroc = (ranks.sum(1) - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
        out[name] = np.stack([auroc, dice[p_idx].mean(1)], axis=1)
    return out


def compare(experiments: list[Path], reference: str | None, n: int = BOOTSTRAPS) -> pd.DataFrame:
    """Paired comparison against a reference model (default: the first one)."""
    tables = {e.name: pd.read_csv(e / "cases.csv").sort_values("case", ignore_index=True) for e in experiments}
    reference = reference or next(iter(tables))
    if reference not in tables:
        raise SystemExit(f"reference {reference!r} is not among {list(tables)}")
    base = tables[reference]
    for name, d in tables.items():
        if not d[["case", "fold", "label"]].equals(base[["case", "fold", "label"]]):
            raise SystemExit(f"{name} and {reference} were not scored on the same exams and folds")
    boot = _bootstrap(tables, n)
    interval = lambda x: f"[{np.percentile(x, 2.5):+.3f}, {np.percentile(x, 97.5):+.3f}]"
    rows = []
    for name, d in tables.items():
        s = summarize(d)
        row = dict(model=name, localized_auroc=s["localized_auroc"], dice=s["dice"], dice_small=s["dice_0-4.2_ml"],
                   localization_rate=s["localization_rate"], auroc_standard=s["auroc_standard"])
        for i, metric in enumerate(("localized_auroc", "dice")):
            delta = boot[name][:, i] - boot[reference][:, i]
            row[f"delta_{metric}"] = round(s[metric] - summarize(base)[metric], 4)
            row[f"delta_{metric}_95ci"] = "reference" if name == reference else interval(delta)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.insert(1, "mean_rank", (table.localized_auroc.rank(ascending=False) + table.dice.rank(ascending=False)) / 2)
    return table.sort_values(["mean_rank", "localized_auroc"], ascending=[True, False], ignore_index=True)
