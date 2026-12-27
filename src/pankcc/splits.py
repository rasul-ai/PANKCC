"""One fixed, stratified 3-fold split, shared by every model so that comparisons are paired."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import REPO

N_FOLDS = 3
SEED = 20261227
SIZE_BINS_ML = (4.2, 33.5)  # size groups of the official metric
NEGATIVE_VOXELS_PCT = 0.02  # share of below-zero voxels that separates the classes in the EDA report


def make_splits(cases_csv: Path, deep_csv: Path, n_folds: int = N_FOLDS, seed: int = SEED) -> list[dict]:
    """
    Stratify by class, tumour size group and a source proxy.

    The hospital of each exam is unknown. The share of below-zero voxels probably reflects how each source was
    processed, so balancing it keeps any source mix similar across folds. It is used here only, never as a feature.
    Within a stratum the exams are sorted by tumour volume and dealt in groups of `n_folds`.
    """
    d = pd.read_csv(cases_csv, usecols=["case", "cls", "ml"]).merge(pd.read_csv(deep_csv, usecols=["case", "neg_pct"]))
    d["size"] = np.where(d.cls == 1, np.digitize(d.ml.fillna(0), SIZE_BINS_ML), -1)
    d["proxy"] = d.neg_pct >= NEGATIVE_VOXELS_PCT
    rng = np.random.default_rng(seed)
    order = d.sample(frac=1, random_state=seed).sort_values(["cls", "proxy", "size", "ml"], kind="stable")
    folds = np.concatenate([rng.permutation(n_folds) for _ in range(len(d) // n_folds + 1)])[: len(d)]
    fold_of = dict(zip(order.case, folds.tolist(), strict=True))
    cases = sorted(fold_of)
    return [{"train": [c for c in cases if fold_of[c] != k], "val": [c for c in cases if fold_of[c] == k]}
            for k in range(n_folds)]


def fold_lookup(splits: list[dict]) -> dict[str, int]:
    return {case: k for k, split in enumerate(splits) for case in split["val"]}


def write_splits(output: Path) -> None:
    out = REPO / "eda" / "out"
    splits = make_splits(out / "cases.csv", out / "deep.csv")
    if output.exists() and json.loads(output.read_text()) != splits:
        raise SystemExit(f"{output} exists and differs. Changing folds breaks every comparison; delete it by hand if you mean it.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(splits, indent=1))
    d = pd.read_csv(out / "cases.csv")
    d["fold"] = d.case.map(fold_lookup(splits))
    d["size"] = pd.cut(d.ml, [0, *SIZE_BINS_ML, np.inf], labels=["<4.2 mL", "4.2-33.5 mL", ">33.5 mL"])
    print(f"{output}\n{pd.crosstab(d.fold, d.cls.map({0: 'negative', 1: 'positive'}))}\n{pd.crosstab(d.fold, d['size'])}")
