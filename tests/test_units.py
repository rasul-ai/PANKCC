import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from pankcc.config import REPO, SPLITS_FILE, starter_kit
from pankcc.evaluate import _bootstrap, compare, evaluate, summarize
from pankcc.predict import make_submission
from pankcc.probmaps import PostProcessing, load_probability, postprocess, save_probability
from pankcc.splits import make_splits

SHAPE, AFFINE = (40, 36, 20), np.diag([1.25, 1.25, 3.0, 1.0])


def blob(shape, centre, radius=4.0, value=0.9):
    grid = np.indices(shape)
    d = np.sqrt(sum((g - c) ** 2 for g, c in zip(grid, centre)))
    return np.where(d < radius, value, 0).astype(np.float32)


def test_committed_split():
    splits = json.loads(SPLITS_FILE.read_text())
    out = REPO / "eda" / "out"
    assert splits == make_splits(out / "cases.csv", out / "deep.csv")
    cls = pd.read_csv(out / "cases.csv").set_index("case").cls
    assert sorted(c for s in splits for c in s["val"]) == sorted(cls.index)
    for s in splits:
        assert not set(s["train"]) & set(s["val"]) and len(s["train"]) + len(s["val"]) == 486
        assert len(s["val"]) == 162 and cls[s["val"]].sum() in (70, 71)


def test_probability_roundtrip(tmp_path):
    prob = blob(SHAPE, (10, 20, 8)) + 5e-5
    save_probability(tmp_path / "a.npz", prob)
    back = load_probability(tmp_path / "a.npz")
    assert back.shape == SHAPE and np.array_equal(back, np.where(prob < 1e-4, 0, prob))
    save_probability(tmp_path / "b.npz", np.zeros(SHAPE))
    assert load_probability(tmp_path / "b.npz").shape == SHAPE and not load_probability(tmp_path / "b.npz").any()


def test_postprocess():
    strong, weak = blob(SHAPE, (10, 10, 8), 5, 0.8), blob(SHAPE, (30, 28, 12), 2, 0.95)
    mask, score = postprocess(strong + weak)
    assert mask[10, 10, 8] and not mask[30, 28, 12] and score == pytest.approx(0.8)  # score comes from the kept mask
    mask, score = postprocess(strong + weak, PostProcessing(single=False))
    assert mask[30, 28, 12] and score == pytest.approx(0.95)
    low = strong * 0.25
    assert postprocess(low)[0].any() and not postprocess(low, PostProcessing(min_peak=2))[0].any()
    assert postprocess(np.zeros(SHAPE, np.float32))[1] == 0


@pytest.fixture
def experiment(tmp_path):
    """24 exams in 3 folds with imperfect predictions, scored under two model names."""
    rng, labels = np.random.default_rng(0), tmp_path / "labelsTr"
    labels.mkdir()
    cases = [f"{i}_MRI" for i in range(24)]
    splits = [{"train": [], "val": cases[k::3]} for k in range(3)]
    masks, probs = [], []
    for i, case in enumerate(cases):
        centre = rng.integers((8, 8, 5), (32, 28, 15))
        truth = blob(SHAPE, centre, rng.uniform(3, 7)) > 0 if i % 2 else np.zeros(SHAPE, bool)
        nib.save(nib.Nifti1Image(truth.astype(np.uint8), AFFINE), labels / f"{case}.nii.gz")
        prob = blob(SHAPE, centre + rng.integers(0, 4, 3), 4, rng.uniform(0.02, 0.99))
        masks.append(truth), probs.append(prob)
        save_probability(tmp_path / "good" / f"{case}.npz", prob)
        save_probability(tmp_path / "bad" / f"{case}.npz", np.roll(prob, 6 if i % 3 else 0, 0) * rng.uniform(0.3, 1))
    run = lambda name: evaluate(name, [tmp_path / name], labels, splits, tmp_path / "exp" / name, PostProcessing())
    return tmp_path, masks, probs, run("good"), run("bad")


def test_summary_equals_official_metrics(experiment):
    _, masks, probs, good, _ = experiment
    predictions, scores = zip(*(postprocess(p) for p in probs))
    official = starter_kit("metrics").evaluate([int(m.any()) for m in masks], scores, predictions, masks, [(1.25, 1.25, 3.0)] * len(masks))
    names = {"sensitivity_at_90_specificity": "sensitivity_at_specificity"}
    for key, value in good["all"].items():
        if key not in ("exams", "positive"):
            reference = official[names.get(key, key)]
            assert value == (None if reference is None else pytest.approx(reference, abs=1e-4)), key


def test_compare(experiment):
    root, *_ = experiment
    table = compare([root / "exp" / "good", root / "exp" / "bad"], "good", n=300).set_index("model")
    assert table.index[0] == "good" and table.loc["good", "delta_dice"] == 0 and table.loc["bad", "delta_dice"] < 0
    tables = {n: pd.read_csv(root / "exp" / n / "cases.csv") for n in ("good", "bad")}
    boot = _bootstrap(tables, 2000)
    for name, d in tables.items():  # the vectorised bootstrap is centred on the official value
        s = summarize(d)
        assert boot[name][:, 0].mean() == pytest.approx(s["localized_auroc"], abs=0.02)
        assert boot[name][:, 1].mean() == pytest.approx(s["dice"], abs=0.02)


def test_missing_prediction_is_refused(experiment):
    root, *_ = experiment
    (root / "good" / "3_MRI.npz").unlink()
    splits = [{"train": [], "val": [f"{i}_MRI" for i in range(24)][k::3]} for k in range(3)]
    with pytest.raises(SystemExit, match="missing"):
        evaluate("x", [root / "good"], root / "labelsTr", splits, root / "exp" / "x", PostProcessing())


@pytest.mark.parametrize("n", [50, 160])
def test_submission(tmp_path, n):
    from pankcc.config import IMAGE_SHAPE
    images, maps = tmp_path / "images", tmp_path / "maps"
    images.mkdir()
    for i in range(n):
        (images / f"{i}_MRI.nii.gz").touch()
        save_probability(maps / f"{i}_MRI.npz", blob(IMAGE_SHAPE, (128, 100, 30), 6, 0.9 if i % 2 else 0.01) if i < 6 else np.zeros(IMAGE_SHAPE))
    make_submission(maps, images, tmp_path / "s.zip", PostProcessing())
    assert (tmp_path / "s.zip").is_file()


def test_training_command_limits_threads_but_keeps_user_values(monkeypatch):
    from pankcc import cli
    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda command, **kwargs: calls.append(kwargs["env"]))
    monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    cli.nnunet("nnUNetv2_train")
    assert calls[0]["TORCHINDUCTOR_COMPILE_THREADS"] == "1"
    assert calls[0]["OMP_NUM_THREADS"] == "4"
