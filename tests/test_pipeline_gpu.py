"""Whole pipeline on nine synthetic exams, including a killed and resumed training. Run with: pytest -m gpu"""
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from synthetic import make_dataset

from pankcc.config import DEFAULT_PLANS, DATASET_NAME
from pankcc.probmaps import load_probability

pytestmark = pytest.mark.gpu
TRAINER = "PANKCCTrainerSmoke"


def rows(file: Path) -> list[dict]:
    if not file.exists():
        return []
    with open(file, newline="") as f:
        return list(csv.DictReader(f))


def test_pipeline(tmp_path):
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps(make_dataset(tmp_path / "data")))
    env = {k: v for k, v in os.environ.items() if not k.startswith("nnUNet_")} | {
        "PANKCC_DATA": str(tmp_path / "data"), "PANKCC_WORK": str(tmp_path / "work"),
        "PANKCC_EXPERIMENTS": str(tmp_path / "experiments"), "PANKCC_CASE_EVAL_EVERY": "2", "nnUNet_compile": "false"}
    pankcc = [str(Path(sys.executable).parent / "pankcc")]

    def run(*args):
        r = subprocess.run([*pankcc, *map(str, args)], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(r.stdout[-3000:])
        assert r.returncode == 0, args
        return r.stdout

    run("convert", "--splits", splits)
    run("preprocess", "--splits", splits)
    # a small patch keeps the test short and lets the network learn the (easy) synthetic tumours
    plans = tmp_path / "work" / "nnUNet_preprocessed" / DATASET_NAME / f"{DEFAULT_PLANS}.json"
    content = json.loads(plans.read_text())
    content["configurations"]["3d_fullres"]["patch_size"] = [32, 96, 96]
    plans.write_text(json.dumps(content))
    fold = tmp_path / "work" / "nnUNet_results" / DATASET_NAME / f"{TRAINER}__{DEFAULT_PLANS}__3d_fullres" / "fold_0"
    log = fold / "training_log.csv"

    # kill the training without warning during the third epoch
    killed_output = tmp_path / "killed_training.log"
    with open(killed_output, "w") as output:
        process = subprocess.Popen([*pankcc, "train", "--trainer", TRAINER, "--folds", "0"], env=env, start_new_session=True,
                                   stdout=output, stderr=subprocess.STDOUT)
    deadline = time.time() + 400
    while (len(rows(log)) < 2 or not (fold / "checkpoint_latest.safetensors").exists()) and time.time() < deadline:
        assert process.poll() is None, "training stopped by itself:\n" + killed_output.read_text()[-3000:]
        time.sleep(0.2)
    os.killpg(process.pid, signal.SIGKILL)
    process.wait()
    before = rows(log)
    assert 2 <= len(before) < 4

    out = run("train", "--trainer", TRAINER, "--folds", "0")
    after = rows(log)
    assert "resuming from the last checkpoint" in out and "Resuming at epoch" in "".join(p.read_text() for p in fold.glob("training_log_*.txt"))
    assert [int(r["epoch"]) for r in after] == [0, 1, 2, 3]
    assert after[0] == before[0]  # finished epochs are kept, not repeated
    assert all(r["train_loss"] and r["val_loss"] and r["train_dice_patch"] and r["train_auroc_patch"] and r["val_auroc_patch"] for r in after)
    assert after[1]["val_case_dice"] and after[3]["val_case_dice"] and not after[0]["val_case_dice"]
    assert float(after[3]["lr"]) < float(after[0]["lr"])
    assert "already finished" in run("train", "--trainer", TRAINER, "--folds", "0", "--val-best")
    assert len(list((fold / "oof_best").glob("*_MRI.npz"))) == 3
    assert "(finished)" in run("status")

    run("evaluate", "--name", "smoke", "--trainer", TRAINER, "--splits", splits)
    summary = json.loads((tmp_path / "experiments" / "smoke" / "summary.json").read_text())
    assert summary["all"]["dice"] > 0.5  # fails if any axis of the exported maps is swapped or flipped
    assert (tmp_path / "experiments" / "smoke" / "training_log_fold_0.csv").is_file()
    run("compare")

    # predicting raw files must reproduce the out-of-fold maps, which come from preprocessed data
    validation = json.loads(splits.read_text())[0]["val"]
    images = tmp_path / "test"
    images.mkdir()
    for case in validation:
        (images / f"{case}.nii.gz").symlink_to(tmp_path / "data" / "imagesTr" / f"{case}.nii.gz")
    run("predict", "--trainer", TRAINER, "--folds", "0", "--images", images, "--output", tmp_path / "maps")
    for case in validation:
        a, b = load_probability(tmp_path / "maps" / f"{case}.npz"), load_probability(fold / "oof_final" / f"{case}.npz")
        assert a.shape == (256, 208, 72) and np.abs(a - b).max() < 0.02
        assert b.max() > 0.5 or case == validation[-1]  # the last exam is the negative one
    assert "accepted" in run("submit", "--maps", tmp_path / "maps", "--images", images, "--output", tmp_path / "s.zip")
