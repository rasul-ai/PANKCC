"""Command line: pankcc splits | convert | preprocess | train | status | evaluate | compare | shortcut | weights | predict | ensemble | submit"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from . import config as c
from .probmaps import PostProcessing


# nnU-Net sets these only when run_training.py is run as a script, so the installed nnUNetv2_train command
# trains without them. Its authors note that more compile threads "don't help and can cause problems".
TRAINING_THREADS = {name: "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                           "TORCHINDUCTOR_COMPILE_THREADS")}


def nnunet(command: str, *args: object) -> None:
    env = {**TRAINING_THREADS, **os.environ} if command == "nnUNetv2_train" else None
    subprocess.run([str(Path(sys.executable).parent / command), *map(str, args)], check=True, env=env)


def cmd_splits(a) -> None:
    from .splits import write_splits
    write_splits(c.SPLITS_FILE)


def cmd_convert(a) -> None:
    from .convert import convert_dataset
    convert_dataset(c.data_root(), c.raw_dataset(), Path(a.splits))


def cmd_preprocess(a) -> None:
    from .convert import install_splits
    nnunet("nnUNetv2_plan_and_preprocess", "-d", c.DATASET_ID, "-pl", a.planner, "-c", c.CONFIGURATION,
           "-npfp", 8, "-np", 8, "--verify_dataset_integrity", *a.extra)
    install_splits(Path(a.splits), c.preprocessed_dataset())


def _checkpoint(fold_dir: Path, kind: str) -> bool:
    return (fold_dir / f"checkpoint_{kind}.safetensors").is_file()


def cmd_train(a) -> None:
    for fold in a.folds:
        fold_dir = c.model_folder(a.trainer, a.plans) / f"fold_{fold}"
        if a.fresh and fold_dir.exists():
            backup = fold_dir.with_name(f"old_{datetime.now():%Y%m%d_%H%M%S}_{fold_dir.name}")
            fold_dir.rename(backup)
            print(f"previous run moved to {backup}")
        args = [c.DATASET_ID, c.CONFIGURATION, fold, "-tr", a.trainer, "-p", a.plans]
        if (fold_dir / "oof_final" / "complete").is_file():
            print(f"fold {fold}: already finished, skipped (use --fresh to train again)")
        elif _checkpoint(fold_dir, "final"):
            print(f"fold {fold}: training is finished, running the missing validation")
            nnunet("nnUNetv2_train", *args, "--val")
        elif _checkpoint(fold_dir, "latest") or _checkpoint(fold_dir, "best"):
            print(f"fold {fold}: resuming from the last checkpoint")
            nnunet("nnUNetv2_train", *args, "--c")
        else:
            nnunet("nnUNetv2_train", *args, *(["-pretrained_weights", a.pretrained] if a.pretrained else []))
        if a.val_best and not (fold_dir / "oof_best" / "complete").is_file():
            nnunet("nnUNetv2_train", *args, "--val", "--val_best")


def cmd_status(a) -> None:
    import pandas as pd
    logs = sorted(Path(c.model_folder("x", "x").parent).glob("*/fold_*/training_log.csv"))
    if not logs:
        print("no training log yet")
    for log in logs:
        d = pd.read_csv(log)
        if d.empty:
            continue
        last, done = d.iloc[-1], (log.parent / "oof_final" / "complete").is_file()
        case = d.dropna(subset=["val_case_dice"])
        text = f"; exam level at epoch {int(case.iloc[-1].epoch)}: localized AUROC {case.iloc[-1].val_case_localized_auroc:.3f}, " \
               f"Dice {case.iloc[-1].val_case_dice:.3f}" if len(case) else ""
        print(f"{log.parent.parent.name} {log.parent.name}: epoch {int(last.epoch)}{' (finished)' if done else ''}, "
              f"loss {last.train_loss:.3f}/{last.val_loss:.3f}, {d.epoch_seconds.tail(20).median():.0f} s per epoch{text}")


def _params(a) -> PostProcessing:
    return PostProcessing(a.threshold, a.alpha, a.min_peak, not a.all_components, a.score)


def cmd_evaluate(a) -> None:
    from .evaluate import evaluate
    folders = [Path(p) for p in a.pred] if a.pred else \
        sorted(c.model_folder(a.trainer, a.plans).glob(f"fold_[0-9]/oof_{a.checkpoint}"))
    summary = evaluate(a.name, folders, c.raw_dataset() / "labelsTr", json.loads(Path(a.splits).read_text()), c.EXPERIMENTS / a.name, _params(a))
    print(json.dumps({"folds": summary["folds"], **summary["all"]}, indent=2))


def cmd_compare(a) -> None:
    from .evaluate import compare
    folders = [c.EXPERIMENTS / n for n in a.names] if a.names else sorted(p.parent for p in c.EXPERIMENTS.glob("*/cases.csv"))
    if not folders:
        raise SystemExit("nothing evaluated yet")
    table = compare(folders, a.reference)
    table.to_csv(c.EXPERIMENTS / "comparison.csv", index=False)
    print(table.to_string(index=False))


def cmd_shortcut(a) -> None:
    from .shortcut import collect, predict, report
    model, splits = c.model_folder(a.trainer, a.plans), json.loads(Path(a.splits).read_text())
    images, labels = c.raw_dataset() / "imagesTr", c.raw_dataset() / "labelsTr"
    unfinished = [f for f in a.folds if not (model / f"fold_{f}" / "oof_final" / "complete").is_file()]
    if unfinished:
        raise SystemExit(f"folds {unfinished} of {model.name} are not finished")
    predict(model, splits, a.folds, images, labels, a.margin_mm)
    d = collect(model, splits, a.folds, images, labels, a.margin_mm, _params(a))
    print(json.dumps(report(a.name, d, c.EXPERIMENTS / a.name, a.margin_mm, _params(a)), indent=2))


def cmd_weights(a) -> None:
    from .weights import prepare
    prepare(a.source, c.preprocessed_dataset() / f"{c.DEFAULT_PLANS}.json", Path(a.file) if a.file else None)


def cmd_predict(a) -> None:
    from .predict import predict_folder
    predict_folder(Path(a.images), c.model_folder(a.trainer, a.plans), a.folds, Path(a.output))


def cmd_ensemble(a) -> None:
    from .predict import ensemble
    ensemble([Path(p) for p in a.maps], Path(a.output))


def cmd_submit(a) -> None:
    from .predict import make_submission
    make_submission(Path(a.maps), Path(a.images), Path(a.output), _params(a))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pankcc", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, func, help_, *groups):
        s = sub.add_parser(name, help=help_, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        s.set_defaults(func=func)
        if "splits" in groups:
            s.add_argument("--splits", default=str(c.SPLITS_FILE))
        if "model" in groups:
            s.add_argument("--trainer", default=c.DEFAULT_TRAINER)
            s.add_argument("--plans", default=c.DEFAULT_PLANS)
        if "folds" in groups:
            s.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2])
        if "post" in groups:
            d = PostProcessing()
            s.add_argument("--threshold", type=float, default=d.threshold)
            s.add_argument("--alpha", type=float, default=d.alpha, help="fallback mask: fraction of the peak")
            s.add_argument("--min-peak", type=float, default=d.min_peak, help="fallback only above this peak; 2 disables it")
            s.add_argument("--all-components", action="store_true", help="keep every component, not only the strongest")
            s.add_argument("--score", choices=["peak", "top_ml", "mean"], default=d.score)
        return s

    add("splits", cmd_splits, "write the fixed 3-fold split from the EDA tables")
    add("convert", cmd_convert, "convert the released training set to nnU-Net format", "splits")
    s = add("preprocess", cmd_preprocess, "plan and preprocess with nnU-Net", "splits")
    s.add_argument("--planner", default=c.DEFAULT_PLANNER)
    s.add_argument("extra", nargs="*", help="more nnUNetv2_plan_and_preprocess options, after --")
    s = add("train", cmd_train, "train folds one after the other; resumes by itself", "model", "folds")
    s.add_argument("--fresh", action="store_true", help="start again (the old run is renamed, not deleted)")
    s.add_argument("--pretrained", help="nnU-Net checkpoint to start from")
    s.add_argument("--val-best", action="store_true", help="also predict the validation fold with checkpoint_best")
    add("status", cmd_status, "progress of all runs")
    s = add("evaluate", cmd_evaluate, "score out-of-fold predictions with the official metrics", "splits", "model", "post")
    s.add_argument("--name", required=True, help="experiment name, results go to experiments/<name>/")
    s.add_argument("--checkpoint", choices=["final", "best"], default="final")
    s.add_argument("--pred", nargs="+", help="folders of <case>.npz maps from any other model")
    s = add("compare", cmd_compare, "rank evaluated models with paired bootstrap intervals")
    s.add_argument("names", nargs="*", help="experiments (default: all)")
    s.add_argument("--reference", help="model the others are compared with (default: the first)")
    s = add("shortcut", cmd_shortcut, "E1: check whether the model reacts to something besides the tumour", "splits", "model", "folds", "post")
    s.add_argument("--name", required=True, help="experiment name, results go to experiments/<name>/shortcut.json")
    s.add_argument("--margin-mm", type=float, default=5.0, help="also hide this much around the tumour")
    s = add("weights", cmd_weights, "E5: download public pretrained weights and convert them to our network")
    s.add_argument("source", choices=["multitalent", "openmind"])
    s.add_argument("--file", help="original checkpoint, if it is already on this machine")
    s = add("predict", cmd_predict, "predict new exams with the fold ensemble", "model", "folds")
    s.add_argument("--images", required=True)
    s.add_argument("--output", required=True)
    s = add("ensemble", cmd_ensemble, "average the probability maps of several models")
    s.add_argument("maps", nargs="+")
    s.add_argument("--output", required=True)
    s = add("submit", cmd_submit, "build and check submission.zip", "post")
    s.add_argument("--maps", required=True)
    s.add_argument("--images", required=True)
    s.add_argument("--output", required=True, help="e.g. submissions/2027-01-08_resencm.zip")
    return p


def main() -> None:
    args = parser().parse_args()
    c.setup_environment()
    args.func(args)


if __name__ == "__main__":
    main()
