"""Predict unseen exams with the fold ensemble and pack a submission."""
import csv
import zipfile
from pathlib import Path

import numpy as np

from .config import CONFIGURATION, IMAGE_SHAPE, TUMOUR_LABEL, starter_kit
from .convert import clip_negative
from .probmaps import PostProcessing, load_probability, postprocess, save_probability


def predict_folder(images: Path, model: Path, folds: list[int], output: Path, checkpoint: str = "checkpoint_final.safetensors") -> None:
    """Average the folds and write one probability map per <stem>.nii.gz. Finished exams are skipped."""
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    files = sorted(images.glob("*.nii.gz"))
    if not files:
        raise SystemExit(f"no .nii.gz in {images}")
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True,
                                device=torch.device("cuda"), allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(model), use_folds=folds, checkpoint_name=checkpoint)
    reader = predictor.plans_manager.image_reader_writer_class()
    tumour = predictor.dataset_json["labels"][TUMOUR_LABEL]
    for i, file in enumerate(files, 1):
        target = output / f"{file.name.removesuffix('.nii.gz')}.npz"
        if target.exists():
            continue
        volume, properties = reader.read_images([str(file)])
        _, probs = predictor.predict_single_npy_array(clip_negative(volume), properties, None, None, True)
        save_probability(target, probs[tumour].transpose(2, 1, 0))
        print(f"{i}/{len(files)} {file.name}", flush=True)


def ensemble(folders: list[Path], output: Path) -> None:
    """Average the probability maps of several models (same exams in every folder)."""
    names = [sorted(f.name for f in folder.glob("*_MRI.npz")) for folder in folders]
    if not names[0] or any(n != names[0] for n in names):
        raise SystemExit("the folders do not hold the same exams")
    for name in names[0]:
        save_probability(output / name, np.mean([load_probability(folder / name) for folder in folders], axis=0))
    print(f"{len(names[0])} ensembled maps in {output}")


def make_submission(maps: Path, images: Path, output: Path, params: PostProcessing) -> None:
    """Write submission.zip and check it with the official script, for the exact set of test images."""
    write_rle, check_zip = starter_kit("nifti_to_npz").write_rle, starter_kit("check_submission").check_zip
    stems = sorted(f.name.removesuffix(".nii.gz") for f in images.glob("*.nii.gz"))
    missing = [s for s in stems if not (maps / f"{s}.npz").is_file()]
    if not stems or missing:
        raise SystemExit(f"{len(stems)} test images, {len(missing)} without prediction: {missing[:5]}")
    folder = output.with_suffix("")
    folder.mkdir(parents=True, exist_ok=False)
    empty = 0
    with open(folder / "classification.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename_stem", "malignant"])
        for stem in stems:
            mask, score = postprocess(load_probability(maps / f"{stem}.npz"), params)
            if mask.shape != IMAGE_SHAPE:
                raise SystemExit(f"{stem}: mask shape {mask.shape}, expected {IMAGE_SHAPE}")
            write_rle(mask, folder / "labelsTs" / f"{stem}.npz.gz")
            writer.writerow([stem, f"{min(max(score, 0.0), 1.0):.8f}"])
            empty += not mask.any()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
        for file in sorted(folder.rglob("*")):
            if file.is_file():
                z.write(file, file.relative_to(folder))
    # The kit's --phase final expects 150 masks while the rules ask for 160, so the count comes from the images.
    errors = check_zip(output, len(stems))
    if errors:
        raise SystemExit("submission rejected:\n  " + "\n  ".join(errors))
    print(f"{output}: {len(stems)} exams, {empty} empty masks, accepted by the official check")
