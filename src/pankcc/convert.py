"""Convert the released training set to nnU-Net format."""
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import nibabel as nib
import numpy as np

from .config import TUMOUR_LABEL


def clip_negative(volume: np.ndarray) -> np.ndarray:
    """
    Set below-zero voxels to 0.

    The share of below-zero voxels alone separates the classes (AUROC 0.94 in the EDA report), although it is an
    interpolation artefact. Without this step a network can learn it instead of the tumour.
    """
    return np.maximum(volume, 0)


def _convert(sample: dict, source: Path, target: Path) -> str:
    image = nib.load(source / sample["image"]["path"])
    case = Path(sample["image"]["path"]).name.removesuffix(".nii.gz")
    volume = np.asanyarray(image.dataobj)
    if "label" in sample:
        label = nib.load(source / sample["label"]["path"])
        mask = (np.asanyarray(label.dataobj) > 0).astype(np.uint8)
        if mask.shape != volume.shape or not np.allclose(label.affine, image.affine, atol=1e-3):
            raise ValueError(f"{case}: label and image geometry differ")
    else:
        mask = np.zeros(volume.shape, np.uint8)
    if bool(mask.any()) != bool(sample["class"]):
        raise ValueError(f"{case}: class {sample['class']} disagrees with its mask")
    nib.save(nib.Nifti1Image(clip_negative(volume), image.affine), target / "imagesTr" / f"{case}_0000.nii.gz")
    nib.save(nib.Nifti1Image(mask, image.affine), target / "labelsTr" / f"{case}.nii.gz")
    return case


def convert_dataset(source: Path, target: Path, splits_file: Path, workers: int = 8) -> None:
    index = source / "dataset.json"
    if not index.is_file():
        raise SystemExit(f"{index} not found. Copy the released training set there or set PANKCC_DATA to its folder.")
    samples = json.loads(index.read_text())["samples"]
    for folder in ("imagesTr", "labelsTr"):
        (target / folder).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        cases = list(pool.map(partial(_convert, source=source, target=target), samples, chunksize=4))
    split_cases = {c for split in json.loads(splits_file.read_text()) for c in split["val"]}
    if set(cases) != split_cases:
        raise SystemExit(f"{splits_file} covers {len(split_cases)} exams, the dataset has {len(cases)}, "
                         f"{len(set(cases) ^ split_cases)} differ")
    (target / "dataset.json").write_text(json.dumps({
        "name": target.name, "channel_names": {"0": "T1_arterial"}, "labels": {"background": 0, TUMOUR_LABEL: 1},
        "numTraining": len(cases), "file_ending": ".nii.gz"}, indent=2))
    print(f"{len(cases)} exams ({sum(s['class'] for s in samples)} positive) written to {target}")


def install_splits(splits_file: Path, preprocessed: Path) -> None:
    """nnU-Net reads splits_final.json; without it, it would create its own unstratified 5-fold split."""
    preprocessed.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(splits_file, preprocessed / "splits_final.json")
