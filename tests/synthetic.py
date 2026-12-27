"""Fake exams with the challenge geometry, for tests only."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

SHAPE = (256, 208, 72)
AFFINE = np.diag([1.25, 1.25, 3.0, 1.0])


def make_exam(seed: int, positive: bool) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x, y, z = np.ogrid[:SHAPE[0], :SHAPE[1], :SHAPE[2]]
    body = ((x - 128) / 115) ** 2 + ((y - 104) / 85) ** 2 < 1
    texture = ndi.zoom(rng.normal(size=(32, 26, 18)).astype(np.float32), (8, 8, 4), order=1)
    volume = (1000 + 250 * texture + rng.normal(0, 60, SHAPE).astype(np.float32)) * body
    mask = np.zeros(SHAPE, np.uint8)
    if positive:
        cx, cy, cz = rng.integers((90, 90, 20), (160, 140, 50))
        mask[((x - cx) / 11) ** 2 + ((y - cy) / 9) ** 2 + ((z - cz) / 4) ** 2 < 1] = 1
        volume[mask > 0] += 1500
    volume[~np.broadcast_to(body, SHAPE)] = rng.integers(-3, 1)  # a few below-zero voxels, as in the real files
    return volume.astype(np.int16), mask


def make_dataset(root: Path, n: int = 9) -> list[dict]:
    """Write a release-like folder and return a matching 3-fold split."""
    samples, cases = [], []
    for folder in ("imagesTr", "labelsTr"):
        (root / folder).mkdir(parents=True)
    for i in range(n):
        case, positive = f"{100000 + i}_MRI", i % 3 != 2
        volume, mask = make_exam(i, positive)
        nib.save(nib.Nifti1Image(volume, AFFINE), root / "imagesTr" / f"{case}.nii.gz")
        sample = {"id": case, "image": {"path": f"imagesTr/{case}.nii.gz"}, "class": int(positive)}
        if positive:
            nib.save(nib.Nifti1Image(mask, AFFINE), root / "labelsTr" / f"{case}.nii.gz")
            sample["label"] = {"path": f"labelsTr/{case}.nii.gz"}
        samples.append(sample), cases.append(case)
    (root / "dataset.json").write_text(json.dumps({"samples": samples}))
    return [{"train": [c for j, c in enumerate(cases) if j // 3 % 3 != k], "val": [c for j, c in enumerate(cases) if j // 3 % 3 == k]}
            for k in range(3)]
