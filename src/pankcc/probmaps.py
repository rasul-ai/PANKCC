"""Tumour probability maps: the common output of every model, and how they become a mask and an exam score."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

FLOOR = 1e-4  # smaller probabilities are stored as 0
VOXELS_PER_ML = round(1000 / (1.25 * 1.25 * 3.0))


def save_probability(path: Path, prob: np.ndarray) -> None:
    """Save a (x, y, z) probability map, cropped to its non-zero box (float32: confident exams must not tie at 1)."""
    prob = np.where(prob < FLOOR, 0, prob).astype(np.float32)
    box = ndi.find_objects((prob > 0).astype(np.uint8))
    box = box[0] if box and box[0] is not None else (slice(0, 1),) * 3
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, prob=prob[box], offset=np.array([s.start for s in box]), shape=np.array(prob.shape))
    tmp.replace(path)


def load_probability(path: Path) -> np.ndarray:
    with np.load(path) as f:
        full = np.zeros(f["shape"], np.float32)
        part, offset = f["prob"], f["offset"]
    full[tuple(slice(o, o + n) for o, n in zip(offset, part.shape, strict=True))] = part
    return full


@dataclass(frozen=True)
class PostProcessing:
    """
    threshold: voxels at or above it are tumour.
    alpha, min_peak: if no voxel reaches the threshold but the peak is at least min_peak, keep voxels above
        alpha * peak (peak-scaled candidate, after PanDx). On a positive exam an empty mask costs both metrics.
        Set min_peak above 1 to switch this off.
    single: keep only the component with the largest summed probability (205 of 211 labels are one piece).
    score: exam probability, computed inside the kept mask as the rules require. "peak" is its maximum, "top_ml" the
        mean of its 1 mL of most confident voxels, "mean" its average.
    """

    threshold: float = 0.5
    alpha: float = 0.4
    min_peak: float = 0.05
    single: bool = True
    score: str = "peak"


def postprocess(prob: np.ndarray, p: PostProcessing = PostProcessing()) -> tuple[np.ndarray, float]:
    """Return the binary mask and the exam probability."""
    peak = float(prob.max())
    mask = prob >= p.threshold
    if not mask.any() and peak >= p.min_peak:
        mask = prob >= p.alpha * peak
    if not mask.any():
        return mask.astype(np.uint8), peak
    if p.single:
        labels, n = ndi.label(mask, np.ones((3, 3, 3)))
        if n > 1:
            mask = labels == 1 + int(np.argmax(ndi.sum_labels(prob, labels, range(1, n + 1))))
    values = prob[mask]
    if p.score == "peak":
        score = values.max()
    elif p.score == "top_ml":
        score = np.sort(values)[-VOXELS_PER_ML:].mean()
    elif p.score == "mean":
        score = values.mean()
    else:
        raise ValueError(f"unknown score {p.score!r}")
    return mask.astype(np.uint8), float(score)
