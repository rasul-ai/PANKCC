"""Challenge metrics, to use on your own validation split.

Ranked metrics:
- Task 1, detection: localization-aware AUROC over all cases. The probability of a positive case
  counts only if its predicted mask has a Dice >= 0.10 with the reference; otherwise the case is
  missed and its probability is set to 0. Negative cases keep their probability.
- Task 2, segmentation: Dice per case, averaged over the positive cases only (reference mask not
  empty). Negative cases do not enter the Dice; for them you still submit an empty mask.

Final ranking: teams are ranked on each metric separately and the two ranks are averaged; ties are
broken by the higher localization-aware AUROC. The aggregated score (mean of the two metrics) only
sorts the live leaderboard.

Secondary metrics (reported, never ranked): standard AUROC, sensitivity at 90 % specificity,
localization rate, NSD at 2 mm, HD95, Dice by tumour size, non-empty masks on negative cases.

Usage in your code:
    from metrics import evaluate, localized_auroc, mean_dice

Usage to see the numbers on a synthetic example:
    python metrics.py --demo
"""

import argparse
import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from scipy import ndimage
from sklearn.metrics import roc_auc_score

LOCALIZATION_DICE = 0.10  # a positive case is localized if Dice >= this value
TARGET_SPECIFICITY = 0.90
NSD_TOLERANCE_MM = 2.0
TUMOUR_SIZE_BINS_ML = (0.0, 4.2, 33.5, math.inf)  # about < 2 cm, 2-4 cm, > 4 cm
CROP_MARGIN = 2

DEMO_SHAPE = (16, 16, 16)
DEMO_SPACING = (1.0, 1.0, 3.0)
DEMO_CASES = 6
DEMO_SHIFT = 2
DEMO_MISSED_CASE = 4

Mask = npt.NDArray[np.generic]


# --------------------------------------------------------------------------- segmentation
def dice(prediction: Mask, reference: Mask) -> float:
    """
    Compute the Dice overlap of two binary masks (any value > 0 is tumour).

    Args:
        prediction (Mask): predicted mask.
        reference (Mask): reference mask, same shape, not empty.
    Returns:
        float: 2 x |P and R| / (|P| + |R|), in [0, 1].
    Raises:
        ValueError: if the shapes differ or the reference is empty.
    """
    pred, ref = _binary_pair(prediction, reference)
    return 2.0 * int((pred & ref).sum()) / (int(pred.sum()) + int(ref.sum()))


def case_dices(predictions: Sequence[Mask], references: Sequence[Mask]) -> list[float | None]:
    """
    Compute the Dice of every case, None for the negative cases.

    Args:
        predictions (Sequence[Mask]): predicted masks, one per case.
        references (Sequence[Mask]): reference masks, same order (empty = negative case).
    Returns:
        list[float | None]: one Dice per case, as expected by `localized_auroc`.
    """
    return [dice(p, r) if np.any(r) else None for p, r in zip(predictions, references, strict=True)]


def mean_dice(predictions: Sequence[Mask], references: Sequence[Mask]) -> float:
    """
    Average the Dice over the positive cases; negative cases are skipped. RANKED (task 2).

    Args:
        predictions (Sequence[Mask]): predicted masks, one per case.
        references (Sequence[Mask]): reference masks, same order.
    Returns:
        float: mean Dice of the positive cases.
    Raises:
        ValueError: if there is no positive case.
    """
    scores = [d for d in case_dices(predictions, references) if d is not None]
    if not scores:
        raise ValueError("no positive case: Dice is undefined")
    return float(np.mean(scores))


# --------------------------------------------------------------------------- detection
def auroc(is_malignant: Sequence[int], probabilities: Sequence[float]) -> float:
    """
    Compute the standard area under the ROC curve over all cases. Secondary metric.

    Args:
        is_malignant (Sequence[int]): reference class per case (1 = malignant, 0 = not).
        probabilities (Sequence[float]): predicted probability of malignancy per case.
    Returns:
        float: AUROC in [0, 1] (ties count one half).
    Raises:
        ValueError: if only one class is present.
    """
    if len(set(is_malignant)) < 2:
        raise ValueError("AUROC needs positive and negative cases")
    return float(roc_auc_score(is_malignant, probabilities))


def localized_scores(
    is_malignant: Sequence[int],
    probabilities: Sequence[float],
    dices: Sequence[float | None],
    min_dice: float = LOCALIZATION_DICE,
) -> list[float]:
    """
    Set to 0 the probability of the positive cases whose tumour was not localized.

    Args:
        is_malignant (Sequence[int]): reference class per case (1 = malignant, 0 = not).
        probabilities (Sequence[float]): predicted probability of malignancy per case.
        dices (Sequence[float | None]): Dice per case, None for negatives (see `case_dices`).
        min_dice (float): localization threshold, inclusive.
    Returns:
        list[float]: probabilities used by the localization-aware AUROC.
    """
    return [
        0.0 if label == 1 and (d is None or d < min_dice) else float(probability)
        for label, probability, d in zip(is_malignant, probabilities, dices, strict=True)
    ]


def localized_auroc(
    is_malignant: Sequence[int],
    probabilities: Sequence[float],
    dices: Sequence[float | None],
    min_dice: float = LOCALIZATION_DICE,
) -> float:
    """
    Compute the localization-aware AUROC over all cases. RANKED (task 1).

    Args:
        is_malignant (Sequence[int]): reference class per case (1 = malignant, 0 = not).
        probabilities (Sequence[float]): predicted probability of malignancy per case.
        dices (Sequence[float | None]): Dice per case, None for negatives (see `case_dices`).
        min_dice (float): localization threshold, inclusive.
    Returns:
        float: AUROC of `localized_scores`, in [0, 1].
    Raises:
        ValueError: if only one class is present.
    """
    return auroc(is_malignant, localized_scores(is_malignant, probabilities, dices, min_dice))


def aggregated_score(localized_auroc_score: float, dice_score: float) -> float:
    """
    Combine detection and segmentation into the score that sorts the live leaderboard.

    The final ranking does not use it: it averages the ranks of the two metrics.

    Args:
        localized_auroc_score (float): localization-aware AUROC.
        dice_score (float): mean Dice of the positive cases.
    Returns:
        float: mean of the two.
    """
    return (localized_auroc_score + dice_score) / 2.0


# --------------------------------------------------------------------------- secondary metrics
def sensitivity_at_specificity(
    is_malignant: Sequence[int],
    scores: Sequence[float],
    target_specificity: float = TARGET_SPECIFICITY,
) -> float:
    """
    Compute the sensitivity at the lowest threshold that reaches the target specificity.

    A case is called positive when its score is strictly above the threshold. The challenge
    reports it on the localization-aware probabilities (see `localized_scores`).

    Args:
        is_malignant (Sequence[int]): reference class per case (1 = malignant, 0 = not).
        scores (Sequence[float]): score per case.
        target_specificity (float): specificity to reach.
    Returns:
        float: sensitivity in [0, 1].
    Raises:
        ValueError: if only one class is present.
    """
    labels, values = np.asarray(is_malignant), np.asarray(scores, dtype=float)
    negatives, positives = np.sort(values[labels == 0]), values[labels == 1]
    if negatives.size == 0 or positives.size == 0:
        raise ValueError("sensitivity at specificity needs positive and negative cases")
    rank = min(math.ceil(target_specificity * negatives.size), negatives.size)
    return float(np.mean(positives > negatives[rank - 1]))


def hd95(prediction: Mask, reference: Mask, spacing: Sequence[float]) -> float:
    """
    Compute the 95th percentile Hausdorff distance (symmetric).

    Args:
        prediction (Mask): predicted mask.
        reference (Mask): reference mask, same shape, not empty.
        spacing (Sequence[float]): voxel size in mm.
    Returns:
        float: HD95 in mm (image diagonal when the prediction is empty).
    Raises:
        ValueError: if the shapes differ or the reference is empty.
    """
    pred, ref = _binary_pair(prediction, reference)
    if not pred.any():
        return float(np.sqrt(np.sum((np.asarray(ref.shape) * np.asarray(spacing)) ** 2)))
    forward, backward = _surface_distances(pred, ref, spacing)
    return float(max(np.percentile(forward, 95), np.percentile(backward, 95)))


def nsd(
    prediction: Mask,
    reference: Mask,
    spacing: Sequence[float],
    tolerance_mm: float = NSD_TOLERANCE_MM,
) -> float:
    """
    Compute the Normalized Surface Distance (surface Dice) at a tolerance.

    Args:
        prediction (Mask): predicted mask.
        reference (Mask): reference mask, same shape, not empty.
        spacing (Sequence[float]): voxel size in mm.
        tolerance_mm (float): accepted boundary error in mm.
    Returns:
        float: NSD in [0, 1] (0 when the prediction is empty).
    Raises:
        ValueError: if the shapes differ or the reference is empty.
    """
    pred, ref = _binary_pair(prediction, reference)
    if not pred.any():
        return 0.0
    forward, backward = _surface_distances(pred, ref, spacing)
    within = int((forward <= tolerance_mm).sum()) + int((backward <= tolerance_mm).sum())
    return within / (forward.size + backward.size)


def _binary_pair(
    prediction: Mask, reference: Mask
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """
    Check two masks and make them boolean (any value > 0 is tumour).

    Args:
        prediction (Mask): predicted mask.
        reference (Mask): reference mask.
    Returns:
        tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]: boolean masks.
    Raises:
        ValueError: if the shapes differ or the reference is empty.
    """
    if prediction.shape != reference.shape:
        raise ValueError(f"mask shape {prediction.shape}, expected {reference.shape}")
    pred, ref = np.asarray(prediction) > 0, np.asarray(reference) > 0
    if not ref.any():
        raise ValueError("only defined on positive cases (non-empty reference)")
    return pred, ref


def _surface_distances(
    pred: npt.NDArray[np.bool_], ref: npt.NDArray[np.bool_], spacing: Sequence[float]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Compute the distances between the surfaces of two non-empty masks.

    Args:
        pred (npt.NDArray[np.bool_]): predicted mask.
        ref (npt.NDArray[np.bool_]): reference mask.
        spacing (Sequence[float]): voxel size in mm.
    Returns:
        tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: distances in mm, prediction to
            reference and reference to prediction.
    """
    # Crop to the bounding box of both masks: same distances, much faster.
    coords = np.argwhere(pred | ref)
    low = np.maximum(coords.min(axis=0) - CROP_MARGIN, 0)
    high = np.minimum(coords.max(axis=0) + CROP_MARGIN + 1, pred.shape)
    box = tuple(slice(a, b) for a, b in zip(low, high, strict=True))
    structure = ndimage.generate_binary_structure(pred.ndim, 1)
    pred_surface, ref_surface = (
        mask & ~ndimage.binary_erosion(mask, structure=structure) for mask in (pred[box], ref[box])
    )
    to_ref = ndimage.distance_transform_edt(~ref_surface, sampling=spacing)
    to_pred = ndimage.distance_transform_edt(~pred_surface, sampling=spacing)
    return to_ref[pred_surface], to_pred[ref_surface]


# --------------------------------------------------------------------------- everything at once
def evaluate(
    is_malignant: Sequence[int],
    probabilities: Sequence[float],
    predictions: Sequence[Mask],
    references: Sequence[Mask],
    spacings: Sequence[Sequence[float]] | None = None,
) -> dict[str, float | None]:
    """
    Compute every metric of a validation split, as the challenge does.

    Args:
        is_malignant (Sequence[int]): reference class per case (1 = malignant, 0 = not).
        probabilities (Sequence[float]): predicted probability of malignancy per case.
        predictions (Sequence[Mask]): predicted masks, same order.
        references (Sequence[Mask]): reference masks, same order (empty = negative case).
        spacings (Sequence[Sequence[float]] | None): voxel sizes in mm, same order. Without them,
            HD95, NSD and Dice by tumour size are left out.
    Returns:
        dict[str, float | None]: metric name to value (None = no tumour in that size range).
    Raises:
        ValueError: if a class disagrees with its reference mask, or a class is absent.
    """
    pairs = list(zip(predictions, references, strict=True))
    if [int(label) for label in is_malignant] != [int(np.any(r)) for r in references]:
        raise ValueError("positive cases need a non-empty reference, negative cases an empty one")
    dices = case_dices(predictions, references)
    localized = localized_scores(is_malignant, probabilities, dices)
    localized_auroc_score = auroc(is_malignant, localized)
    positive_dices = [d for d in dices if d is not None]
    dice_score = float(np.mean(positive_dices))
    results: dict[str, float | None] = {
        "localized_auroc": localized_auroc_score,
        "dice": dice_score,
        "aggregated": aggregated_score(localized_auroc_score, dice_score),
        "auroc_standard": auroc(is_malignant, probabilities),
        "sensitivity_at_specificity": sensitivity_at_specificity(is_malignant, localized),
        "localization_rate": float(np.mean([d >= LOCALIZATION_DICE for d in positive_dices])),
        "false_positive_masks": sum(
            d is None and bool(np.any(p)) for d, (p, _) in zip(dices, pairs, strict=True)
        ),
    }
    if spacings is None:
        return results
    positives = [(p, r, s) for (p, r), s in zip(pairs, spacings, strict=True) if np.any(r)]
    results["nsd"] = float(np.mean([nsd(p, r, s) for p, r, s in positives]))
    results["hd95_mm"] = float(np.mean([hd95(p, r, s) for p, r, s in positives]))
    volumes = [float((r > 0).sum() * np.prod(s) / 1000.0) for _, r, s in positives]
    for low, high in zip(TUMOUR_SIZE_BINS_ML[:-1], TUMOUR_SIZE_BINS_ML[1:], strict=True):
        in_bin = [d for d, v in zip(positive_dices, volumes, strict=True) if low <= v < high]
        results[f"dice_{low:g}-{high:g}_ml"] = float(np.mean(in_bin)) if in_bin else None
    return results


def run_demo() -> None:
    """
    Print the metrics of a synthetic validation split with imperfect predictions.

    One positive case gets a high probability but an empty mask: the standard AUROC rewards it,
    the localization-aware AUROC does not.

    Returns:
        None
    """
    rng = np.random.default_rng(0)
    references, predictions, classes = [], [], []
    for index in range(DEMO_CASES):
        reference = np.zeros(DEMO_SHAPE, dtype=np.uint8)
        is_positive = index % 2 == 0
        if is_positive:
            reference[4:10, 4:10, 4:10] = 1
        prediction = np.roll(reference, DEMO_SHIFT, axis=0)
        if index == DEMO_MISSED_CASE:
            prediction = np.zeros_like(reference)
        references.append(reference)
        predictions.append(prediction)
        classes.append(int(is_positive))
    probabilities = [float(np.clip(c * 0.4 + rng.uniform(0, 0.7), 0, 1)) for c in classes]
    results = evaluate(classes, probabilities, predictions, references, [DEMO_SPACING] * DEMO_CASES)
    print(f"Ranked metrics ({DEMO_CASES} cases, one tumour missed on purpose)")
    print(f"  Localization-aware AUROC (all cases): {results.pop('localized_auroc'):.4f}")
    print(f"  Dice (positive cases only): {results.pop('dice'):.4f}")
    print("Live leaderboard only")
    print(f"  Aggregated score: {results.pop('aggregated'):.4f}")
    print("Secondary metrics (never ranked)")
    for name, value in results.items():
        print(f"  {name}: {'n/a' if value is None else format(value, '.4g')}")


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run the demo.

    Args:
        argv (Sequence[str] | None): command-line arguments, None for sys.argv.
    Returns:
        int: exit code (0 on success).
    """
    parser = argparse.ArgumentParser(description="Challenge metrics")
    parser.add_argument("--demo", action="store_true", help="print metrics on a synthetic example")
    args = parser.parse_args(argv)
    if not args.demo:
        parser.print_help()
        return 0
    run_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
