# Analysis of the 50-epoch baseline (ResEnc-M, 3 folds)

27 December 2026. Computed from the CSV files in this repository with [eda/09_analysis_resencm_50.py](../eda/09_analysis_resencm_50.py); no images, models or probability maps were used. Setup checks passed: 486 exams, 211 positive, 162 per fold, no duplicates, scores equal to `summary.json`. Square brackets are 95% bootstrap intervals. "Located" means Dice ≥ 0.1. "Adjusted p" is corrected for the number of tests in that table (Holm).

## 1. Main findings

1. **Not finding the tumour is the main problem.** 75 of 211 cancers are not located. They cause 58% of the lost Dice and 83% of the lost localization-aware AUROC. In 72 of the 75 the model does mark something, but in the wrong place.
2. **Size matters most, and brightness also matters.** 21 of 61 tumours under 4.2 mL are located, against 115 of 150 larger ones. Tumours brighter than their surroundings are missed more often at the same size (adjusted p < 0.001). This was not known before.
3. **Healthy exams get very high probabilities.** 233 of 275 reach 0.5 and 67 reach 0.99. The ranked metrics use only the order of exams, so 0.5 itself does not matter; the overlap with cancers does.
4. **The folds agree on both ranked metrics.** Plain AUROC is the exception: fold 1 (0.69) is lower than fold 2 (0.84) by more than chance would usually give, but this is borderline after correction.
5. **The shortcut test is inconclusive.** Among exams with similar `neg_pct`, plain AUROC is between 0.71 and 0.76 depending on the grouping, and every interval for the change includes zero.
6. **Training had not clearly finished.** Validation Dice was still rising in folds 1 and 2, with only mild overfitting.

### The four earlier points

| Earlier point | Result |
|---|---|
| 233 of 275 healthy exams at 0.5 or more | **Confirmed.** So are 199 of 211 cancers, so 0.5 does not separate the classes |
| 75 of 211 cancers not located, mostly small | **Count confirmed, "mostly" only just.** 40 of 75 are under 4.2 mL; 35 are larger |
| Fold differences within chance | **True for both ranked metrics, doubtful for plain AUROC** (p = 0.02, adjusted 0.09) |
| Plain AUROC falls from 0.757 to 0.708 | **Reproduced, but not robust.** It needs 5, 10 or 20 groups; 3 or 4 groups give 0.759 and 0.746 |

## 2. Folds

| | Localization-aware AUROC | Dice | Localization rate | Plain AUROC |
|---|---|---|---|---|
| Fold 0 | 0.644 [0.537, 0.744] | 0.432 [0.356, 0.507] | 0.700 [0.586, 0.800] | 0.804 [0.730, 0.873] |
| Fold 1 | 0.531 [0.423, 0.635] | 0.370 [0.295, 0.444] | 0.614 [0.500, 0.729] | 0.692 [0.600, 0.776] |
| Fold 2 | 0.590 [0.474, 0.697] | 0.370 [0.290, 0.444] | 0.620 [0.493, 0.732] | 0.842 [0.771, 0.899] |
| **All** | **0.572 [0.510, 0.631]** | **0.390 [0.348, 0.435]** | **0.645 [0.578, 0.706]** | **0.757 [0.714, 0.801]** |
| p for the spread between folds | 0.31 | 0.49 | 0.57 | 0.02 (adjusted 0.09) |

The p-values come from 20,000 random reassignments of exams to folds. Tumour volume, contrast, visibility, `neg_pct`, `zero_pct`, noise and body width do not differ clearly between folds (all p > 0.14), so the data give no explanation for fold 1.

Each fold's model has its own highest probability (0.9955, 0.9943, 0.9937). Pooling the folds therefore costs a little: the average of the three plain AUROCs is 0.779, against 0.757 pooled.

## 3. Training

| Mean of epochs 31–40 → 41–50 | Training patch Dice | Validation patch Dice | Validation loss |
|---|---|---|---|
| Fold 0 | 0.406 → 0.457 | 0.363 → 0.374 | −0.204 → −0.207 |
| Fold 1 | 0.402 → 0.474 | 0.370 → 0.425 | −0.160 → −0.187 |
| Fold 2 | 0.396 → 0.472 | 0.363 → 0.384 | −0.181 → −0.205 |

Validation loss is not rising, and the gap to training is 0.05 to 0.09 Dice. Fold 0 looks nearly flat, but the learning rate was almost zero by then, so this does not show that it had converged.

![Training curves](figures_2026_12_26/resencm_50_training.png)

## 4. Cancers

| Group | Exams | Median true volume | Median predicted volume | Dice lost | Localization-aware AUROC lost |
|---|---|---|---|---|---|
| Nothing predicted | 3 | 7.3 mL | 0 | 0.014 | 0.014 |
| Wrong place (Dice < 0.1) | 72 | 3.9 mL | 3.0 mL | 0.340 | 0.341 |
| Poor outline (0.1 to 0.5) | 32 | 8.0 mL | 5.8 mL | 0.103 | 0.035 |
| Good (≥ 0.5) | 104 | 11.2 mL | 13.3 mL | 0.152 | 0.038 |
| **Total lost (1 − score)** | 211 | | | **0.610** | **0.428** |

- **The ranked AUROC is the localization rate times the ranking quality:** 0.645 × 0.887 = 0.572. Perfect ranking without finding more tumours would stop at 0.645.
- **Brightness.** Among tumours of at least 4.2 mL, 86% (50 of 58) of the darker ones are located, 81% (29 of 36) of the similar ones and 64% (36 of 56) of the brighter ones. Among smaller tumours: 43% (10 of 23), 43% (6 of 14) and 21% (5 of 24). The direction is the same in all folds but strongest in fold 1. "Brighter" is relative to a ring that also contains fat, vessels and bowel, so the cause is unknown.
- **Outline size.** Among located tumours, small ones are drawn too large (median 1.6 times the true volume), medium ones about right (1.0) and those over 33.5 mL too small (0.5). No predicted mask exceeds 49 mL, while six tumours exceed 100 mL.
- **Other properties.** Position, visibility (`sep_auc`), shape and noise show no clear effect after accounting for volume and the number of tests. Two groups are too small to test: 2 of the 6 tumours in several parts were missed, and so was the only one touching the border.

![Errors on cancers](figures_2026_12_26/resencm_50_errors.png)

## 5. Healthy exams

262 of 275 get a mask (median 1.4 mL). The probability has a median of 0.965; a quarter of the exams are above 0.989. The 15 highest false alarms (probabilities 0.9941 to 0.9952):

| Fold | Exams (predicted mL) |
|---|---|
| 0 | 516503 (4.9), 313051 (1.8), 404406 (7.2), 471252 (6.8), 209621 (10.6), 622734 (5.5), 475191 (20.1), 554268 (1.8), 561581 (17.1), 991948 (7.7), 693262 (19.2), 571342 (9.3) |
| 1 | 119896 (2.6), 216855 (7.2), 543734 (4.6) |

All 15 have a low `neg_pct` (at most 0.003%), and otherwise share no obvious property. Fold 0 dominates only because its probabilities reach higher. Fold 2's highest are 149850, 301012 and 622875.

## 6. Shortcut check

| Number of equal-sized `neg_pct` groups | 3 | 4 | 5 | 6 | 8 | 10 | 20 |
|---|---|---|---|---|---|---|---|
| Plain AUROC within groups (all exams: 0.757) | 0.759 | 0.746 | 0.711 | 0.743 | 0.728 | 0.713 | 0.708 |
| 95% interval of the change, lower | −0.05 | −0.07 | −0.12 | −0.08 | −0.10 | −0.13 | −0.14 |
| 95% interval of the change, upper | +0.05 | +0.05 | +0.02 | +0.05 | +0.04 | +0.03 | +0.04 |

The test is weak because the classes barely overlap: with 5 groups, the two lowest hold 10 cancers and the two highest 15 healthy exams.

- **Some warning signs.** Finer groups tend to give lower values. In healthy exams, probability rises slightly with `neg_pct` (correlation 0.15, adjusted p = 0.14), and this comes from fold 1 alone (0.35, unadjusted p = 0.0005).
- **Some reassurance.** Cancers whose tumour was missed score no higher than healthy exams (AUROC 0.52 [0.45, 0.60]). A model that mainly recognized the hospital should have scored them higher. Within cancers, probability does not follow `neg_pct` (−0.05).
- **Noise.** Within cancers, probability rises with image noise (0.28, adjusted p < 0.001), but not within healthy exams. The reason is unknown.

`zero_pct`, padding and body width show no clear link. Only E1 (hiding the tumour) or the source of each exam can settle this.

## 7. Exams for a radiologist to look at

These are not claims that a label is wrong.

- **Large tumours missed:** 701212 (268 mL, 2.8 mL predicted), 532818 (21 mL), 311899 (20 mL), 805127 (19 mL), 628653 (18 mL), 171294 (16 mL, nothing predicted), 598786 (15 mL), 238769 (12 mL, very bright).
- **Large tumour barely covered:** 848571 (204 mL, 12 mL predicted).
- **Label at the image border:** 369878, missed.
- **Label in two parts, missed:** 187449, 486291.
- **Confident false alarms:** the exams in section 5, starting with 516503 and 313051. Largest false masks: 650975 (49 mL), 777902 (34 mL), 709722 (30 mL).

## 8. Ranked solutions

Ranked by expected gain on the two ranked metrics per GPU day. Expected effects are **guesses** unless a measured value is given. Times are for three folds; E-numbers refer to [PLAN.md](../PLAN.md).

| # | Solution | Weakness and evidence | Expected effect | GPU time | Main risk |
|---|---|---|---|---|---|
| 1 | **Keep all regions, not only the strongest** (threshold 0.5 or 0.3) | Wrong place. Measured in the sweep: 147 or 148 tumours located instead of 136 | Measured: localization-aware AUROC +0.039, Dice −0.003 to −0.004 | None | Best of 14 settings on the same exams, so slightly optimistic. Recheck on E0 |
| 2 | **E5: fine-tune public weights**, learning rate 1e-3 | Missed tumours, outlines. Review refs. 2, 4, 13: largest gains on PANTHER | Dice +0.04 to +0.10, more tumours located | 1 to 2 days | Memory; effect on AUROC unknown. No weights trained on PANTHER |
| 3 | **E0: 250 epochs** | Unfinished training (section 3) | Dice +0.02 to +0.06 | 1 day | Overfitting; may gain little on small tumours |
| 4 | **E4: pancreas as second label** | 72 masks in the wrong place. Ref. 7: AUROC 0.87 → 0.91 on CT | Fewer wrong places | 1 day | Poor pancreas masks; they must come from one source for all exams |
| 5 | **E3: random intensity changes (GIN)**, before E2 (DA5) | Bright tumours missed; possible shortcut. Ref. 16 | Small in cross-validation, perhaps more on the test hospital | 1 day each | May remove useful contrast |
| 6 | **New: sample small tumours more often** | 40 of 61 small tumours missed. No reference in the review | Uncertain | 1 day | More false alarms, worse large tumours |
| 7 | **E6: cross-entropy only** | Probabilities crowded near 0.99. Refs. 6, 9. Scoring by the mask's mean probability already gives +0.016 at no cost | Better ranking, at most +0.07 | 1 day | Lower Dice |

E7 to E10 come later: they cost 2 days or more and address these weaknesses less directly. E8 has limited room because the images are already resampled to 3 mm slices.

- **Longer training may fix:** poor outlines, some medium-sized missed tumours, part of the false alarms.
- **It probably will not fix:** most tumours under 2 mL, the weakness on bright tumours, any hospital shortcut, and probabilities crowded near 1.

### Recommended next run

**E0: ResEnc-M, 250 epochs, all three folds, about 1 day.** Solution 2 may gain more, but its code is not written and it needs a reference trained under the same rules. E0 is ready now.

```bash
pankcc train --trainer PANKCCTrainer_250epochs
pankcc evaluate --name resencm_250 --trainer PANKCCTrainer_250epochs
```

While it runs, write E5 and E1. When it ends, run E1 (under 1 hour), compare one region with all regions, and then start E5. Decide on the custom model after that.

## 9. Limits

- About 45 tests were made. Correction was applied within tables, not across the whole report, so isolated small p-values may be chance.
- The bootstrap covers the choice of exams, not the randomness of training. Each fold was trained once.
- The location of the false masks is not in the files, so what the model confuses with a tumour is unknown.
- This is a 50-epoch model. Repeat the analysis on E0 before drawing firm conclusions.
