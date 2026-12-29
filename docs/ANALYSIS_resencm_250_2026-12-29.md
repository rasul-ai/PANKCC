# Analysis of the 250-epoch baseline (ResEnc-M, folds 0 and 1)

29 December 2026. Computed with [eda/10_analysis_resencm_250.py](../eda/10_analysis_resencm_250.py) from the out-of-fold probability maps and the official metrics. Fold 2 was not trained, to save time. All comparisons with the 50-epoch run use the same 324 exams (140 cancers, 184 healthy). Square brackets are 95% bootstrap intervals. "Located" means Dice ≥ 0.1. Follows the [50-epoch analysis](ANALYSIS_resencm_50_2026-12-27.md).

## 1. Main findings

1. **Longer training helped both ranked metrics.** Localization-aware AUROC rose from 0.583 to 0.667 and Dice from 0.401 to 0.466. Both intervals of the change exclude zero.
2. **Missed tumours are still the main problem.** 40 of 140 cancers are not located (48 before). They cause 53% of the lost Dice and 86% of the lost localization-aware AUROC.
3. **The model does not see most of the tumours it misses.** In 34 of the 40, the probability inside the tumour never reaches 0.05. No threshold or choice of region can recover these; the model itself has to change.
4. **Keeping all regions no longer helps.** It was the top suggestion of the last report (+0.039 AUROC). Here it gives +0.007 [0.000, 0.018] and costs 0.007 Dice.
5. **The two folds now differ clearly in how well they rank exams.** Plain AUROC is 0.903 in fold 0 and 0.747 in fold 1 (p = 0.001). Dice is similar (0.478 and 0.453).
6. **A hospital shortcut is neither shown nor excluded.** The indirect checks are mostly reassuring, but fold 0's late jump in AUROC needs the direct test, E1.

## 2. Scores

| | 50 epochs | 250 epochs | Change |
|---|---|---|---|
| **Localization-aware AUROC** | 0.583 | **0.667** [0.594, 0.738] | +0.084 [0.034, 0.138] |
| **Dice** | 0.401 | **0.466** [0.411, 0.520] | +0.065 [0.030, 0.101] |
| Localization rate | 0.657 | 0.714 [0.636, 0.786] | +0.057 [−0.007, 0.121] |
| Plain AUROC | 0.743 | 0.844 [0.799, 0.883] | +0.101 [0.048, 0.156] |
| Dice, tumours under 4.2 mL (n = 40) | 0.146 | 0.277 [0.175, 0.381] | +0.132 [0.059, 0.211] |

| | Localization-aware AUROC | Change | Dice | Change | Plain AUROC |
|---|---|---|---|---|---|
| Fold 0 | 0.718 [0.613, 0.819] | +0.074 [0.011, 0.140] | 0.478 [0.403, 0.552] | +0.046 [0.003, 0.091] | 0.903 |
| Fold 1 | 0.588 [0.488, 0.688] | +0.057 [−0.022, 0.139] | 0.453 [0.375, 0.528] | +0.083 [0.030, 0.140] | 0.747 |

Fold 1 was also the weaker of the two at 50 epochs. The folds ran on different machines (Tesla T4 and RTX 5060 Ti) with the same settings, so exams, chance in training and machine cannot be separated.

## 3. Training

![Training curves](figures_2026_12_29/resencm_250_training.png)

| Exam check, no mirroring | Epoch 50 | 100 | 150 | 200 | 250 |
|---|---|---|---|---|---|
| Fold 0: Dice | 0.307 | 0.381 | 0.440 | 0.463 | 0.471 |
| Fold 0: localization-aware AUROC | 0.465 | 0.501 | 0.575 | 0.628 | 0.713 |
| Fold 1: Dice | 0.328 | 0.400 | 0.417 | 0.447 | 0.439 |
| Fold 1: localization-aware AUROC | 0.477 | 0.490 | 0.522 | 0.530 | 0.573 |

- **Dice has nearly levelled off.** It changed by +0.008 and −0.008 over the last 50 epochs, while training Dice kept rising. The gap between training and validation patch Dice is now 0.17 to 0.19 (0.05 to 0.09 at 50 epochs). Overfitting is growing, although validation loss is not rising.
- **AUROC was still rising**, so 1000 epochs could improve the ranking. The learning rate falls to zero at the end of any run, so these curves cannot prove it.
- **Fold 0 jumped late.** Its validation patch AUROC rose from about 0.80 to 0.88 around epoch 218. Between the checks at 200 and 250, plain exam AUROC went from 0.745 to 0.880 with no more tumours located. Both runs were interrupted and resumed (fold 0 at epoch 222, fold 1 at 201), but the jump began before the resume, and the split and settings were unchanged.

## 4. Cancers

| Group | 50 epochs | 250 epochs | Dice lost | Localization-aware AUROC lost |
|---|---|---|---|---|
| Nothing predicted | 3 | 3 | 0.021 | 0.021 |
| Wrong place (Dice < 0.1) | 45 | 37 | 0.263 | 0.264 |
| Poor outline (0.1 to 0.5) | 21 | 15 | 0.076 | 0.015 |
| Good (≥ 0.5) | 71 | 85 | 0.174 | 0.033 |
| **Total lost (1 − score)** | | | **0.534** | **0.333** |

- **Small tumours gained most.** 18 of 40 under 4.2 mL are located (11 before). Above 8 mL nothing changed: 58 of 67, against 59.
- **Bright tumours remain harder.** 30 of 53 tumours brighter than their surroundings are located, against 43 of 56 darker ones. The link holds after accounting for volume (p = 0.009).
- **Where the wrong marks are:** 12 of 37 are within 10 mm of the tumour, 18 are more than 30 mm away. The pancreas is not labelled, so how many lie outside it is unknown.
- **Large tumours are still drawn too small**: median 0.69 of the true volume above 33.5 mL.

![Errors](figures_2026_12_29/resencm_250_errors.png)

**Largest missed tumours:** 964068 (54 mL; the model marks parts of it but prefers a region 40 mm away), 311899 (20 mL), 579683 (17 mL), 171294 (16 mL), 238769 (12 mL). 311899, 171294 and 238769 were also missed at 50 epochs and are worth a radiologist's look.

## 5. Healthy exams

| | Median probability | At 0.5 or more | Non-empty masks |
|---|---|---|---|
| Fold 0, 50 → 250 epochs | 0.979 → 0.386 | 85 → 43 of 92 | 90 → 68 |
| Fold 1, 50 → 250 epochs | 0.966 → 0.975 | 81 → 70 of 92 | 89 → 85 |

This is the difference between the folds: fold 0 learned to reject many healthy exams, fold 1 mostly did not. Of the 12 highest false alarms, 10 are in fold 1. Among the 30 highest, 14 are the same exams as at 50 epochs.

## 6. Shortcut check

| Sign | Result | Reading |
|---|---|---|
| Plain AUROC among exams with similar `neg_pct` (3 to 10 groups; all exams 0.844) | 0.816 to 0.837 | Reassuring: a small drop |
| Probability against `neg_pct` within each class | Correlation 0.06 and −0.05 | Reassuring |
| Fold 0: fall in healthy probabilities by `neg_pct` quarter | All fall: to 0.71 in the lowest, about 0.3 in the others | Mostly reassuring |
| Missed cancers against healthy exams, AUROC | 0.618 [0.527, 0.703], was 0.466 | Warning sign, partly explained below |
| Probability against image noise within cancers | Correlation 0.29 (p < 0.001) | Unexplained, seen before |

Near misses explain most of the fourth row. The 12 missed cancers marked within 10 mm score well above healthy exams (0.80 [0.67, 0.90]). The 26 with no signal in the tumour and no mark nearby do not (0.54 [0.44, 0.64]).

`neg_pct` is only a stand-in for the hospital. E1 or the source of each exam is needed to settle the question.

## 7. Mask and probability settings

| Setting | Localization-aware AUROC | Dice | Located |
|---|---|---|---|
| Default (threshold 0.5, one region) | 0.667 | 0.466 | 100 |
| Threshold 0.3 | +0.000 | +0.004 [0.002, 0.007] | 100 |
| Threshold 0.1 | +0.014 [0.000, 0.033] | +0.010 [0.004, 0.017] | 103 |
| All regions | +0.007 [0.000, 0.018] | −0.007 [−0.014, −0.001] | 101 |
| Exam score: top 1 mL | +0.004 [−0.002, 0.011] | 0 | 100 |

A lower threshold gives a small gain. At 0.1 the AUROC gain comes from fold 0 alone, and at 50 epochs 0.1 slightly lowered AUROC. 0.3 raised Dice in both runs without lowering AUROC, so it is the safer choice for now. Fix the final value on the finalists.

## 8. What this changes

| # | Next step | Why | Main risk |
|---|---|---|---|
| 1 | **E1: shortcut test** on both folds, under 1 hour | Fold 0's late jump; decides whether AUROC can guide the other choices | None |
| 2 | **E5: fine-tune public weights** | 34 of 40 missed tumours give no signal, and Dice has levelled off: the model needs better features, not only more epochs | Memory; no weights trained on PANTHER |
| 3 | **E4: pancreas as second label** | 18 of 37 wrong marks are over 30 mm from the tumour | Pancreas masks must come from one source for all exams |
| 4 | **E3: random intensity changes**, or E2 | Bright tumours missed; growing overfitting; possible shortcut | May remove useful contrast |

1000 epochs of the same model is not a good next step: it costs four times as much, and Dice has nearly levelled off. Keep it for the finalists.

## 9. Limits

- Two of three folds: 140 of the 211 cancers. Differences of less than about 0.05 in either ranked metric are hard to detect.
- Each fold was trained once, and the intervals do not cover the randomness of training.
- Many comparisons were made without correction. Treat isolated p-values near 0.01 as hints.
- Choosing a setting from section 7 on these same exams is slightly optimistic.
