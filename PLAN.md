# Plan to win PANKCC

Updated 29 December 2026, after the 250-epoch baseline ([analysis](docs/ANALYSIS_resencm_250_2026-12-29.md)). Evidence for each choice is in [docs/LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md); facts about the data are in the [data report](eda/PANKCC_data_report.docx).

## 1. Recommendation

1. **Baseline: nnU-Net ResEnc-M, 250 epochs, folds 0 and 1. Done.** Localization-aware AUROC 0.667, Dice 0.466. It is the reference for everything else.
2. **Then spend the time on pretraining, anatomy and robustness to hospital differences, before trying many architectures.** On the closest public benchmark, changing the architecture gave about 3 Dice points; a lower fine-tuning learning rate alone gave 5.
3. **Compare at most two architecture families**: ResEnc U-Net and MedNeXt. Transformers and Mamba models have not beaten them at this data size.
4. **Finish with an ensemble** of two or three models that make different mistakes.
5. **Trust cross-validation, not the leaderboard.** With 50 public exams, an AUROC of 0.80 is uncertain by ± 0.12.

What to expect: published tumour Dice on comparable MRI is about 50 for a plain nnU-Net and 58 to 66 with pretraining. Our training set also has negatives and another hospital, so our numbers may differ.

## 2. What wins this challenge

The final rank is the mean of two ranks: localization-aware AUROC and Dice on positive exams.

- **A missed tumour costs twice**: Dice 0, and it ranks below every healthy exam, also those submitted as exactly 0 (rule of 28 December). Finding every tumour roughly (Dice of at least 0.1) comes first, precise borders second.
- **The localization rate is the ceiling of the localization-aware AUROC**: 0.71 for the baseline, even with perfect ranking.
- **Small tumours decide.** 61 of 211 are under 4.2 mL, and one slice of error costs about a third of their Dice.
- **The test set comes from one hospital (ICM).** 187 of our 486 training exams come from two others, each with one class only. A model can score well in cross-validation by recognizing the hospital, and then lose that advantage on the test set.

### What the baseline showed

| Finding | Consequence |
|---|---|
| 40 of 140 tumours are missed, and 34 of them give no signal at all | Better features come first (E5, E4). Mask settings cannot fix this |
| Dice nearly levelled off by epoch 200 | No 1000-epoch run before the finalists |
| Plain AUROC 0.90 in fold 0 and 0.75 in fold 1, with a late jump in fold 0 | E1 found no clear sign of a shortcut, but could not exclude one. Ask the organizers for the source of each exam |
| Keeping all regions no longer helps (+0.007 AUROC, −0.007 Dice) | Keep one region |

## 3. Rules for a fair comparison

1. Every model uses [splits/splits_3fold.json](splits/splits_3fold.json): 162 exams per fold, balanced by class, tumour size and the share of below-zero voxels. **Screening uses folds 0 and 1 only**, which saves a third of the time. Fold 2 is trained for the finalists only, so it also checks the choice on exams that were not used to make it.
2. Results are out-of-fold, from the **final** checkpoint. Picking the best epoch on the validation fold inflates the score.
3. `pankcc compare` gives the difference to the baseline with a 95% interval. With two folds, differences under about 0.05 are hard to detect. Name the runs to compare: `resencm_50` has three folds and cannot be mixed with two-fold runs.
   - the interval excludes 0 on one metric and the other is not worse: **adopt**;
   - the interval contains 0: **keep the simpler model**, or use the new one only in the ensemble;
   - better on one metric and worse on the other: decide by the expected rank, usually by ensembling.
4. Screen on 250 epochs. Only the finalists get longer training.
5. The more variants we test, the more likely one wins by luck. Keep the list below short, and write down every run, including failures.
6. Never use weights trained on PANTHER: 92 of our positives come from there, so cross-validation would be invalid.

## 4. Experiments

Times are for two folds on the RTX 5060 Ti (16 GB). ResEnc-M is measured: 111 s per epoch, 8 hours per fold of 250 epochs. The others are estimates. The Tesla T4 needs 14.5 hours per ResEnc-M fold; with one fold on each machine, a run takes about 15 hours.

| # | Experiment | Why | 2-fold time | Status |
|---|---|---|---|---|
| E0 | **ResEnc-M baseline**, 250 epochs | Reference | 16 hours | **Done** (folds 0 and 1) |
| E1 | **Shortcut test on E0**: hide the tumour area and check that the probability drops; score within exams that have similar below-zero voxel shares | Tells us whether to believe any AUROC | Under 1 hour | **Done, inconclusive** (see note) |
| E2 | Heavy augmentation (DA5) | Weakens hospital cues | 16 hours | Ready |
| E3 | Random non-linear intensity augmentation (GIN) | +9 Dice points on unseen domains in one study; bright tumours are missed more often | 16 hours | To write |
| E4 | **Pancreas as a second label**, from a public model such as MRSegmentator | AUROC 0.87 → 0.91 in one CT study; half of the wrong marks are over 30 mm from the tumour | 16 hours | To write |
| E5 | **Fine-tune from public weights** (MultiTalentV2, then PanDx or OpenMind), learning rate 1e-3 | Largest gain in PANTHER; most missed tumours give no signal | 16 to 32 hours each | **Next training run**. Ready for MultiTalentV2 and OpenMind; PanDx to write |
| E6 | Cross-entropy only | Used by the PANORAMA winner; may cost Dice | 16 hours | Ready |
| E7 | Large patch (80 × 160 × 256) | Sees almost the whole image at once | 1.3 days | Plan command below |
| E8 | Finer slices (1.25 to 1.5 mm) | +7 Dice points in PANTHER, together with a larger patch | About 1.3 days | To test |
| E9 | MedNeXt | Second architecture for comparison and ensemble | 2 days or more, not measured | To write |
| E10 | Swin UNETR or Primus | Only if a transformer row is wanted for the paper | 1.3 days, not measured | Optional |

Order: E5 now, then E4, which have the best evidence and address the missed tumours. Then E3 or E2, moved ahead of E4 if the source of the exams reveals a shortcut. The rest as time allows. Combine only what helped on its own.

Notes:

- **E1 on the baseline (folds 0 and 1).** Without the tumour area, cancers do not score higher than healthy exams: AUROC 0.35 [0.29, 0.41], and 0.59 [0.49, 0.68] for exams with a missed tumour, which is borderline. Hiding the tumours gave 0.69, but this number is not usable: the model takes the filling itself for a tumour (marked holes in healthy exams rose from 10% to 34%).
- **E4: use the same source of pancreas masks for all exams.** Expert masks exist only for PANTHER, where every exam is positive. Mixing sources would create a new shortcut. Look at 20 masks before training.
- **E5: the published ResEnc-L checkpoints fit our network almost unchanged** (checked 28 December): same layers and channels, only 6 kernels differ in slice depth. No larger network or patch is needed, so E5 differs from E0 only in the starting weights and the learning rate. If E5 wins, `PANKCCTrainerLowLR_250epochs` tells which of the two helped.
- E7: `nnUNetv2_plan_experiment -d 501 -pl nnUNetPlannerResEncL -gpu_memory_target 15 -overwrite_plans_name nnUNetResEncUNetPlans_15G` (with the nnU-Net variables set), then `pankcc train --plans nnUNetResEncUNetPlans_15G`.

**Run each experiment** with `pankcc train --folds 0 1 --trainer ...`, then `pankcc evaluate --name ...` and `pankcc compare resencm_250 <name> --reference resencm_250`.

**Mask settings.** Ten were compared on the baseline. Use `--threshold 0.3` for submissions for now: it raised Dice slightly in both the 50-epoch and the 250-epoch run (+0.006 and +0.004) without lowering AUROC. Compare models with the default settings, and fix the final values once, on the finalists.

## 5. Schedule

| Date | Goal |
|---|---|
| Done, 29 December | E0 on folds 0 and 1, and its analysis |
| Now to 7 January | E1 done. Run E5. Send the questions in section 7 |
| By 8 January | Copy the new `metrics.py` and `check_submission.py` of the starter kit into the repository and run the tests |
| 8 January | Public test set opens. Submit E0 to test the whole chain (`pankcc predict --folds 0 1`) |
| 8 to 24 January | E4, E3 or E2, E6; second E5 checkpoint |
| 25 January to 8 February | Custom model, built on what worked; long training of the finalists, with fold 2 |
| 9 February | Private test set opens. Predict all 160 exams the same day |
| By 15 February | Final ensemble submitted, a week before the deadline |
| 22 February | Submissions close |
| 26 February | Method description and ISBI paper due |

E2 to E9 add up to roughly 9 to 11 GPU days with two folds, of the 55 left until 22 February. A final ResEnc-M model with 1000 epochs takes about 4 days for three folds.

## 6. Custom model: first ideas to discuss

Decide after E4 and E5, because their errors show what is missing. Candidates, most promising first:

1. **Two stages**: find the pancreas, then segment the tumour in a finer crop.
2. **Tumour, pancreas and duct predicted together**. A widened duct is an indirect sign of PDAC on CT; it needs duct labels.
3. **An exam-level head on the tumour region**, trained with the segmentation, to rank exams better. The risk is learning the hospital, so it must pass the shortcut test.
4. **A loss that treats a missed tumour as the main error**, matching the 0.1 Dice rule.

## 7. Questions for the organizers

1. Which source does each training exam come from? This matters most: we could then report ICM-only results.
2. May we use the original PANTHER files (pancreas masks, unlabelled scans)? Access on Zenodo is now on request, and external data must be accessible to all teams.
3. ~~Will `check_submission.py` be updated from 150 to 160 exams?~~ Answered on 28 December: yes, before 8 January. Our tool already handles both.
4. Is the tumour in 369878_MRI cut off?

## 8. Risks

| Risk | Response |
|---|---|
| Model recognizes the hospital instead of the tumour | Below-zero voxels are set to 0 (done); E1; E2 or E3 |
| Choosing by luck: only two folds, and they disagree on AUROC | Adopt only when the interval excludes 0; confirm the finalists on fold 2 |
| Overfitting to the public leaderboard | Choose by cross-validation only |
| Disk: `/home` has about 40 GB free (27 December), each model needs about 4 GB | Put `PANKCC_WORK` on the root partition, which has 370 GB free |
| Power cut or crash | Checkpoint every epoch; same command resumes. It writes 0.6 TB per 250-epoch model; set `PANKCC_SAVE_EVERY=5` to reduce it |
| Processor held at 400 to 800 MHz at times, seen on 27 December. A compile step that takes about a minute took over 4 | Check `grep MHz /proc/cpuinfo` during training before trusting the time estimates; find the cause in the BIOS or cooling and power setup |
| One GPU for every experiment | Keep to the order in section 4 |
