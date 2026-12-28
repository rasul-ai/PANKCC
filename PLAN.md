# Plan to win PANKCC

27 December 2026. Evidence for each choice is in [docs/LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md); facts about the data are in the [data report](eda/PANKCC_data_report.docx).

## 1. Recommendation

1. **Baseline: nnU-Net ResEnc-M, 3 folds.** Ready to run. It fits the GPU and is the reference for everything else.
2. **Then spend the time on pretraining, anatomy and robustness to hospital differences, before trying many architectures.** On the closest public benchmark, changing the architecture gave about 3 Dice points; a lower fine-tuning learning rate alone gave 5.
3. **Compare at most two architecture families**: ResEnc U-Net and MedNeXt. Transformers and Mamba models have not beaten them at this data size.
4. **Finish with an ensemble** of two or three models that make different mistakes.
5. **Trust cross-validation, not the leaderboard.** With 50 public exams, an AUROC of 0.80 is uncertain by ± 0.12.

What to expect: published tumour Dice on comparable MRI is about 50 for a plain nnU-Net and 58 to 66 with pretraining. Our training set also has negatives and another hospital, so our numbers may differ.

## 2. What wins this challenge

The final rank is the mean of two ranks: localization-aware AUROC and Dice on positive exams.

- **A missed tumour costs twice**: Dice 0, and its probability is set to 0. Finding every tumour roughly (Dice of at least 0.1) comes first, precise borders second.
- **Small tumours decide.** 61 of 211 are under 4.2 mL, and one slice of error costs about a third of their Dice.
- **The test set comes from one hospital (ICM).** 187 of our 486 training exams come from two others, each with one class only. A model can score well in cross-validation by recognizing the hospital, and then lose that advantage on the test set.

## 3. Rules for a fair comparison

1. Every model uses [splits/splits_3fold.json](splits/splits_3fold.json): 162 exams per fold, balanced by class, tumour size and the share of below-zero voxels.
2. Results are out-of-fold, from the **final** checkpoint. Picking the best epoch on the validation fold inflates the score.
3. `pankcc compare` gives the difference to the baseline with a 95% interval:
   - the interval excludes 0 on one metric and the other is not worse: **adopt**;
   - the interval contains 0: **keep the simpler model**, or use the new one only in the ensemble;
   - better on one metric and worse on the other: decide by the expected rank, usually by ensembling.
4. Screen on 250 epochs. Only the finalists get longer training.
5. The more variants we test, the more likely one wins by luck. Keep the list below short, and write down every run, including failures.
6. Never use weights trained on PANTHER: 92 of our positives come from there, so cross-validation would be invalid.

## 4. Experiments

Times are for this machine (RTX 5060 Ti, 16 GB), estimated from a benchmark at the challenge image size: 104 s per epoch and 8.3 GB for ResEnc-M, 209 s and 14.5 GB for the large-patch version.

| # | Experiment | Why | 3-fold time | Status |
|---|---|---|---|---|
| E0 | **ResEnc-M baseline**, 250 epochs | Reference | 1 day | Ready |
| E1 | **Shortcut test on E0**: hide the tumour area and check that the probability drops; score within exams that have similar below-zero voxel shares | Tells us whether to believe any AUROC | Under 1 hour | Ready: `pankcc shortcut` |
| E2 | Heavy augmentation (DA5) | Weakens hospital cues | 1 day | Ready |
| E3 | Random non-linear intensity augmentation (GIN) | +9 Dice points on unseen domains in one study | 1 day | To write |
| E4 | **Pancreas as a second label**, from a public model such as MRSegmentator | AUROC 0.87 → 0.91 in one CT study | 1 day | To write |
| E5 | **Fine-tune from public weights** (MultiTalentV2, then PanDx or OpenMind), learning rate 1e-3 | Largest gain in PANTHER | 1 to 2 days each | Ready for MultiTalentV2 and OpenMind; PanDx to write |
| E6 | Cross-entropy only | Used by the PANORAMA winner; may cost Dice | 1 day | Ready |
| E7 | Large patch (80 × 160 × 256) | Sees almost the whole image at once | 2 days | Plan command below |
| E8 | Finer slices (1.25 to 1.5 mm) | +7 Dice points in PANTHER, together with a larger patch | About 2 days | To test |
| E9 | MedNeXt | Second architecture for comparison and ensemble | 3 days or more, not measured | To write |
| E10 | Swin UNETR or Primus | Only if a transformer row is wanted for the paper | 2 days, not measured | Optional |

Order: E0 and E1 first. Then E5 and E4, which have the best evidence. Then E2 or E3, depending on E1. The rest as time allows. Combine only what helped on its own.

Notes:

- **E4: use the same source of pancreas masks for all exams.** Expert masks exist only for PANTHER, where every exam is positive. Mixing sources would create a new shortcut. Look at 20 masks before training.
- **E5: the published ResEnc-L checkpoints fit our network almost unchanged** (checked 28 December): same layers and channels, only 6 kernels differ in slice depth. No larger network or patch is needed, so E5 differs from E0 only in the starting weights and the learning rate. If E5 wins, `PANKCCTrainerLowLR_250epochs` tells which of the two helped.
- E7: `nnUNetv2_plan_experiment -d 501 -pl nnUNetPlannerResEncL -gpu_memory_target 15 -overwrite_plans_name nnUNetResEncUNetPlans_15G` (with the nnU-Net variables set), then `pankcc train --plans nnUNetResEncUNetPlans_15G`.

After E0, also compare the cheap options that need no training, using `pankcc evaluate`: exam score (`--score peak`, `top_ml`, `mean`), threshold, and one or all components. Choose once, on all three folds together, then keep it fixed.

## 5. Schedule

| Date | Goal |
|---|---|
| Now | Copy the data, run E0. Send the questions in section 7 |
| 8 January | Public test set opens. Submit E0 to test the whole chain |
| 8 to 24 January | E1 to E6, one model per day |
| 25 January to 8 February | Custom model, built on what worked; long training of the finalists |
| 9 February | Private test set opens. Predict all 160 exams the same day |
| By 15 February | Final ensemble submitted, a week before the deadline |
| 22 February | Submissions close |
| 26 February | Method description and ISBI paper due |

E0 to E9 add up to about 16 to 20 GPU days of the 57 available, which leaves room for the custom model. A final ResEnc-M model with 1000 epochs takes about 4 days for three folds.

## 6. Custom model: first ideas to discuss

Decide after E0 to E5, because their errors show what is missing. Candidates, most promising first:

1. **Two stages**: find the pancreas, then segment the tumour in a finer crop.
2. **Tumour, pancreas and duct predicted together**. A widened duct is an indirect sign of PDAC on CT; it needs duct labels.
3. **An exam-level head on the tumour region**, trained with the segmentation, to rank exams better. The risk is learning the hospital, so it must pass the shortcut test.
4. **A loss that treats a missed tumour as the main error**, matching the 0.1 Dice rule.

## 7. Questions for the organizers

1. Which source does each training exam come from? This matters most: we could then report ICM-only results.
2. May we use the original PANTHER files (pancreas masks, unlabelled scans)? Access on Zenodo is now on request, and external data must be accessible to all teams.
3. Will `check_submission.py` be updated from 150 to 160 exams? Our tool already handles both.
4. Is the tumour in 369878_MRI cut off?

## 8. Risks

| Risk | Response |
|---|---|
| Model recognizes the hospital instead of the tumour | Below-zero voxels are set to 0 (done); E1; E2 or E3 |
| Overfitting to the public leaderboard | Choose by cross-validation only |
| Disk: `/home` has about 40 GB free (27 December), each model needs about 4 GB | Put `PANKCC_WORK` on the root partition, which has 370 GB free |
| Power cut or crash | Checkpoint every epoch; same command resumes. It writes 0.6 TB per 250-epoch model; set `PANKCC_SAVE_EVERY=5` to reduce it |
| Processor held at 400 to 800 MHz at times, seen on 27 December. A compile step that takes about a minute took over 4 | Check `grep MHz /proc/cpuinfo` during training before trusting the time estimates; find the cause in the BIOS or cooling and power setup |
| One GPU for every experiment | Keep to the order in section 4 |
