# Task: analyse the 50-epoch baseline

Instructions for Claude (or a person) working from this repository, without the images, the models or a GPU.
Read this file, do the analysis, and write the result to `docs/ANALYSIS_resencm_50.md`.

## Goal

1. Compare the three folds.
2. Find the weaknesses of the model and of the dataset.
3. Propose ranked solutions, with the evidence, the expected effect and the training time.

## Background

- **Challenge:** PANKCC (ISBI 2027). For each arterial-phase T1 MRI exam, predict a tumour mask and a probability of pancreatic cancer.
- **Ranking:** mean of two ranks: localization-aware AUROC (the probability of a positive exam counts as 0 if its mask has Dice < 0.1) and mean Dice on positive exams.
- **Data:** 486 exams, 211 positive and 275 negative, 256 × 208 × 72 voxels at 1.25 × 1.25 × 3 mm.
- **Known danger:** 187 training exams come from two public sets, PANTHER (all positive) and the Duke Liver Dataset (all negative). The test exams all come from a third hospital, ICM. The source of each exam is not given. The share of below-zero voxels alone separates the classes with AUROC 0.94. The pipeline sets those voxels to 0, but other traces of the source may remain.
- **Model:** nnU-Net ResEnc-M, patch 56 × 160 × 192, batch 2, 50 epochs, 3-fold cross-validation. This is a short first run, not the final baseline (250 epochs).
- **From probability map to answer:** voxels ≥ 0.5 are tumour and the strongest region is kept. If none reaches 0.5 but the peak is ≥ 0.05, the region around the peak is kept. The exam probability is the peak inside the kept mask.

## Files

| File | Content |
|---|---|
| `experiments/resencm_50/summary.json` | Official metrics: overall (`all`), `per_fold`, and Dice by tumour size |
| `experiments/resencm_50/cases.csv` | One row per exam, scored by the model that did not train on it |
| `experiments/resencm_50/training_log_fold_*.csv` | One row per epoch |
| `experiments/resencm_50/postprocessing_sweep.csv` | Scores with other mask and probability settings, if present |
| `eda/out/cases.csv`, `eda/out/deep.csv` | Image and tumour properties per exam. Join on `case` |
| `splits/splits_3fold.json` | The fixed folds |
| `eda/PANKCC_data_report.docx`, `PLAN.md`, `docs/LITERATURE_REVIEW.md` | Data report, planned experiments, evidence |

Columns of `experiments/.../cases.csv`: `case`, `fold`, `label` (1 = cancer), `probability`, `dice`, `nsd`, `hd95_mm`, `reference_ml` (true tumour volume), `predicted_ml` (predicted volume). `dice`, `nsd`, `hd95_mm` and `reference_ml` are empty for negatives.

Useful EDA columns: `neg_pct` and `zero_pct` (share of below-zero and zero voxels), `pad_bottom` and `pad_top` (empty slices), `body_w_mm`, `noise`, `ml`, `ncomp` (tumour parts), `cnr`, `contrast`, `sep_auc` (how well intensity separates tumour from surroundings), `touch_border`, `cx`, `cy`, `cz` (tumour position). Their exact definitions are in `eda/01_scan.py` and `eda/06_deep_scan.py`; read them before interpreting a column.

Two starting points from the first scoring, to examine and not to take as conclusions: 262 of 275 negative exams get a non-empty mask, and keeping every region instead of only the strongest (`single = False` in the sweep) raises the localization-aware AUROC but slightly lowers Dice. The exam metrics inside the training logs differ from `summary.json`; use `summary.json`.

## Steps

**Setup.** `pip install pandas numpy scipy scikit-learn matplotlib`. Check first: 486 rows, 211 positive, 162 per fold, no duplicate `case`, and that your own overall scores match `summary.json`. Stop and report if they do not.

**1. Folds.** Table of the official metrics per fold with 95% bootstrap intervals (resample positives and negatives separately, at least 2000 times). Say whether the differences are larger than chance. Compare the tumour sizes and image properties of the folds.

**2. Training.** From the logs: had Dice and loss levelled off by epoch 50? Is there overfitting (training against validation)? Remember that the learning rate falls to almost 0 at the last epoch, so a flat end does not prove the model has converged. Patch metrics are not comparable with exam metrics.

**3. Errors on positive exams.** Put each in one group: nothing predicted, wrong place (Dice < 0.1), poor outline (0.1 to 0.5), good (≥ 0.5). Relate the groups to tumour volume, contrast, position, number of parts and border contact. Check for systematic over- or under-segmentation. Report how much each metric loses to each group.

**4. Errors on negative exams.** Distribution of `probability`, number of non-empty masks, and the 15 highest false alarms with their properties.

**5. Shortcut check.** Does `probability` follow `neg_pct`, `zero_pct` or padding **within** positives and **within** negatives? Report the plain AUROC within exams of similar `neg_pct`. If it falls clearly, the overall AUROC is too optimistic for the test hospital. This can show a warning sign, not prove the cause.

**6. Possible data problems.** List exams worth a radiologist's look: confident false alarms, missed large tumours, tumours cut off at the image border. Do not call a label wrong; the numbers cannot show that.

**7. Solutions.** Match each weakness to an experiment in `PLAN.md` (E0 to E10) or propose a new one. Rank by expected effect on the two ranking metrics per GPU day. For each give: the weakness it addresses, the evidence (this analysis or a reference in `docs/LITERATURE_REVIEW.md`), the training time and the main risk. Separate what longer training may fix from what it probably will not.

GPU times for three folds on the training machine (RTX 5060 Ti): 50 epochs about 5.5 hours, 250 epochs about 1 day, 1000 epochs about 4 days.

## Rules

- Report numbers you computed. Mark guesses as guesses. Give sample sizes, because groups are small.
- Many comparisons are made here, so some will look significant by chance. Say so.
- Do not use image properties such as `neg_pct` as model inputs: the challenge forbids metadata and acquisition features.
- Do not change `splits/splits_3fold.json`.
- Do not suggest weights trained on PANTHER: some of our positives come from it, so cross-validation would be invalid.
- Do not try to identify patients, and do not add patient images to the repository.
- Do not start building the custom model. It is to be discussed first.
- Show the report to the user before committing or pushing it: the repository may be public.

## Output

`docs/ANALYSIS_resencm_50.md`, at most about 3 pages: main findings first, then the tables, then the ranked solutions with a recommended next training run. Save figures to `docs/figures/` and the script to `eda/09_analysis_resencm_50.py`. Finish with a short summary in the chat, in plain language.
