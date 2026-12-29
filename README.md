# PANKCC: pancreatic cancer detection and segmentation on MRI

Training, validation and submission pipeline for the [PANKCC challenge](https://pankcc.pinkcc.com/challenge/description) (IEEE ISBI 2027). For each arterial-phase T1 MRI exam it predicts a cancer probability and a 3D tumour mask.

The baseline is [nnU-Net 2.9.2](https://github.com/MIC-DKFZ/nnUNet) with the ResEnc-M preset and 3-fold cross-validation. Any other model can be scored and compared with the same tools.

- [PLAN.md](PLAN.md): experiments, model selection, schedule
- [docs/LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md): the evidence behind the plan
- [eda/PANKCC_data_report.docx](eda/PANKCC_data_report.docx): analysis of the training data

## Setup

Needs Linux, Python 3.11 or newer and an NVIDIA GPU with at least 10 GB of memory. Tested on an RTX 5060 Ti (16 GB), driver 580, Python 3.12.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
source .venv/bin/activate
```

Copy the released training set to `dataset/training_ds/`, so that `dataset/training_ds/dataset.json` exists. It is ignored by git: the challenge forbids redistribution.

| Variable | Default | Meaning |
|---|---|---|
| `PANKCC_DATA` | `dataset/training_ds` | Released training set |
| `PANKCC_WORK` | `work` | Converted data, checkpoints, predictions. Allow about 4 GB per 3-fold model |
| `PANKCC_SAVE_EVERY` | 1 | Epochs between checkpoints. Each one writes 0.8 GB |
| `PANKCC_CASE_EVAL_EVERY` | 50 | Epochs between exam-level validations (about 2.5 minutes each). 0 = never |

## Train the baseline

```bash
pankcc convert       # nnU-Net format, empty masks for negatives, below-zero voxels set to 0
pankcc preprocess    # plan, preprocess, install the fixed 3-fold split
pankcc train --trainer PANKCCTrainer_250epochs       # folds 0, 1, 2 one after the other
pankcc evaluate --name resencm_250 --trainer PANKCCTrainer_250epochs
```

Use `--folds 0` for one fold and `pankcc status` to see progress.

**Resuming.** Run the same `pankcc train` command again. It continues from the last finished epoch, or skips folds that are done. After a crash or power cut you lose at most the epoch in progress. Weights, optimizer, learning rate and logs are restored; the random order of patches is not, so a resumed run is not bit-identical to an uninterrupted one. `--fresh` starts over and renames the old run instead of deleting it.

### Start, watch and stop a training

Run it inside `tmux`, so that it continues when you close VS Code or lose the connection.

```bash
# start
tmux new -s train
cd /home/admin_noeticx/projects/PANKCC && source .venv/bin/activate
pankcc train --trainer PANKCCTrainer_50epochs
```

| To | Do this |
|---|---|
| Leave it running in the background | Press `Ctrl+B`, then `D` |
| Open it again | `tmux attach -t train` |
| List the sessions | `tmux ls` |
| See the progress from another terminal | `pankcc status` |
| Stop the training | Open it, press `Ctrl+C` and wait for the prompt |
| Resume | Run the same `pankcc train` command again |
| Close the session after stopping | Type `exit` |

Only one training should run at a time. If `tmux new` reports `duplicate session: train`, the session already exists: open it with `tmux attach -t train`.

### Choose the number of epochs

| Epochs | Command | Time for 3 folds (estimate, RTX 5060 Ti) |
|---|---|---|
| 40 | `PANKCC_CASE_EVAL_EVERY=20 pankcc train --trainer PANKCCTrainer_40epochs` | 4 hours |
| 50 | `pankcc train --trainer PANKCCTrainer_50epochs` | 5 hours |
| 100 | `pankcc train --trainer PANKCCTrainer_100epochs` | 10 hours |
| 250 | `pankcc train --trainer PANKCCTrainer_250epochs` | 1 day |
| 1000 | `pankcc train` (default trainer `PANKCCTrainer`) | 4 days |

- Use 40 or 50 for a first look, 250 to compare models and 1000 for the final candidates. Only compare models trained for the same number of epochs.
- Each version is a separate training in its own folder. A longer run cannot continue from a shorter one.
- Exam-level metrics are computed every 50 epochs, so the 40-epoch run needs `PANKCC_CASE_EVAL_EVERY=20` to show them in the log. Set it again when you resume.
- Pass the same `--trainer` to `evaluate` and `predict`; they also default to the 1000-epoch trainer.

### Saved models

Each fold keeps two checkpoints, which are overwritten: `checkpoint_latest` (last finished epoch, used to resume) and `checkpoint_best` (best smoothed validation patch Dice). At the end, `checkpoint_final` replaces `checkpoint_latest`. `pankcc evaluate` scores the final model. Add `--val-best` to `train` to also create validation predictions with the best one; finished folds are not trained again.

### Other trainers

| Trainer | Difference |
|---|---|
| `PANKCCTrainerCE_250epochs` | 250 epochs, cross-entropy without Dice loss |
| `PANKCCTrainerDA5_250epochs` | 250 epochs, heavy augmentation |
| `PANKCCTrainerSmoke` | 4 short epochs to test the installation |

### Fine-tune public weights (E5)

```bash
pankcc weights multitalent                                   # once: download, verify, convert (0.8 GB download, 0.4 GB kept)
pankcc train --trainer PANKCCTrainerMultiTalent_250epochs
pankcc evaluate --name multitalent_250 --trainer PANKCCTrainerMultiTalent_250epochs
pankcc compare --reference resencm_250
```

| Trainer | Starts from |
|---|---|
| `PANKCCTrainerMultiTalent_250epochs` | `pankcc weights multitalent`: MultiTalentV2, supervised on CT, MRI and PET |
| `PANKCCTrainerOpenMind_250epochs` | `pankcc weights openmind`: OpenMind MAE, self-supervised on head MRI |
| `PANKCCTrainerLowLR_250epochs` | Random weights. Control: shows how much comes from the learning rate alone |

All three use a learning rate of 1e-3 instead of 1e-2; network, patch, batch and augmentation are those of the baseline, so memory and time are the same. The public networks have the same layers as ours. Three convolutions and one more in the decoder span 3 slices there and 1 here, and are summed over the slices; two upsampling layers are averaged. Both sources are CC BY 4.0: cite them. The weights are stored in `work/pretrained/`; each machine needs its own copy.

## What is logged

`training_log.csv` in each fold folder gets one row per epoch. `pankcc evaluate` copies it to `experiments/<name>/`.

| Columns | Meaning |
|---|---|
| `train_loss`, `val_loss`, `lr`, `grad_norm_median` | Optimization |
| `train_dice_patch`, `val_dice_patch`, `val_dice_patch_ema` | Tumour Dice pooled over the image patches of the epoch |
| `train_auroc_patch`, `val_auroc_patch` | How well the highest tumour probability separates patches with and without tumour |
| `val_case_localized_auroc`, `val_case_dice`, `val_case_aggregated`, `val_case_auroc`, `val_case_localization_rate` | Official metrics on whole validation exams. Filled every 50 epochs |
| `epoch_seconds`, `case_eval_seconds`, `gpu_peak_gb`, `is_best_ema`, `*_positive_patches`, `finished_at` | Bookkeeping |

**Patch values are for watching convergence only.** nnU-Net trains on random patches, half of them centred on a tumour when the exam has one, so these values are not comparable with challenge scores. For results, use `pankcc evaluate`.

## Evaluate and compare

`pankcc evaluate` scores the out-of-fold predictions with the organizers' own `metrics.py` and writes `cases.csv` (one row per exam) and `summary.json` (overall, per fold, by tumour size) to `experiments/<name>/`.

```bash
pankcc compare --reference resencm_250
```

ranks all evaluated models by the challenge rule (mean of the two ranks) and gives the difference to the reference with a 95% paired bootstrap interval. An interval that contains 0 means the data cannot tell the two models apart.

### Shortcut test (E1)

```bash
pankcc shortcut --name resencm_250 --trainer PANKCCTrainer_250epochs --folds 0 1
```

Checks whether the model reacts to something besides the tumour, such as the hospital. Needs finished folds, `imagesTr/` and `labelsTr/`, and about 40 minutes of GPU time for two folds. If it stops, the same command continues; predictions that exist are used again.

1. **Without the tumour area (main check).** Takes the original predictions, removes every region that touches the tumour, and compares what is left with negative exams treated the same way. No image is changed.
2. **Tumour hidden.** Fills the tumour with tissue from the same exam and predicts again. Only valid if the model does not take the filling itself for a tumour.

Results go to `experiments/<name>/shortcut.json` and `shortcut_cases.csv`:

| Entry | How to read it |
|---|---|
| `auroc_outside_tumour` | Interval above 0.5: positive exams score higher even away from the tumour, a warning sign. Low values are normal, because a model that found the tumour marks little elsewhere |
| `auroc_outside_tumour_missed_only` | The same for exams whose tumour was missed. More sensitive, but fewer exams |
| `share_of_holes_at_0.5_or_more` | How often the model marks the filled holes, before and after filling |
| `filling_usable` | `false`: filling adds more than 10 percentage points of marked holes in negative exams. Then ignore `auroc_tumour_hidden` and `auroc_change` |
| `within_similar_neg_pct` | The same AUROCs among exams with a similar share of below-zero voxels |

Neither check can exclude that the hospital changes how strongly the model marks the pancreas. Only the source of each exam can settle that.

### Add any other model

1. Train it with the folds in [splits/splits_3fold.json](splits/splits_3fold.json). Never change this file: it keeps comparisons paired.
2. For each validation exam, save the tumour probability map in the stored axis order (256 × 208 × 72):
   ```python
   from pankcc.probmaps import save_probability
   save_probability(Path("my_model/fold_0/oof") / f"{case}.npz", probability)   # e.g. 598786_MRI.npz
   ```
3. Score it: `pankcc evaluate --name my_model --pred my_model/fold_*/oof`

New nnU-Net variants only need a class in [src/pankcc/trainers/pankcc_trainers.py](src/pankcc/trainers/pankcc_trainers.py).

## Submit

```bash
pankcc predict --trainer PANKCCTrainer_250epochs --images dataset/test_public --output work/test/resencm_250
pankcc submit --maps work/test/resencm_250 --images dataset/test_public --output submissions/first.zip
```

`predict` averages the three folds. `pankcc ensemble` averages the maps of several models. `submit` runs the official check for the actual number of test images, because the starter kit still expects 150 exams in the final phase while the rules require 160.

**How a map becomes a mask and a probability** ([probmaps.py](src/pankcc/probmaps.py)): voxels at 0.5 or more are tumour and only the strongest connected region is kept. If nothing reaches 0.5 but the peak is at least 0.05, the region around the peak is kept, because an empty mask on a positive exam costs both metrics. The exam probability is the highest value inside the kept mask. The organizers ask for empty masks on negative exams and report how many are not; `--min-peak 2` turns this fallback off. Pass the same options to `evaluate` and `submit`.

## Troubleshooting

- **The first epoch is slow and the GPU is idle.** PyTorch compiles the network at the start of a run, and again at the first exam-level validation. This takes about a minute. To train without compilation, run `nnUNet_compile=f pankcc train ...`.
- **Epochs take much longer than usual.** Compare `epoch_seconds` in `training_log.csv`, then check the processor speed during training with `grep MHz /proc/cpuinfo`. Several GHz is normal. If it stays at 400 to 800 MHz, the machine is holding the processor back and the GPU waits for data.
- **`Driver/library version mismatch` or no GPU found after a system update.** The NVIDIA driver was replaced while the old one was loaded. Reboot, then run the same `pankcc train` command to resume.

## Tests

```bash
pytest           # seconds
pytest -m gpu    # about 2 minutes: full pipeline on synthetic exams, with a killed and resumed training
```

## Layout

```
src/pankcc/                    pipeline (cli.py is the entry point)
src/pankcc/trainers/           nnU-Net trainers
splits/                        fixed 3-fold split
experiments/                   scores and logs of every model
eda/                           data analysis
pinkcc-challenge-starter-kit/  official metrics and submission check
work/, dataset/, submissions/  never committed
```

## Licences

nnU-Net is Apache 2.0. The challenge data are for the challenge and non-commercial research only. Publications must cite the challenge, PANTHER and the Duke Liver Dataset.
