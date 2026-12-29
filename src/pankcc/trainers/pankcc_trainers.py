"""
nnU-Net trainers for PANKCC. nnU-Net finds them through the nnUNet_extTrainer environment variable.

What they add to the stock trainer (training itself is unchanged in PANKCCTrainer):
- training_log.csv: one row per epoch, kept consistent when a run is resumed;
- patch-level AUROC and Dice for training and validation, every epoch;
- exam-level official metrics on the whole validation fold, every PANKCC_CASE_EVAL_EVERY epochs (default 50, 0 = never);
- a full checkpoint every PANKCC_SAVE_EVERY epochs (default 1), so a stopped run loses at most the current epoch;
- after training, tumour probability maps of the validation fold (oof_final/ or oof_best/) instead of hard masks.
"""
import csv
import os
from datetime import datetime
from pathlib import Path
from time import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import autocast
from torch._dynamo import OptimizedModule

from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.run.load_pretrained_weights import load_pretrained_weights
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerDA5 import nnUNetTrainerDA5
from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainerCELoss import nnUNetTrainerCELoss
from nnunetv2.utilities.collate_outputs import collate_outputs
from nnunetv2.utilities.helpers import dummy_context

from pankcc.config import TUMOUR_LABEL, pretrained_file, starter_kit
from pankcc.evaluate import localized_scores
from pankcc.probmaps import postprocess, save_probability

COLUMNS = [
    "epoch", "finished_at", "lr", "train_loss", "val_loss",
    "train_dice_patch", "val_dice_patch", "val_dice_patch_ema", "train_auroc_patch", "val_auroc_patch",
    "train_positive_patches", "val_positive_patches", "grad_norm_median",
    "val_case_localized_auroc", "val_case_dice", "val_case_aggregated", "val_case_auroc", "val_case_localization_rate",
    "is_best_ema", "epoch_seconds", "case_eval_seconds", "gpu_peak_gb",
]


def _auroc(outputs: dict) -> float:
    has_tumour = outputs["has_tumour"].ravel().astype(int)
    if has_tumour.min() == has_tumour.max():
        return float("nan")
    return float(roc_auc_score(has_tumour, outputs["patch_prob"].ravel()))


def _dice(outputs: dict) -> float:
    tp, fp, fn = (float(outputs[k].sum()) for k in ("tumour_tp", "tumour_fp", "tumour_fn"))
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else float("nan")


class _PANKCCMixin:
    NUM_EPOCHS = 1000

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        assert not self.is_ddp, "these trainers support one GPU"
        assert not self.label_manager.has_regions and not self.label_manager.has_ignore_label
        self.num_epochs = self.NUM_EPOCHS
        self.save_every = int(os.environ.get("PANKCC_SAVE_EVERY", 1))
        self.case_eval_every = int(os.environ.get("PANKCC_CASE_EVAL_EVERY", 50))
        self.tumour_label = dataset_json["labels"][TUMOUR_LABEL]
        self.csv_file = Path(self.output_folder) / "training_log.csv"
        self.row = {}
        self.weights_tag = "final"

    # ------------------------------------------------------------------ steps (nnU-Net 2.9.2, plus tumour statistics)
    @torch.no_grad()
    def _tumour_stats(self, output, target) -> dict:
        logits = (output[0] if isinstance(output, (list, tuple)) else output).detach().float()
        seg = target[0] if isinstance(target, (list, tuple)) else target
        truth = seg[:, 0] == self.tumour_label
        pred = logits.argmax(1) == self.tumour_label
        dims = tuple(range(1, truth.ndim))
        return {"patch_prob": logits.softmax(1)[:, self.tumour_label].amax(dims), "has_tumour": truth.flatten(1).any(1).float(),
                "tumour_tp": (pred & truth).sum(dims), "tumour_fp": (pred & ~truth).sum(dims),
                "tumour_fn": (~pred & truth).sum(dims)}

    def _to_device(self, batch: dict):
        target = batch["target"]
        target = [t.to(self.device, non_blocking=True) for t in target] if isinstance(target, list) \
            else target.to(self.device, non_blocking=True)
        return batch["data"].to(self.device, non_blocking=True), target

    def _amp(self):
        return autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context()

    def train_step(self, batch: dict) -> dict:
        data, target = self._to_device(batch)
        self.optimizer.zero_grad(set_to_none=True)
        with self._amp():
            output = self.network(data)
            loss = self.loss(output, target)
        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            norm = torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        return {"loss": loss.detach(), "grad_norm": norm.detach(), **self._tumour_stats(output, target)}

    def validation_step(self, batch: dict) -> dict:
        data, target = self._to_device(batch)
        with self._amp():
            output = self.network(data)
            loss = self.loss(output, target)
        logits = output[0] if self.enable_deep_supervision else output
        seg = target[0] if self.enable_deep_supervision else target
        pred, axes = logits.argmax(1), tuple(range(logits.ndim - 1))
        tp, fp, fn = [], [], []
        for label in self.label_manager.foreground_labels:
            p, t = pred == label, seg[:, 0] == label
            tp.append((p & t).sum(axes)), fp.append((p & ~t).sum(axes)), fn.append((~p & t).sum(axes))
        return {"loss": loss.detach(), "tp_hard": torch.stack(tp), "fp_hard": torch.stack(fp),
                "fn_hard": torch.stack(fn), **self._tumour_stats(output, target)}

    # ------------------------------------------------------------------ one CSV row per epoch
    def on_epoch_start(self):
        super().on_epoch_start()
        self._epoch_started = time()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self.row = {"epoch": self.current_epoch}

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end([{"loss": o["loss"]} for o in train_outputs])
        o = collate_outputs(train_outputs)
        norms = np.asarray(o["grad_norm"], float).ravel()
        norms = norms[np.isfinite(norms)]  # the first steps of mixed precision may overflow, nnU-Net skips them
        self.row.update(train_dice_patch=_dice(o), train_auroc_patch=_auroc(o),
                        train_positive_patches=int(o["has_tumour"].sum()),
                        grad_norm_median=float(np.median(norms)) if norms.size else float("nan"))

    def on_validation_epoch_end(self, val_outputs):
        super().on_validation_epoch_end(val_outputs)
        o = collate_outputs(val_outputs)
        self.row.update(val_dice_patch=_dice(o), val_auroc_patch=_auroc(o), val_positive_patches=int(o["has_tumour"].sum()))

    def on_epoch_end(self):
        latest = lambda key: float(self.logger.get_value(key, step=-1))
        self.row["epoch_seconds"] = time() - self._epoch_started
        if self.case_eval_every and (self.current_epoch + 1) % self.case_eval_every == 0:
            started = time()
            self.row.update(self._evaluate_cases())
            self.row["case_eval_seconds"] = time() - started
        ema = latest("ema_fg_dice")
        self.row.update(finished_at=datetime.now().isoformat(timespec="seconds"), lr=latest("lrs"),
                        train_loss=latest("train_losses"), val_loss=latest("val_losses"), val_dice_patch_ema=ema,
                        is_best_ema=int(self._best_ema is None or ema > self._best_ema))
        if self.device.type == "cuda":
            self.row["gpu_peak_gb"] = torch.cuda.max_memory_reserved() / 1024 ** 3
        # Before the checkpoint: a checkpoint of epoch n guarantees rows 0..n. If the run dies in between, resuming
        # drops the extra row (see _align_csv).
        self._append_row()
        self.print_to_log_file(f"patch AUROC train {self.row['train_auroc_patch']:.4f} val {self.row['val_auroc_patch']:.4f}")
        super().on_epoch_end()

    def _append_row(self):
        new = not self.csv_file.exists()
        with open(self.csv_file, "a", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS)
            if new:
                writer.writeheader()
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in self.row.items()})
            f.flush()
            os.fsync(f.fileno())

    def _align_csv(self):
        """Drop rows of epochs that the loaded checkpoint has not finished; they are trained again."""
        if not self.csv_file.exists():
            return
        with open(self.csv_file, newline="") as f:
            rows = list(csv.DictReader(f))
        kept = [r for r in rows if r["epoch"] and int(r["epoch"]) < self.current_epoch]
        if len(kept) != len(rows):
            self.print_to_log_file(f"training_log.csv: dropped {len(rows) - len(kept)} rows after epoch {self.current_epoch - 1}")
        tmp = self.csv_file.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS)
            writer.writeheader()
            writer.writerows(kept)
        tmp.replace(self.csv_file)

    def load_checkpoint(self, checkpoint):
        super().load_checkpoint(checkpoint)
        is_best = isinstance(checkpoint, str) and Path(checkpoint).name.startswith("checkpoint_best")
        self.weights_tag = "best" if is_best else "final"

    def on_train_start(self):
        if self.current_epoch == 0 and self.csv_file.exists():
            self.csv_file.rename(self.csv_file.with_name(f"training_log_{datetime.now():%Y%m%d_%H%M%S}_old.csv"))
        elif self.current_epoch > 0:
            self._align_csv()
            self.print_to_log_file(f"Resuming at epoch {self.current_epoch} of {self.num_epochs}")
        super().on_train_start()

    def on_train_end(self):
        super().on_train_end()
        self.weights_tag = "final"

    # ------------------------------------------------------------------ whole exams
    def _predictor(self, mirroring: bool) -> nnUNetPredictor:
        network = self.network._orig_mod if isinstance(self.network, OptimizedModule) else self.network
        predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=mirroring,
                                    perform_everything_on_device=True, device=self.device, verbose=False,
                                    verbose_preprocessing=False, allow_tqdm=False)
        predictor.manual_initialization(network, self.plans_manager, self.configuration_manager, None,
                                        self.dataset_json, self.__class__.__name__, self.inference_allowed_mirroring_axes)
        return predictor

    def _validation_dataset(self):
        _, keys = self.do_split()
        return self.dataset_class(self.preprocessed_dataset_folder, keys)

    @torch.no_grad()
    def _evaluate_cases(self) -> dict:
        """Official ranked metrics on the validation fold, on the training grid and without mirroring (fast)."""
        metrics = starter_kit("metrics")
        self.set_deep_supervision_enabled(False)
        self.network.eval()
        predictor, dataset = self._predictor(mirroring=False), self._validation_dataset()
        truths, scores, dices = [], [], []
        for case in dataset.identifiers:
            data, seg, _ = dataset.load_case(case)
            logits = predictor.predict_sliding_window_return_logits(torch.from_numpy(data[:]))
            prob = logits.float().softmax(0)[self.tumour_label].cpu().numpy()
            mask, score = postprocess(prob)
            truth = np.asarray(seg[:])[0] == self.tumour_label
            truths.append(int(truth.any()))
            scores.append(score)
            dices.append(metrics.dice(mask, truth) if truth.any() else None)
        self.set_deep_supervision_enabled(self.enable_deep_supervision)
        positive = [d for d in dices if d is not None]
        if not positive or len(positive) == len(dices):
            return {}
        localized = metrics.auroc(truths, localized_scores(truths, scores, [np.nan if d is None else d for d in dices]))
        result = dict(val_case_localized_auroc=localized, val_case_dice=float(np.mean(positive)),
                      val_case_aggregated=metrics.aggregated_score(localized, float(np.mean(positive))),
                      val_case_auroc=metrics.auroc(truths, scores),
                      val_case_localization_rate=float(np.mean([d >= metrics.LOCALIZATION_DICE for d in positive])))
        self.print_to_log_file("Exam-level validation:", {k: round(v, 4) for k, v in result.items()})
        return result

    @torch.no_grad()
    def perform_actual_validation(self, save_probabilities: bool = False):
        """Out-of-fold tumour probabilities in the original image geometry, with mirroring."""
        self.set_deep_supervision_enabled(False)
        self.network.eval()
        output = Path(self.output_folder) / f"oof_{self.weights_tag}"
        predictor, dataset = self._predictor(mirroring=True), self._validation_dataset()
        for i, case in enumerate(dataset.identifiers, 1):
            data, _, _ = dataset.load_case(case)
            logits = predictor.predict_sliding_window_return_logits(torch.from_numpy(data[:])).cpu()
            _, probs = convert_predicted_logits_to_segmentation_with_correct_shape(
                logits, self.plans_manager, self.configuration_manager, self.label_manager,
                dataset.get_properties(case), return_probabilities=True)
            save_probability(output / f"{case}.npz", probs[self.tumour_label].transpose(2, 1, 0))
            if i % 25 == 0 or i == len(dataset.identifiers):
                self.print_to_log_file(f"out-of-fold prediction {i}/{len(dataset.identifiers)}")
        (output / "complete").touch()
        self.set_deep_supervision_enabled(True)
        self.print_to_log_file(f"Probability maps written to {output}. Score them with: pankcc evaluate")


# ---------------------------------------------------------------------- trainers to use with `pankcc train --trainer`
class PANKCCTrainer(_PANKCCMixin, nnUNetTrainer):
    """Baseline: stock nnU-Net training (Dice + cross-entropy, SGD, 1000 epochs)."""


class PANKCCTrainer_40epochs(PANKCCTrainer):
    """Same recipe, 40 epochs."""
    NUM_EPOCHS = 40


class PANKCCTrainer_50epochs(PANKCCTrainer):
    """Same recipe, 50 epochs: a quick first look."""
    NUM_EPOCHS = 50


class PANKCCTrainer_100epochs(PANKCCTrainer):
    """Same recipe, 100 epochs."""
    NUM_EPOCHS = 100


class PANKCCTrainer_250epochs(PANKCCTrainer):
    """Same recipe, a quarter of the time: for screening ideas."""
    NUM_EPOCHS = 250


class PANKCCTrainerCE_250epochs(_PANKCCMixin, nnUNetTrainerCELoss):
    """Cross-entropy only, as in the PANORAMA and PI-CAI detection baselines."""
    NUM_EPOCHS = 250


class PANKCCTrainerDA5_250epochs(_PANKCCMixin, nnUNetTrainerDA5):
    """Heavy augmentation, as in the best-Dice PANTHER Task 1 model of MIC-DKFZ."""
    NUM_EPOCHS = 250


class _FineTuneMixin:
    """
    E5: start from public weights with a ten times lower learning rate. Everything else is as in PANKCCTrainer.
    The weights belong to the trainer, not to a command line option: every source gets its own results folder, and a
    run cannot start from random weights by mistake.
    """
    PRETRAINED = ""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.initial_lr = 1e-3

    def on_train_start(self):
        if self.current_epoch == 0:  # a resumed run already has its own weights
            file = pretrained_file(self.PRETRAINED)
            if not file.is_file():
                raise FileNotFoundError(f"{file} not found. Run first: pankcc weights {self.PRETRAINED}")
            if not self.was_initialized:
                self.initialize()
            load_pretrained_weights(self.network, str(file))
            self.print_to_log_file(f"Fine-tuning from {file}, initial learning rate {self.initial_lr}")
        super().on_train_start()


class PANKCCTrainerMultiTalent_250epochs(_FineTuneMixin, PANKCCTrainer):
    """E5: fine-tune MultiTalentV2 (supervised, CT, MRI and PET)."""
    PRETRAINED, NUM_EPOCHS = "multitalent", 250


class PANKCCTrainerOpenMind_250epochs(_FineTuneMixin, PANKCCTrainer):
    """E5: fine-tune OpenMind MAE (self-supervised, head MRI)."""
    PRETRAINED, NUM_EPOCHS = "openmind", 250


class PANKCCTrainerLowLR_250epochs(PANKCCTrainer):
    """E5 control: random start with the fine-tuning learning rate, to tell its effect from that of the weights."""
    NUM_EPOCHS = 250

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.initial_lr = 1e-3


class PANKCCTrainerSmoke(PANKCCTrainer):
    """A few short epochs to test the pipeline. Its scores mean nothing."""
    NUM_EPOCHS = 4

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch, self.num_val_iterations_per_epoch = 60, 10
