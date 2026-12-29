import http.server
import io
import json
import threading
import zipfile

import numpy as np
import pandas as pd
import pytest

from pankcc import weights
from pankcc.probmaps import PostProcessing
from pankcc.shortcut import GROUPS, analyse, auroc, exam_variants, grouped_auroc, grow, hide, neighbours, outside, shift
from synthetic import make_exam


@pytest.fixture(scope="module")
def exam():
    volume, mask = make_exam(1, True)
    return np.maximum(volume, 0), mask > 0


def by_kind(variants) -> dict:
    return {kind: image for kind, image, _ in variants}


def test_hiding_removes_the_tumour_and_nothing_else(exam):
    volume, tumour = exam
    hole = grow(tumour, 5)
    images = by_kind(exam_variants("1_MRI", volume, tumour, [], 5))
    assert set(images) == {"hidden", "control"}
    assert np.array_equal(images["hidden"][~hole], volume[~hole])
    ring = grow(hole, 6) & ~hole
    contrast = lambda v: (v[tumour].mean() - v[ring].mean()) / v[ring].std()
    assert contrast(volume) > 3 and abs(contrast(images["hidden"])) < 0.6
    assert 0.5 < images["hidden"][hole].std() / volume[ring].std() < 1.5  # not a smooth patch
    changed = images["control"] != volume
    assert changed.any() and not changed[hole].any()
    again = by_kind(exam_variants("1_MRI", volume, tumour, [], 5))
    assert np.array_equal(images["hidden"], again["hidden"])


def test_negative_exam_gets_a_tumour_shaped_hole(exam):
    volume, _ = make_exam(2, False)
    volume, hole = np.maximum(volume, 0), grow(exam[1], 5)
    images = by_kind(exam_variants("2_MRI", volume, np.zeros_like(hole), [lambda: hole], 5))
    assert set(images) == {"hidden"} and np.array_equal(images["hidden"][~hole], volume[~hole])
    assert (images["hidden"][hole] != volume[hole]).mean() > 0.9


def test_shift_and_neighbours():
    mask = np.zeros((40, 40, 10), bool)
    mask[10:14, 10:14, 3:6] = True
    assert shift(mask, (30, 0, 0)) is None and shift(mask, (5, 0, 1))[15:19, 10:14, 4:7].all()
    moved = next(neighbours(mask, np.ones_like(mask), np.random.default_rng(0)))
    assert moved.sum() == mask.sum() and not (moved & mask).any()
    assert not list(neighbours(mask, mask, np.random.default_rng(0)))


def test_a_vessel_in_the_donor_is_not_copied():
    volume = np.random.default_rng(0).normal(1000, 50, (60, 60, 12)).astype(np.float32)
    hole = np.zeros(volume.shape, bool)
    hole[20:30, 20:30, 4:8] = True
    donor = shift(hole, (15, 0, 0))
    volume[39:41, 24:26, 4:8] = 6000
    assert hide(volume, hole, [donor])[hole].max() < 1500


def test_auroc_with_ties_and_groups():
    from pankcc.config import starter_kit
    rng = np.random.default_rng(0)
    p, n = rng.integers(0, 8, 40) / 8, rng.integers(0, 6, 50) / 8
    assert auroc(p, n) == pytest.approx(starter_kit("metrics").auroc([1] * 40 + [0] * 50, [*p, *n]))
    # the score only follows the group: perfect-looking overall, no information within groups
    gp, gn = np.r_[np.zeros(5), np.ones(45)], np.r_[np.zeros(45), np.ones(5)]
    assert auroc(gp, gn) > 0.85 and grouped_auroc(gp, gn, gp, gn) == 0.5


def test_outside_removes_whole_regions():
    prob = np.zeros((30, 30, 10), np.float32)
    prob[5:12, 5:12, 3:6], prob[20:24, 20:24, 3:6] = 0.9, 0.6
    hole = np.zeros(prob.shape, bool)
    hole[5:8, 5:8, 3:6] = True  # covers only a part of the first region
    assert outside(prob, hole, PostProcessing()) == pytest.approx(0.6)
    assert outside(prob, prob > 0, PostProcessing()) == 0


@pytest.mark.parametrize("filling_lights_up", [False, True])
@pytest.mark.parametrize("shortcut", [False, True])
def test_analysis_recognises_a_shortcut(shortcut, filling_lights_up, monkeypatch):
    monkeypatch.setattr("pankcc.shortcut.BOOTSTRAPS", 200)
    rng, label = np.random.default_rng(3), np.repeat([1, 0], 120)
    noise = lambda: rng.uniform(0, 0.5, 240)
    rest = noise() + 0.3 * label * shortcut
    d = pd.DataFrame({"case": [f"{i}_MRI" for i in range(240)], "fold": 0, "label": label, "original": noise() + 0.4 * label, "hidden": rest,
                      "outside": rest, "control": np.where(label, 0.7, np.nan), "located": np.where(label, True, None),
                      "hidden_hole_before": label * 0.9, "hidden_hole_after": 0.9 * filling_lights_up,
                      "control_hole_before": 0.0, "control_hole_after": np.where(label, 0.0, np.nan)})
    result = analyse(d, pd.Series(rng.uniform(size=240), d.case))
    assert (result["auroc_outside_tumour"]["low"] > 0.5) is shortcut
    assert ("warning sign" in result["conclusion"]) is shortcut
    assert result["filling_usable"] is not filling_lights_up
    assert ("Do not use auroc_tumour_hidden" in result["conclusion"]) is filling_lights_up
    assert set(result["within_similar_neg_pct"]) == {str(k) for k in GROUPS}
    json.dumps(result)


def test_missed_tumours_rank_below_exact_zeros():
    from pankcc.evaluate import _bootstrap, summarize
    d = pd.DataFrame({"label": [1, 1, 0, 0], "probability": [0.9, 0.8, 0.0, 0.0], "dice": [0.5, 0.05, np.nan, np.nan], "nsd": 0.0, "hd95_mm": 0.0,
                      "reference_ml": [5, 5, np.nan, np.nan], "predicted_ml": 1.0})
    assert summarize(d)["localized_auroc"] == 0.5  # the old rule gave 0.75
    assert _bootstrap({"a": d}, 4000)["a"][:, 0].mean() == pytest.approx(0.5, abs=0.02)


# ------------------------------------------------------------------ public weights
def test_adapt():
    torch = pytest.importorskip("torch")
    own = {"encoder.conv.weight": torch.zeros(4, 2, 1, 3, 3), "decoder.transpconvs.0.weight": torch.zeros(4, 2, 1, 2, 2),
           "decoder.seg_layers.0.weight": torch.full((2, 4, 1, 1, 1), 7.0), "encoder.same.weight": torch.zeros(4, 4, 3, 3, 3)}
    public = {"encoder.conv.weight": torch.rand(4, 2, 3, 3, 3), "decoder.transpconvs.0.weight": torch.rand(4, 2, 2, 2, 2),
              "decoder.seg_layers.0.weight": torch.rand(9, 4, 1, 1, 1), "encoder.same.weight": torch.rand(4, 4, 3, 3, 3)}
    new, reshaped = weights.adapt(own, public)
    assert reshaped == ["encoder.conv.weight", "decoder.transpconvs.0.weight"]
    assert torch.equal(new["encoder.same.weight"], public["encoder.same.weight"]) and (new["decoder.seg_layers.0.weight"] == 7).all()
    # an image whose slices are all equal gives the same answer before and after
    flat = torch.rand(1, 2, 1, 8, 8).expand(1, 2, 5, 8, 8)
    before = torch.nn.functional.conv3d(flat, public["encoder.conv.weight"])[:, :, 1]
    after = torch.nn.functional.conv3d(flat, new["encoder.conv.weight"])[:, :, 2]
    assert torch.allclose(before, after, atol=1e-5)
    with pytest.raises(ValueError, match="public"):
        weights.adapt({"a": torch.zeros(4, 2, 3, 3, 3)}, {"a": torch.zeros(5, 2, 3, 3, 3)})
    with pytest.raises(ValueError, match="missing"):
        weights.adapt({"a": torch.zeros(1)}, {})


def test_partial_download_of_a_zip_member(tmp_path, monkeypatch):
    payload = np.random.default_rng(0).bytes(300_000)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("other.bin", bytes(200_000)), z.writestr("model.pth", payload)
    content = buffer.getvalue()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            start, end = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
            part = content[start:end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(content)}")
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            self.wfile.write(part)

        def log_message(self, *args): pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(weights.RemoteFile, "CHUNK", 40_000)
    url = f"http://127.0.0.1:{server.server_port}/x.zip"
    weights.download(weights.Source(url, "", "", "model.pth"), tmp_path / "member")
    weights.download(weights.Source(url, "", ""), tmp_path / "whole")
    server.shutdown()
    assert (tmp_path / "member").read_bytes() == payload and (tmp_path / "whole").read_bytes() == content


@pytest.fixture
def trainers(tmp_path, monkeypatch):
    """The trainer module and a way to build its trainers on the CPU, in a temporary work folder."""
    import importlib
    from pankcc import config as c
    for name in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PANKCC_WORK", str(tmp_path))
    monkeypatch.setenv("nnUNet_compile", "false")
    for name in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        monkeypatch.setenv(name, str(tmp_path / name))
    monkeypatch.setenv("nnUNet_extTrainer", str(c.TRAINERS))
    torch = pytest.importorskip("torch")
    module = importlib.import_module("pankcc.trainers.pankcc_trainers")
    model = next((c.REPO / "work" / "nnUNet_results" / c.DATASET_NAME).glob("PANKCCTrainer_50epochs__*"))
    plans, dataset = (json.loads((model / f).read_text()) for f in ("plans.json", "dataset.json"))
    data = tmp_path / "nnUNet_preprocessed" / c.DATASET_NAME / plans["configurations"]["3d_fullres"]["data_identifier"]
    data.mkdir(parents=True)
    (data / "1_MRI.b2nd").touch()  # nnU-Net looks at the file type only
    arch = plans["configurations"]["3d_fullres"]["architecture"]["arch_kwargs"]
    arch["features_per_stage"] = [4, 4, 8, 8, 8, 8]  # small and fast
    build = lambda name: getattr(module, name)(json.loads(json.dumps(plans)) | {"continue_training": False}, "3d_fullres", 0, dataset, torch.device("cpu"))
    # stop before nnU-Net looks for training data
    monkeypatch.setattr(module.nnUNetTrainer, "on_train_start", lambda self: None)
    return build


def test_fine_tuning_starts_from_the_public_weights(trainers):
    from nnunetv2.utilities.checkpoints import save_checkpoint_file
    from pankcc.config import pretrained_file
    trainer = trainers("PANKCCTrainerOpenMind_250epochs")
    with pytest.raises(FileNotFoundError, match="pankcc weights openmind"):
        trainer.on_train_start()
    source = {k: v + 1 for k, v in trainers_network(trainers).items()}
    pretrained_file("openmind").parent.mkdir()
    save_checkpoint_file({"network_weights": source}, str(pretrained_file("openmind")))
    trainer = trainers("PANKCCTrainerOpenMind_250epochs")
    trainer.initialize()
    trainer.on_train_start()
    for name, value in trainer.network.state_dict().items():
        assert (".seg_layers." in name) != bool((value == source[name]).all()), name
    assert trainer.num_epochs == 250 and trainer.optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)
    # a resumed run keeps its own weights
    trainer.current_epoch = 3
    for p in trainer.network.parameters():
        p.data.zero_()
    trainer.on_train_start()
    assert all((p == 0).all() for p in trainer.network.parameters())


def trainers_network(build) -> dict:
    trainer = build("PANKCCTrainer_250epochs")
    trainer.initialize()
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(1e-2)  # the baseline is unchanged
    return trainer.network.state_dict()


def test_low_learning_rate_control(trainers):
    trainer = trainers("PANKCCTrainerLowLR_250epochs")
    assert trainer.initial_lr == 1e-3 and trainer.num_epochs == 250
