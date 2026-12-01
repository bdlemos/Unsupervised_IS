"""Unit tests for conf/model/roberta_20ep.yaml and opt-in snapshot_epochs in src/model/slm.py."""
import json
import os
import sys

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import slm as slm_mod  # noqa: E402
from src.model.slm import SLMClassifier  # noqa: E402

MODEL_CONF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "conf", "model")


def load_model_config(name: str):
    return OmegaConf.load(os.path.join(MODEL_CONF, f"{name}.yaml"))


class _TinySeqModel(torch.nn.Module):
    """Minimal sequence classifier whose logits are controlled by a single scalar parameter."""

    def __init__(self, num_labels: int = 2) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(num_labels))

    def forward(self, input_ids, labels=None):
        batch_size = input_ids.shape[0]
        logits = self.bias.unsqueeze(0).expand(batch_size, -1)
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(logits, labels)
            return loss, logits
        return (logits,)


def _make_loader(n_samples: int, with_labels: bool = True) -> DataLoader:
    data = []
    for i in range(n_samples):
        item = {"input_ids": torch.tensor([i % 5], dtype=torch.long)}
        if with_labels:
            item["labels"] = torch.tensor(i % 2, dtype=torch.long)
        data.append(item)
    return DataLoader(data, batch_size=4, shuffle=False)


class TestRoberta20EpConfig:
    def test_matches_roberta_except_epochs_tag_and_snapshots(self):
        base = load_model_config("roberta")
        ext = load_model_config("roberta_20ep")

        assert ext.type == base.type == "slm"
        assert ext.model_name == base.model_name == "roberta-base"
        assert ext.text_representation == base.text_representation == "raw"
        assert ext.model_tag == "roberta_20ep"
        assert ext.training_args.num_max_epochs == 20
        assert list(ext.training_args.snapshot_epochs) == [10]

        for key in (
            "max_len",
            "batch_size",
            "lr",
            "patience",
            "weight_decay_rate",
            "min_val_epoch_impro_delta",
            "max_grad_norm",
            "warmup_ratio",
        ):
            assert ext.training_args[key] == pytest.approx(base.training_args[key])

    @pytest.mark.parametrize("name", ["roberta", "modernbert", "modernbert_legacy"])
    def test_existing_configs_have_empty_snapshot_epochs(self, name):
        clf = SLMClassifier(load_model_config(name), "trec_no-is")
        assert clf.snapshot_epochs == []

    def test_roberta_20ep_initializes_snapshot_epochs_and_current_regime(self):
        clf = SLMClassifier(load_model_config("roberta_20ep"), "trec_no-is")
        assert clf.training_regime == "current"
        assert clf.early_stop_metric == "val_macro_f1"
        assert clf.snapshot_epochs == [10]

    def test_invalid_snapshot_epochs_rejected(self):
        cfg = load_model_config("roberta_20ep")
        cfg.training_args.snapshot_epochs = [0]
        with pytest.raises(ValueError, match="snapshot_epochs"):
            SLMClassifier(cfg, "trec_no-is")


class TestSnapshotEpochsRuntime:
    def _run_synthetic(
        self,
        monkeypatch,
        tmp_path,
        val_f1_schedule: list[float],
        num_max_epochs: int,
        patience: int,
        snapshot_epochs: list[int],
        dataset: str = "trec_no-is",
    ):
        """Run SLMClassifier.fit + predict_proba on CPU with deterministic per-epoch val_f1."""
        cfg = load_model_config("roberta_20ep")
        cfg.training_args.num_max_epochs = num_max_epochs
        cfg.training_args.patience = patience
        cfg.training_args.snapshot_epochs = snapshot_epochs

        out_dir = tmp_path / "classificacao" / "output" / cfg.model_tag / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("RESULTS_DIR", str(tmp_path))

        # Patch CUDA device -> CPU and data loaders -> tiny synthetic loaders
        monkeypatch.setattr(slm_mod.torch, "device", lambda *_a, **_kw: torch.device("cpu"))
        monkeypatch.setattr(slm_mod, "prep_data", lambda xt, yt, xv, yv: (xt, yt, xt, yt))
        monkeypatch.setattr(
            slm_mod,
            "prepare_training_datasets",
            lambda *a, **kw: (_make_loader(8, True), _make_loader(4, True)),
        )
        monkeypatch.setattr(
            slm_mod,
            "prepare_inference_datasets",
            lambda *a, **kw: _make_loader(4, False),
        )

        # Control val macro-F1 per epoch AND push model bias toward class 0 at epochs <=2,
        # and toward class 1 at epochs >=3, so snapshot predictions differ from final predictions.
        call_idx = {"n": 0}
        model_ref = {}

        def fake_f1_score(_y_true, _y_pred, average="macro"):
            ep = call_idx["n"] + 1
            call_idx["n"] += 1
            with torch.no_grad():
                if ep <= 2:
                    model_ref["model"].bias.copy_(torch.tensor([5.0, -5.0]))  # predicts class 0
                else:
                    model_ref["model"].bias.copy_(torch.tensor([-5.0, 5.0]))  # predicts class 1
            return val_f1_schedule[ep - 1]

        monkeypatch.setattr(slm_mod, "f1_score", fake_f1_score)

        clf = SLMClassifier(cfg, dataset)

        def fake_load_model(_name, num_training_labels):
            m = _TinySeqModel(num_labels=num_training_labels)
            model_ref["model"] = m
            return m, None

        monkeypatch.setattr(clf, "load_model", fake_load_model)

        clf.fit(["a", "b", "c", "d"], [0, 1, 0, 1])
        proba = clf.predict_proba(["x", "y", "z", "w"])
        return clf, proba, out_dir

    def test_snapshot_differs_when_later_epoch_improves(self, monkeypatch, tmp_path):
        SLMClassifier._fold_counters.clear()
        # Best up to ep 2 is ep 2 (0.60, predicts class 0); ep 3 improves to 0.80 (predicts class 1)
        clf, proba, out_dir = self._run_synthetic(
            monkeypatch,
            tmp_path,
            val_f1_schedule=[0.50, 0.60, 0.80, 0.75, 0.70],
            num_max_epochs=5,
            patience=2,
            snapshot_epochs=[2],
        )
        assert clf.epoch_id == 5
        assert clf.best_epoch == 3
        # Final predictions come from epoch 3 (class 1)
        assert np.argmax(proba, axis=-1).tolist() == [1, 1, 1, 1]
        # Model weights were restored back to final (class 1) after snapshot eval
        assert float(clf.model.bias[1]) > float(clf.model.bias[0])

        snap_file = out_dir / "snapshots.fold_0.json"
        assert snap_file.exists()
        data = json.loads(snap_file.read_text())
        assert data["fold"] == 0
        assert data["n_epochs"] == 5
        assert data["best_epoch"] == 3
        assert data["validation_f1"] == pytest.approx([0.50, 0.60, 0.80, 0.75, 0.70])
        snap = data["snapshots"]["2"]
        assert snap["reached_cap"] is True
        assert snap["continued_past_cap"] is True
        assert snap["same_as_final"] is False
        assert snap["best_epoch"] == 2
        # Snapshot predictions come from epoch 2 (class 0)
        assert snap["y_pred"] == [0, 0, 0, 0]

    def test_snapshot_same_as_final_when_stopped_before_cap(self, monkeypatch, tmp_path):
        SLMClassifier._fold_counters.clear()
        clf, proba, out_dir = self._run_synthetic(
            monkeypatch,
            tmp_path,
            val_f1_schedule=[0.80, 0.70, 0.60, 0.50, 0.40],
            num_max_epochs=5,
            patience=2,
            snapshot_epochs=[4],
        )
        assert clf.epoch_id == 3
        assert clf.best_epoch == 1
        data = json.loads((out_dir / "snapshots.fold_0.json").read_text())
        snap = data["snapshots"]["4"]
        assert snap["reached_cap"] is False
        assert snap["continued_past_cap"] is False
        assert snap["same_as_final"] is True
        assert "y_pred" not in snap

    def test_snapshot_same_as_final_when_no_improvement_after_cap(self, monkeypatch, tmp_path):
        SLMClassifier._fold_counters.clear()
        clf, proba, out_dir = self._run_synthetic(
            monkeypatch,
            tmp_path,
            val_f1_schedule=[0.50, 0.80, 0.70, 0.60, 0.50],
            num_max_epochs=5,
            patience=2,
            snapshot_epochs=[2],
        )
        assert clf.epoch_id == 4
        assert clf.best_epoch == 2
        data = json.loads((out_dir / "snapshots.fold_0.json").read_text())
        snap = data["snapshots"]["2"]
        assert snap["reached_cap"] is True
        assert snap["continued_past_cap"] is True
        assert snap["same_as_final"] is True
        assert "y_pred" not in snap

    def test_no_snapshot_files_written_when_disabled(self, monkeypatch, tmp_path):
        SLMClassifier._fold_counters.clear()
        clf, _proba, out_dir = self._run_synthetic(
            monkeypatch,
            tmp_path,
            val_f1_schedule=[0.50, 0.60, 0.70],
            num_max_epochs=3,
            patience=2,
            snapshot_epochs=[],
        )
        assert clf.snapshot_results is None
        assert list(out_dir.glob("snapshots.fold_*.json")) == []

    def test_sequential_folds_increment_fold_index(self, monkeypatch, tmp_path):
        SLMClassifier._fold_counters.clear()
        for expected_fold in (0, 1):
            _clf, _proba, out_dir = self._run_synthetic(
                monkeypatch,
                tmp_path,
                val_f1_schedule=[0.60, 0.70, 0.80],
                num_max_epochs=3,
                patience=2,
                snapshot_epochs=[2],
                dataset="mpqa_biois",
            )
            snap_file = out_dir / f"snapshots.fold_{expected_fold}.json"
            assert snap_file.exists()
            assert json.loads(snap_file.read_text())["fold"] == expected_fold
