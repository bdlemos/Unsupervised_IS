import json
import os
from pathlib import Path
import time
from typing import Any, Optional

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import f1_score
from torch.optim import Adam, AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from transformers.utils import logging as hf_logging
from tqdm import tqdm

from src.model.slmdatahandle import prepare_inference_datasets, prepare_training_datasets, prep_data
from src.utils.misc import Classes, Documents

# Every fold reloads the checkpoint, and transformers then prints a "Loading weights" bar and a
# LOAD REPORT warning (decoder.bias UNEXPECTED, classifier.* MISSING), which is expected when a
# classification head is put on a masked-LM checkpoint. Keep errors only.
hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

# Training regimes, chosen by model.training_args.regime (see conf/model/modernbert_legacy.yaml):
#   current  AdamW (weight decay 0.01 off bias/norm), early stop on validation macro-F1 with
#            patience counted in consecutive epochs, best-F1 weights restored before predicting
#   legacy   the setup of every run up to 2026-11-02 (code at ef6dfb9; e.g. the biO-IS column of
#            the main table): torch Adam with the group key 'weight_decay_rate', which Adam
#            ignores, so the effective weight decay is 0; early stop on validation loss with a
#            patience counter that is never reset; predicts with the LAST epoch's weights
REGIMES = ("current", "legacy")


def build_optimizer(named_parameters, lr: float, weight_decay_rate: float, regime: str = "current") -> Adam:
    """Optimizer for full fine-tuning under `regime` (current: AdamW; legacy: Adam, no effective decay)."""
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}, got {regime!r}")
    params = list(named_parameters)
    if regime == "legacy":
        # Verbatim from ef6dfb9: torch reads 'weight_decay', so 'weight_decay_rate' is stored in the
        # group but unused and every group gets Adam's default weight_decay=0.
        no_decay = ['bias', 'gamma', 'beta']
        return Adam([
            {'params': [p for n, p in params if not any(nd in n for nd in no_decay)],
             'weight_decay_rate': weight_decay_rate},
            {'params': [p for n, p in params if any(nd in n for nd in no_decay)],
             'weight_decay_rate': 0.0},
        ], lr=lr)
    no_decay = ['bias', 'norm', 'LayerNorm']
    return AdamW([
        {'params': [p for n, p in params if not any(nd in n for nd in no_decay)],
         'weight_decay': weight_decay_rate},
        {'params': [p for n, p in params if any(nd in n for nd in no_decay)],
         'weight_decay': 0.0},
    ], lr=lr)


class ValF1EarlyStopping:
    """Current regime: stop after `max_patience` consecutive epochs without +min_delta val macro-F1."""

    metric = "val_macro_f1"
    restore_best = True

    def __init__(self, max_patience: int, min_delta: float) -> None:
        self.max_patience = max_patience
        self.min_delta = min_delta
        self.best: Optional[float] = None
        self.patience = 0
        self.should_stop = False

    def update(self, val_loss: float, val_f1: float) -> bool:
        """Record one epoch; True when it is the new best (its weights are the ones to keep)."""
        if self.best is None or val_f1 > self.best + self.min_delta:
            self.best = val_f1
            self.patience = 0
            return True
        self.patience += 1
        self.should_stop = self.patience >= self.max_patience
        return False

    def describe_improvement(self) -> str:
        return f"val macro-F1 improved → {self.best:.4f} (saved)"


class LegacyValLossStopping:
    """Legacy regime (ef6dfb9), bug for bug: the patience counter is cumulative (never reset on an
    improvement) and stops at the (max_patience + 1)-th non-improving epoch overall; nothing is
    restored, so the model predicts with the last epoch's weights."""

    metric = "val_loss_legacy"
    restore_best = False

    def __init__(self, max_patience: int, min_delta: float) -> None:
        self.max_patience = max_patience
        self.min_delta = min_delta
        self.best: Optional[float] = None
        self.patience = 0
        self.should_stop = False

    def update(self, val_loss: float, val_f1: float) -> bool:
        if self.best is None or val_loss + self.min_delta < self.best:
            self.best = val_loss
            return True
        if self.patience == self.max_patience:
            self.should_stop = True
        else:
            self.patience += 1
        return False

    def describe_improvement(self) -> str:
        return f"val loss improved → {self.best:.4E} (not restored: legacy regime)"


EARLY_STOPPING = {"current": ValF1EarlyStopping, "legacy": LegacyValLossStopping}


def make_early_stopping(regime: str, max_patience: int, min_delta: float):
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}, got {regime!r}")
    return EARLY_STOPPING[regime](max_patience, min_delta)


class SLMClassifier(BaseEstimator, ClassifierMixin):

    # Tracks per-process fold index for (model_tag, dataset) only when snapshot_epochs is enabled.
    _fold_counters: dict[tuple[str, str], int] = {}

    def __init__(self, model_config: dict[str, Any], dataset: str) -> None:
        self.model_config = model_config
        self.dataset = dataset
        self.model_name: str = model_config['model_name']
        self.model_tag: str = model_config['model_tag']
        self.max_len: int = model_config['training_args']['max_len']
        self.learning_rate: float = model_config['training_args']['lr']
        self.batch_size: int = model_config['training_args']['batch_size']
        self.num_max_epochs: int = model_config['training_args']['num_max_epochs']
        self.max_patience: int = model_config['training_args']['patience']
        self.weight_decay_rate: float = model_config['training_args']['weight_decay_rate']
        self.min_val_epoch_impro_delta: float = model_config['training_args']['min_val_epoch_impro_delta']
        self.max_grad_norm: float = model_config['training_args']['max_grad_norm']
        self.warmup_ratio: float = model_config['training_args'].get('warmup_ratio', 0.06)
        self.training_regime: str = model_config['training_args'].get('regime', 'current')
        if self.training_regime not in REGIMES:
            raise ValueError(f"model.training_args.regime must be one of {REGIMES}, got {self.training_regime!r}")
        self.early_stop_metric: str = EARLY_STOPPING[self.training_regime].metric

        raw_snapshots = model_config['training_args'].get('snapshot_epochs', []) or []
        self.snapshot_epochs: list[int] = sorted({int(e) for e in raw_snapshots})
        if any(e < 1 for e in self.snapshot_epochs):
            raise ValueError(f"model.training_args.snapshot_epochs must contain positive integers, got {self.snapshot_epochs!r}")
        self._snapshot_states: dict[int, dict[str, Any]] = {}
        self._snapshot_weights: dict[int, dict[str, torch.Tensor]] = {}
        self.snapshot_results: Optional[dict[str, Any]] = None
        self._snapshot_dir: Optional[str] = None
        self._snapshot_fold: Optional[int] = None

        self.full_finetuning: bool = True
        self.epoch_id: int = 0
        self.logging_dir: str = f"logs/{self.model_tag}/{self.dataset}/"
        print(f"[init] logging dir: {self.logging_dir}")

    def load_model(
        self,
        model_name: str,
        num_training_labels: int,
    ) -> tuple[AutoModelForSequenceClassification, AutoTokenizer]:
        print(f"[load] loading model '{model_name}' ({num_training_labels} labels)...")
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_training_labels,
            torch_dtype="auto",
            device_map="auto",
        )

        print(f"[load] loading tokenizer (max_len={self.max_len})...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            do_lower_case=False,
            max_length=self.max_len,
        )

        if self.model_tag in ('roberta', 'bart') or self.model_tag.startswith('roberta_'):
            tokenizer.add_prefix_space = True

        print("[load] model and tokenizer ready.")
        return model, tokenizer

    def fit(
        self,
        X_train: Documents,
        y_train: Classes,
        X_val: Optional[Documents] = None,
        y_val: Optional[Classes] = None,
    ) -> "SLMClassifier":
        """Fine-tuning of the pre-trained model.

        Parameters
        ----------
        X_train : Documents
        y_train : Classes
        X_val : Documents, optional
        y_val : Classes, optional
        """
        self.device = torch.device('cuda:0')

        X_train, y_train, X_val, y_val = prep_data(X_train, y_train, X_val, y_val)
        self.num_classes: int = len(set(y_train))

        self._time_to_train: float = time.time()
        self.model, self.tokenizer = self.load_model(self.model_name, num_training_labels=self.num_classes)
        self.model.to(self.device)

        self.training_loss: list[float] = []
        self.validation_loss: list[float] = []
        self.validation_f1: list[float] = []
        self._snapshot_states = {}
        self._snapshot_weights = {}
        self.snapshot_results = None
        stopper = make_early_stopping(self.training_regime, self.max_patience, self.min_val_epoch_impro_delta)
        best_weights: Optional[dict[str, torch.Tensor]] = None
        self.best_epoch: int = 0

        data_loader_train, data_loader_val = prepare_training_datasets(
            X_train, y_train, X_val, y_val, self.tokenizer, self.max_len, self.batch_size
        )

        optimizer = self._set_optimizer()

        total_steps = len(data_loader_train) * self.num_max_epochs
        warmup_steps = int(total_steps * self.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        print(f"\n[fit] model={self.model_name} | classes={self.num_classes} | epochs={self.num_max_epochs} | patience={self.max_patience} | regime={self.training_regime}")
        print(f"[fit] lr={self.learning_rate:.1e} | warmup={warmup_steps} steps ({self.warmup_ratio*100:.0f}% of {total_steps})")
        print("-" * 70)

        while self.epoch_id < self.num_max_epochs:
            self.epoch_id += 1
            print(f"\n[epoch {self.epoch_id}/{self.num_max_epochs}]")

            # --- train ---
            self.model.train()
            tr_loss, nb_tr_steps = 0.0, 0

            for batch in data_loader_train:
                batch = {k: v.type(torch.long).to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                loss, _ = outputs[:2]

                loss.backward()
                tr_loss += loss.item()
                nb_tr_steps += 1

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            epoch_train_loss = tr_loss / nb_tr_steps
            self.training_loss.append(epoch_train_loss)

            # --- validate ---
            self.model.eval()
            vl_loss, nb_vl_steps = 0.0, 0
            val_pred, val_true = [], []

            for batch in data_loader_val:
                batch = {k: v.type(torch.long).to(self.device) for k, v in batch.items()}
                with torch.no_grad():
                    outputs = self.model(**batch)
                    loss, logits = outputs[:2]
                vl_loss += loss.item()
                nb_vl_steps += 1
                val_pred.append(logits.argmax(dim=-1).cpu().numpy())
                val_true.append(batch['labels'].cpu().numpy())

            dev_loss = vl_loss / nb_vl_steps
            dev_f1 = f1_score(np.concatenate(val_true), np.concatenate(val_pred), average='macro')
            self.validation_loss.append(dev_loss)
            self.validation_f1.append(dev_f1)

            current_lr = scheduler.get_last_lr()[0]
            print(f"  train loss : {epoch_train_loss:.4E}")
            print(f"  val loss   : {dev_loss:.4E}  |  val macro-F1: {dev_f1:.4f}  |  lr: {current_lr:.2e}")

            # --- checkpoint / patience (current: on validation macro-F1, since val loss rises from
            #     epoch ~2 through overconfidence while F1 still improves, so selecting on loss picked
            #     under-trained epoch-1/2 models; legacy: see LegacyValLossStopping) ---
            if stopper.update(dev_loss, dev_f1):
                if stopper.restore_best:
                    self.best_epoch = self.epoch_id
                    best_weights = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                print(f"  checkpoint : {stopper.describe_improvement()}")
            else:
                print(f"  patience   : {stopper.patience}/{self.max_patience}")

            if self.snapshot_epochs and self.epoch_id in self.snapshot_epochs:
                self._capture_snapshot(self.epoch_id, stopper, best_weights, train_start=self._time_to_train)

            if stopper.should_stop:
                print(f"\n[fit] early stopping triggered at epoch {self.epoch_id}.")
                break

        print("-" * 70)
        if best_weights is not None:
            self.model.load_state_dict(best_weights)
            print(f"[fit] best weights restored from epoch {self.best_epoch} (val macro-F1: {stopper.best:.4f})")
        elif not stopper.restore_best:
            # legacy: the model predicts with the weights of the last epoch trained
            self.best_epoch = self.epoch_id
            print(f"[fit] legacy regime: predicting with the last epoch's weights (epoch {self.epoch_id})")

        self._time_to_train = time.time() - self._time_to_train
        if self.snapshot_epochs:
            self._finalize_snapshots(stopper)
        print(f"[fit] training complete in {self._time_to_train:.1f}s")
        return self

    def _capture_snapshot(
        self,
        cap: int,
        stopper,
        best_weights: Optional[dict[str, torch.Tensor]],
        train_start: float,
    ) -> None:
        if stopper.restore_best:
            snap_weights = best_weights
            snap_best_epoch = self.best_epoch
        else:
            snap_weights = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            snap_best_epoch = self.epoch_id
        self._snapshot_states[cap] = {
            "epoch_cap": cap,
            "n_epochs_at_cap": self.epoch_id,
            "best_epoch": snap_best_epoch,
            "best_val_metric": float(stopper.best) if stopper.best is not None else None,
            "elapsed_train_time": time.time() - train_start,
            "reached_cap": True,
        }
        if snap_weights is not None:
            self._snapshot_weights[cap] = snap_weights
        print(f"  [snapshot] captured cap={cap} (best_epoch={snap_best_epoch})")

    def _finalize_snapshots(self, stopper) -> None:
        for cap in self.snapshot_epochs:
            if cap not in self._snapshot_states:
                self._snapshot_states[cap] = {
                    "epoch_cap": cap,
                    "n_epochs_at_cap": self.epoch_id,
                    "best_epoch": self.best_epoch,
                    "best_val_metric": float(stopper.best) if stopper.best is not None else None,
                    "elapsed_train_time": self._time_to_train,
                    "reached_cap": False,
                }
            state = self._snapshot_states[cap]
            continued = self.epoch_id > cap
            state["continued_past_cap"] = continued
            if not continued:
                same_as_final = True
            elif stopper.restore_best:
                same_as_final = state["best_epoch"] == self.best_epoch
            else:
                same_as_final = False
            state["same_as_final"] = same_as_final
            if same_as_final:
                self._snapshot_weights.pop(cap, None)

        if self._snapshot_fold is None:
            key = (self.model_tag, self.dataset)
            self._snapshot_fold = SLMClassifier._fold_counters.get(key, 0)
            SLMClassifier._fold_counters[key] = self._snapshot_fold + 1

    def _resolve_snapshot_dir(self) -> Optional[Path]:
        if self._snapshot_dir is not None:
            return Path(self._snapshot_dir)
        results_dir = os.environ.get("RESULTS_DIR", "/app/results")
        candidate = Path(results_dir) / "classificacao" / "output" / self.model_tag / self.dataset
        if candidate.is_dir():
            return candidate
        return None

    def _predict_logits(self, data_loader_test: DataLoader) -> np.ndarray:
        self.model.eval()
        torch_logits: list[np.ndarray] = []
        for batch in data_loader_test:
            batch = {k: v.type(torch.long).to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                outputs = self.model(**batch)
                logits = outputs[0]
            torch_logits.append(logits.detach().cpu().numpy())
        return np.concatenate(torch_logits)

    def _evaluate_and_save_snapshots(self, data_loader_test: DataLoader) -> None:
        caps_to_eval = [
            cap for cap in self.snapshot_epochs
            if not self._snapshot_states[cap]["same_as_final"] and cap in self._snapshot_weights
        ]
        if caps_to_eval:
            final_weights = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            try:
                for cap in caps_to_eval:
                    self.model.load_state_dict(self._snapshot_weights[cap])
                    snap_proba = self.softmax(self._predict_logits(data_loader_test))
                    self._snapshot_states[cap]["y_pred"] = np.argmax(snap_proba, axis=-1).tolist()
            finally:
                self.model.load_state_dict(final_weights)
        self._snapshot_weights.clear()

        payload = {
            "fold": self._snapshot_fold,
            "model_tag": self.model_tag,
            "dataset": self.dataset,
            "num_max_epochs": self.num_max_epochs,
            "n_epochs": self.epoch_id,
            "best_epoch": self.best_epoch,
            "early_stop_metric": self.early_stop_metric,
            "training_regime": self.training_regime,
            "training_loss": [float(x) for x in self.training_loss],
            "validation_loss": [float(x) for x in self.validation_loss],
            "validation_f1": [float(x) for x in self.validation_f1],
            "snapshots": {str(cap): dict(self._snapshot_states[cap]) for cap in self.snapshot_epochs},
        }
        self.snapshot_results = payload

        out_dir = self._resolve_snapshot_dir()
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"snapshots.fold_{self._snapshot_fold}.json"
            with open(out_path, "w") as fh:
                json.dump(payload, fh, indent=2)
            print(f"[snapshot] saved {out_path}")

    def softmax(self, x: np.ndarray) -> np.ndarray:
        return np.exp(x) / np.sum(np.exp(x), axis=1, keepdims=True)

    def predict_proba(self, X: Documents) -> np.ndarray:
        """Class probability prediction for new documents.

        Parameters
        ----------
        X : Documents

        Returns
        -------
        proba : np.ndarray of shape (n_samples, n_classes)
        """
        self._time_to_predict: float = time.time()
        data_loader_test: DataLoader = prepare_inference_datasets(X, self.tokenizer, self.max_len, self.batch_size)

        proba = self.softmax(self._predict_logits(data_loader_test))
        self._time_to_predict = time.time() - self._time_to_predict

        if self.snapshot_epochs:
            self._evaluate_and_save_snapshots(data_loader_test)

        return proba

    def representation(self, X: Documents) -> list[list[float]]:
        """Extract document representations from the fitted model.

        Parameters
        ----------
        X : Documents

        Returns
        -------
        rep_list : list[list[float]]
        """
        data_loader_test: DataLoader = prepare_inference_datasets(X, self.tokenizer, self.max_len, self.batch_size)

        self.model.eval()
        rep_list: list[list[float]] = []

        for batch in tqdm(data_loader_test, desc="[representation]"):
            batch = {k: v.type(torch.long).to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                if self.model_tag == 'bert':
                    outputs = self.model.bert(**batch)['pooler_output']
                elif self.model_tag == 'roberta' or self.model_tag.startswith('roberta_'):
                    outputs = self.model.roberta(**batch)['last_hidden_state']
                elif self.model_tag == 'bart':
                    outputs = self.model(**batch).encoder_last_hidden_state

            outputs = outputs.cpu().detach().numpy().tolist()
            for out in outputs:
                if self.model_tag in ('roberta', 'bart') or self.model_tag.startswith('roberta_'):
                    out = np.mean(out, axis=0).tolist()
                rep_list.append(out)

        return rep_list

    def score(self, X: Documents, y: Classes, sample_weight: Optional[np.ndarray] = None) -> None:
        pass

    def _set_optimizer(self) -> Adam:
        """Optimizer of the training regime (see build_optimizer); head-only when not full fine-tuning."""
        if self.full_finetuning:
            return build_optimizer(self.model.named_parameters(), self.learning_rate,
                                   self.weight_decay_rate, self.training_regime)
        param_optimizer = list(self.model.classifier.named_parameters())
        optimizer_grouped_parameters = [{'params': [p for _, p in param_optimizer]}]
        return AdamW(optimizer_grouped_parameters, lr=self.learning_rate)
