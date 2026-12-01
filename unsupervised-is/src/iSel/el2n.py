"""EL2N (Error L2-Norm) instance selection for text classification.

Implements EL2N scoring following Paul et al. (2021, NeurIPS, "Deep Learning on a
Data Diet") and Fayyaz et al. (2022, EMNLP, "BERT on a Data Diet"):

    EL2N(x, y) = || p(x) - one_hot(y) ||_2

where p(x) in R^C is the softmax class-probability vector predicted by a short-epoch
probe model fine-tuned on the fold's training set only (zero test-fold leakage).
Scores are averaged across multiple probe seeds (default: 3 seeds, 2 epochs each)
to reduce probe initialization/shuffling variance.

Pruning removes the easiest instances (lowest EL2N scores) and retains the
top-`target_n_kept` hardest instances (highest EL2N scores), matching a reference
selector's exact per-fold kept count (e.g., biO-IS).

Note: `torch` and `transformers` are imported lazily inside `run_modernbert_el2n_probe`
so all scoring, averaging, selection, and I/O helpers can be imported and unit-tested
on CPU-only machines without deep learning dependencies.
"""

from __future__ import annotations

import gc
import json
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class EL2NProbeConfig:
    """Hyperparameters for the ModernBERT EL2N probe (matches atcBench modernbert.yaml)."""

    model_name: str = "answerdotai/ModernBERT-base"
    model_tag: str = "modernbert"
    max_len: int = 256
    batch_size: int = 32
    lr: float = 5e-5
    probe_epochs: int = 2
    weight_decay_rate: float = 0.01
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.06
    torch_dtype: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_probe_config_from_yaml(
    yaml_path: str,
    probe_epochs: int = 2,
) -> EL2NProbeConfig:
    """Load ModernBERT hyperparameters from an atcBench `conf/model/*.yaml` file."""
    if not os.path.isfile(yaml_path):
        raise FileNotFoundError(f"Model config not found: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as fh:
        raw_text = fh.read()

    try:
        import yaml  # type: ignore

        data = yaml.safe_load(raw_text) or {}
        tr = data.get("training_args", {}) or {}
        model_name = str(data.get("model_name", EL2NProbeConfig.model_name))
        model_tag = str(data.get("model_tag", EL2NProbeConfig.model_tag))
        max_len = int(tr.get("max_len", EL2NProbeConfig.max_len))
        batch_size = int(tr.get("batch_size", EL2NProbeConfig.batch_size))
        lr = float(tr.get("lr", EL2NProbeConfig.lr))
        weight_decay_rate = float(tr.get("weight_decay_rate", EL2NProbeConfig.weight_decay_rate))
        max_grad_norm = float(tr.get("max_grad_norm", EL2NProbeConfig.max_grad_norm))
        warmup_ratio = float(tr.get("warmup_ratio", EL2NProbeConfig.warmup_ratio))
    except ImportError:
        # Lightweight fallback parser for simple key: value YAML configs
        def _extract(key: str, default: Any, cast: Callable[[str], Any]) -> Any:
            m = re.search(rf"^\s*{re.escape(key)}\s*:\s*([^\s#]+)", raw_text, re.MULTILINE)
            return cast(m.group(1)) if m else default

        model_name = _extract("model_name", EL2NProbeConfig.model_name, str)
        model_tag = _extract("model_tag", EL2NProbeConfig.model_tag, str)
        max_len = _extract("max_len", EL2NProbeConfig.max_len, int)
        batch_size = _extract("batch_size", EL2NProbeConfig.batch_size, int)
        lr = _extract("lr", EL2NProbeConfig.lr, float)
        weight_decay_rate = _extract("weight_decay_rate", EL2NProbeConfig.weight_decay_rate, float)
        max_grad_norm = _extract("max_grad_norm", EL2NProbeConfig.max_grad_norm, float)
        warmup_ratio = _extract("warmup_ratio", EL2NProbeConfig.warmup_ratio, float)

    if probe_epochs < 1:
        raise ValueError(f"probe_epochs must be >= 1, got {probe_epochs}")

    return EL2NProbeConfig(
        model_name=model_name,
        model_tag=model_tag,
        max_len=max_len,
        batch_size=batch_size,
        lr=lr,
        probe_epochs=int(probe_epochs),
        weight_decay_rate=weight_decay_rate,
        max_grad_norm=max_grad_norm,
        warmup_ratio=warmup_ratio,
    )


def softmax_logits(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax over 2D logits `(n_samples, n_classes)`."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"logits must be 2D with at least 2 classes, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits contain non-finite values")
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def compute_el2n_scores(
    probs_or_logits: np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    from_logits: bool = False,
) -> np.ndarray:
    """Compute per-instance EL2N scores: `||p(x) - one_hot(y)||_2`.

    Parameters
    ----------
    probs_or_logits : array-like of shape (n_samples, n_classes)
        Predicted class probabilities (default) or raw logits when `from_logits=True`.
    labels : array-like of shape (n_samples,)
        Integer ground-truth class indices in `[0, n_classes - 1]`.
    from_logits : bool, default=False
        If True, applies numerically stable softmax before computing the L2 norm.

    Returns
    -------
    scores : np.ndarray of shape (n_samples,), dtype float64
        Non-negative EL2N scores in `[0, sqrt(2)]` for valid probability vectors.
    """
    arr = np.asarray(probs_or_logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2D array with n_classes >= 2, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input predictions contain non-finite values")

    y = np.asarray(labels)
    if y.ndim != 1 or len(y) != arr.shape[0]:
        raise ValueError(f"labels length ({y.shape}) must match n_samples ({arr.shape[0]})")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"labels must be integer class indices, got dtype {y.dtype}")

    n_samples, n_classes = arr.shape
    if n_samples == 0:
        return np.empty(0, dtype=np.float64)
    if int(y.min()) < 0 or int(y.max()) >= n_classes:
        raise ValueError(f"labels must be in [0, {n_classes - 1}], got [{y.min()}, {y.max()}]")

    probs = softmax_logits(arr) if from_logits else arr.copy()
    diff = probs.copy()
    diff[np.arange(n_samples), y] -= 1.0
    return np.linalg.norm(diff, ord=2, axis=1)


def average_seed_scores(
    seed_scores: Sequence[np.ndarray] | Mapping[int, np.ndarray],
) -> np.ndarray:
    """Average EL2N score vectors across multiple probe seeds."""
    arrays = list(seed_scores.values()) if isinstance(seed_scores, Mapping) else list(seed_scores)
    if not arrays:
        raise ValueError("seed_scores must contain at least one seed array")
    stacked = [np.asarray(a, dtype=np.float64) for a in arrays]
    first_shape = stacked[0].shape
    if len(first_shape) != 1:
        raise ValueError(f"Each seed score array must be 1D, got shape {first_shape}")
    for i, arr in enumerate(stacked):
        if arr.shape != first_shape:
            raise ValueError(f"Seed {i} shape {arr.shape} != expected {first_shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Seed {i} contains non-finite scores")
    return np.mean(np.vstack(stacked), axis=0)


def select_top_el2n_indices(
    scores: np.ndarray,
    target_n_kept: int,
) -> np.ndarray:
    """Select the `target_n_kept` instances with the HIGHEST EL2N scores.

    Prunes the easiest instances (lowest EL2N). Ties are broken deterministically
    by smaller index, and the returned indices are sorted in ascending order.
    """
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"scores must be 1D, got shape {arr.shape}")
    n_samples = len(arr)
    if not np.all(np.isfinite(arr)):
        raise ValueError("scores contain non-finite values")
    if not isinstance(target_n_kept, (int, np.integer)) or isinstance(target_n_kept, bool):
        raise ValueError(f"target_n_kept must be an int, got {type(target_n_kept).__name__}")
    k = int(target_n_kept)
    if not 1 <= k <= n_samples:
        raise ValueError(f"target_n_kept must be in [1, {n_samples}], got {k}")

    # lexsort sorts by the last key first: primary = -scores (descending), secondary = index (ascending)
    order = np.lexsort((np.arange(n_samples), -arr))
    kept = np.sort(order[:k]).astype(np.int64)
    return kept


def score_summary(scores: np.ndarray, kept_indices: np.ndarray | None = None) -> dict[str, Any]:
    """Compact summary statistics of a fold's EL2N score distribution."""
    arr = np.asarray(scores, dtype=np.float64)
    out: dict[str, Any] = {
        "score_min": float(np.min(arr)),
        "score_p25": float(np.percentile(arr, 25)),
        "score_median": float(np.median(arr)),
        "score_mean": float(np.mean(arr)),
        "score_p75": float(np.percentile(arr, 75)),
        "score_max": float(np.max(arr)),
        "score_std": float(np.std(arr)),
    }
    if kept_indices is not None and len(kept_indices) > 0:
        kept_scores = arr[kept_indices]
        out["kept_score_min"] = float(np.min(kept_scores))
        out["kept_score_mean"] = float(np.mean(kept_scores))
        if len(kept_indices) < len(arr):
            mask = np.ones(len(arr), dtype=bool)
            mask[kept_indices] = False
            pruned_scores = arr[mask]
            out["pruned_score_max"] = float(np.max(pruned_scores))
            out["pruned_score_mean"] = float(np.mean(pruned_scores))
    return out


def _set_probe_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for a reproducible probe run."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_modernbert_el2n_probe(
    train_texts: Sequence[str],
    train_labels: Sequence[int] | np.ndarray,
    num_classes: int,
    seed: int,
    config: EL2NProbeConfig,
    device: str | None = None,
) -> np.ndarray:
    """Fine-tune a short ModernBERT probe on `train_texts` only and return EL2N scores.

    Uses the exact ModernBERT current-regime optimizer/scheduler hyperparameters from
    `atcBench/conf/model/modernbert.yaml` (AdamW with weight decay off bias/norm,
    linear warmup, grad clipping) for `config.probe_epochs` epochs on the fold's
    training set only (no test-fold access).
    """
    import torch
    from torch.optim import AdamW
    from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()

    _set_probe_seed(seed)
    dev = torch.device(device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu"))

    y_arr = np.asarray(train_labels, dtype=np.int64)
    if len(train_texts) != len(y_arr):
        raise ValueError(f"train_texts ({len(train_texts)}) != train_labels ({len(y_arr)})")

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        do_lower_case=False,
        max_length=config.max_len,
    )
    if config.model_tag in ("roberta", "bart"):
        tokenizer.add_prefix_space = True

    encodings = tokenizer(
        list(train_texts),
        truncation=True,
        padding="max_length",
        max_length=config.max_len,
    )

    class _EncodedDataset(Dataset):
        def __init__(self, enc, labels=None):
            self.enc = enc
            self.labels = labels
            self.n = len(enc["input_ids"])

        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx], dtype=torch.long) for k, v in self.enc.items()}
            if self.labels is not None:
                item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
            return item

        def __len__(self):
            return self.n

    train_ds = _EncodedDataset(encodings, y_arr)
    eval_ds = _EncodedDataset(encodings, labels=None)

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        sampler=RandomSampler(train_ds, generator=gen),
        batch_size=config.batch_size,
        drop_last=False,
    )
    eval_loader = DataLoader(
        eval_ds,
        sampler=SequentialSampler(eval_ds),
        batch_size=config.batch_size,
        drop_last=False,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=int(num_classes),
        torch_dtype=config.torch_dtype,
    )
    model.to(dev)

    # Match atcBench/src/model/slm.py build_optimizer(..., regime="current")
    no_decay = ("bias", "norm", "LayerNorm")
    named_params = list(model.named_parameters())
    optimizer = AdamW(
        [
            {
                "params": [p for n, p in named_params if not any(nd in n for nd in no_decay)],
                "weight_decay": config.weight_decay_rate,
            },
            {
                "params": [p for n, p in named_params if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ],
        lr=config.lr,
    )

    total_steps = max(1, len(train_loader) * config.probe_epochs)
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    try:
        for _epoch in range(config.probe_epochs):
            model.train()
            for batch in train_loader:
                batch = {k: v.to(dev) for k, v in batch.items()}
                outputs = model(**batch)
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        model.eval()
        all_logits: list[np.ndarray] = []
        with torch.no_grad():
            for batch in eval_loader:
                batch = {k: v.to(dev) for k, v in batch.items()}
                logits = model(**batch).logits
                all_logits.append(logits.detach().float().cpu().numpy())

        logits_np = np.concatenate(all_logits, axis=0)
        scores = compute_el2n_scores(logits_np, y_arr, from_logits=True)
    finally:
        del model, optimizer, scheduler
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    return scores


ProbeFn = Callable[
    [Sequence[str], Sequence[int] | np.ndarray, int, int, EL2NProbeConfig],
    np.ndarray,
]


def score_fold_el2n(
    train_texts: Sequence[str],
    train_labels: Sequence[int] | np.ndarray,
    num_classes: int,
    probe_seeds: Sequence[int],
    config: EL2NProbeConfig,
    *,
    probe_fn: ProbeFn | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Run EL2N probes across `probe_seeds` on one fold's training set and average scores.

    Parameters
    ----------
    train_texts : sequence of str
        Raw training documents of the current fold (MUST NOT include test documents).
    train_labels : sequence of int
        Encoded integer labels in `[0, num_classes - 1]` for `train_texts`.
    num_classes : int
        Total number of classes in the dataset.
    probe_seeds : sequence of int
        Seeds for independent short probe fine-tunings (default: `(1, 2, 3)`).
    config : EL2NProbeConfig
        Probe model and training hyperparameters.
    probe_fn : callable, optional
        Custom probe `(train_texts, train_labels, num_classes, seed, config) -> scores`.
        Defaults to `run_modernbert_el2n_probe` (inject a mock in CPU unit tests).
    device : str, optional
        PyTorch device passed to `run_modernbert_el2n_probe` when `probe_fn` is None.
    """
    seeds = [int(s) for s in probe_seeds]
    if not seeds:
        raise ValueError("probe_seeds must contain at least one seed")

    per_seed_scores: dict[int, np.ndarray] = {}
    per_seed_times: dict[int, float] = {}

    t_all = time.time()
    for seed in seeds:
        t0 = time.time()
        if probe_fn is not None:
            s_scores = np.asarray(
                probe_fn(train_texts, train_labels, int(num_classes), seed, config),
                dtype=np.float64,
            )
        else:
            s_scores = run_modernbert_el2n_probe(
                train_texts,
                train_labels,
                int(num_classes),
                seed,
                config,
                device=device,
            )
        elapsed = time.time() - t0
        if s_scores.shape != (len(train_texts),):
            raise ValueError(
                f"Probe seed {seed} returned shape {s_scores.shape}, expected ({len(train_texts)},)"
            )
        per_seed_scores[seed] = s_scores
        per_seed_times[seed] = elapsed

    mean_scores = average_seed_scores(per_seed_scores)
    total_time = time.time() - t_all
    return {
        "per_seed_scores": per_seed_scores,
        "mean_scores": mean_scores,
        "per_seed_times": per_seed_times,
        "total_probe_time": total_time,
    }


def save_fold_el2n_scores(
    scores_dir: str,
    fold: int,
    global_train_idxs: Sequence[int] | np.ndarray,
    train_labels: Sequence[int] | np.ndarray,
    per_seed_scores: Mapping[int, np.ndarray],
    mean_scores: np.ndarray,
    meta: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Persist raw per-fold EL2N scores to `.npz` (arrays) and `.json` (metadata/summary).

    Saving raw scores lets downstream analyses inspect or re-threshold any pruning rate
    without re-running GPU probes.
    """
    os.makedirs(scores_dir, exist_ok=True)
    npz_path = os.path.join(scores_dir, f"fold_{fold}_scores.npz")
    json_path = os.path.join(scores_dir, f"fold_{fold}_scores.json")

    arrays: dict[str, np.ndarray] = {
        "global_train_idxs": np.asarray(global_train_idxs, dtype=np.int64),
        "labels": np.asarray(train_labels, dtype=np.int64),
        "mean_scores": np.asarray(mean_scores, dtype=np.float64),
    }
    for seed, arr in sorted(per_seed_scores.items()):
        arrays[f"seed_{int(seed)}"] = np.asarray(arr, dtype=np.float64)
    np.savez_compressed(npz_path, **arrays)

    summary = {
        "fold": int(fold),
        "n_train": int(len(mean_scores)),
        "probe_seeds": [int(s) for s in sorted(per_seed_scores.keys())],
        "mean_scores_summary": score_summary(mean_scores),
        "per_seed_summary": {
            str(int(s)): score_summary(arr) for s, arr in sorted(per_seed_scores.items())
        },
        "npz_file": os.path.basename(npz_path),
    }
    if meta:
        summary["meta"] = meta

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return npz_path, json_path
