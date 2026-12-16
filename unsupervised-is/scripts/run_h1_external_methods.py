#!/usr/bin/env python3
"""Plan H1 — Pod 2: External Published Data-Pruning Methods (SCDP + CCS).

Methods generated per dataset (8 controlled datasets x 10 folds):
  1. SCDP (Nguyen & He, COLING 2025 — Swift Cross-Dataset Pruning):
       - Per-fold L2-normalized TF-IDF on raw training texts (zero leakage).
       - Weiszfeld geometric median in TF-IDF space + Euclidean distances.
       - If target_keep_count <= 1500: keep farthest points ('farthest').
       - If target_keep_count >  1500: 50 equal-width distance strata with
         greedy-ascending uniform sampling ('stratified').
       - Generated at BOTH biO-IS exact fold counts ('h1-scdp-at-bio') and
         ESAE-IS exact fold counts ('h1-scdp-at-esae').
  2. CCS(EL2N, no hard cutoff) (Zheng et al., ICLR 2023):
       - Reuses exact saved G3 EL2N fold scores (fold_<f>_scores.npz),
         verifying 100% global_train_idxs equality with the outer fold.
       - 50 equal-width strata over [min(score), max(score)] with cutoff=0.0
         (no hard-example cutoff, per Plano v2 p. 2) and greedy-ascending
         uniform allocation to exact biO-IS fold count ('h1-ccs-el2n-at-bio').
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
import os
import socket
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SCRIPT_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.utils.general import get_data, get_splits

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

CONTROLLED_DATASETS = (
    "yelp_reviews",
    "trec",
    "webkb",
    "mpqa",
    "sst1",
    "reuters90",
    "ohsumed",
    "20ng",
)
REF_COUNTS_PATH = os.path.join(_SCRIPT_DIR, "h1_reference_counts.json")


def load_reference_counts(path: str = REF_COUNTS_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def stratified_ccs_select(
    scores: np.ndarray,
    target_keep_count: int,
    n_strata: int = 50,
    random_state: int = 42,
) -> tuple[np.ndarray, dict]:
    """Coverage-Centric Coreset Selection (Zheng et al., ICLR 2023) without hard cutoff.

    Partitions [min(scores), max(scores)] into n_strata equal-width bins and allocates
    target_keep_count across non-empty bins by sorting bins ascending in size and
    assigning min(bin_size, remaining_budget // remaining_bins) uniformly without
    replacement, guaranteeing exact cardinality == target_keep_count.
    """
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if not (0 < target_keep_count <= n):
        raise ValueError(f"target_keep_count={target_keep_count} out of range (0, {n}]")
    if target_keep_count == n:
        return np.arange(n, dtype=int), {"n_strata_nonempty": 1, "score_span": float(scores.max() - scores.min())}

    rng = np.random.RandomState(random_state)
    s_min, s_max = float(scores.min()), float(scores.max())
    span = s_max - s_min
    if span <= 0.0:
        kept = np.sort(rng.choice(n, size=target_keep_count, replace=False))
        return kept, {"n_strata_nonempty": 1, "score_span": 0.0}

    # Assign each point to an equal-width stratum in [0, n_strata - 1]
    bin_ids = np.floor((scores - s_min) / span * n_strata).astype(int)
    bin_ids = np.clip(bin_ids, 0, n_strata - 1)

    bins: list[np.ndarray] = []
    for b in range(n_strata):
        members = np.flatnonzero(bin_ids == b)
        if len(members) > 0:
            bins.append(members)

    # Sort non-empty strata by size ascending (Zheng et al., 2023 Algorithm 1)
    bins.sort(key=len)
    remaining_budget = int(target_keep_count)
    selected_parts: list[np.ndarray] = []
    leftover_pools: list[np.ndarray] = []

    for i, members in enumerate(bins):
        rem_bins = len(bins) - i
        quota = min(len(members), remaining_budget // rem_bins)
        if quota == len(members):
            selected_parts.append(members)
        elif quota > 0:
            chosen = rng.choice(members, size=quota, replace=False)
            selected_parts.append(chosen)
            mask = np.ones(len(members), dtype=bool)
            # Mark chosen indices via searchsorted on sorted members
            pos = np.searchsorted(members, np.sort(chosen))
            mask[pos] = False
            if np.any(mask):
                leftover_pools.append(members[mask])
        else:
            leftover_pools.append(members)
        remaining_budget -= quota

    if remaining_budget > 0:
        # Allocate final remainder uniformly across strata with remaining capacity
        avail = np.concatenate(leftover_pools)
        extra = rng.choice(avail, size=remaining_budget, replace=False)
        selected_parts.append(extra)

    kept = np.sort(np.concatenate(selected_parts)).astype(int)
    assert len(kept) == target_keep_count, f"Expected {target_keep_count}, got {len(kept)}"
    return kept, {"n_strata_nonempty": len(bins), "score_span": span}


def weiszfeld_geometric_median_sparse(X, max_iter: int = 30, tol: float = 1e-4, eps: float = 1e-8) -> tuple[np.ndarray, int]:
    """Compute geometric median of L2-normalized sparse TF-IDF matrix via Weiszfeld's algorithm."""
    # Row squared norms (all ~1.0 for L2-normalized TF-IDF, computed directly for generality)
    row_sq = np.asarray(X.multiply(X).sum(axis=1)).ravel()
    y = np.asarray(X.mean(axis=0)).ravel().astype(np.float64)
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        y_sq = float(np.dot(y, y))
        dots = np.asarray(X.dot(y)).ravel()
        dist_sq = np.maximum(row_sq - 2.0 * dots + y_sq, 0.0)
        dists = np.sqrt(dist_sq)
        weights = 1.0 / np.maximum(dists, eps)
        w_sum = float(weights.sum())
        y_new = np.asarray(X.T.dot(weights)).ravel() / w_sum
        step = float(np.linalg.norm(y_new - y))
        y = y_new
        if step < tol:
            break
    return y, iters


def scdp_select(
    texts_train: list[str],
    target_keep_count: int,
    threshold_farthest: int = 1500,
    n_strata: int = 50,
    random_state: int = 42,
) -> tuple[np.ndarray, dict]:
    """SCDP (Nguyen & He, COLING 2025): TF-IDF geometric median + farthest/stratified rule."""
    n = len(texts_train)
    if not (0 < target_keep_count <= n):
        raise ValueError(f"target_keep_count={target_keep_count} out of range (0, {n}]")
    vec = TfidfVectorizer(norm="l2", sublinear_tf=True)
    X = vec.fit_transform(texts_train)
    median, iters = weiszfeld_geometric_median_sparse(X)
    row_sq = np.asarray(X.multiply(X).sum(axis=1)).ravel()
    m_sq = float(np.dot(median, median))
    dots = np.asarray(X.dot(median)).ravel()
    dists = np.sqrt(np.maximum(row_sq - 2.0 * dots + m_sq, 0.0))

    if target_keep_count <= threshold_farthest:
        rule = "farthest"
        order = np.argsort(-dists, kind="mergesort")
        kept = np.sort(order[:target_keep_count]).astype(int)
        extra_info = {}
    else:
        rule = "stratified"
        kept, extra_info = stratified_ccs_select(dists, target_keep_count, n_strata=n_strata, random_state=random_state)

    assert len(kept) == target_keep_count
    info = {
        "rule_triggered": rule,
        "threshold_farthest": int(threshold_farthest),
        "weiszfeld_iters": int(iters),
        "vocab_size": int(X.shape[1]),
        "dist_min": float(dists.min()),
        "dist_median": float(np.median(dists)),
        "dist_max": float(dists.max()),
        **extra_info,
    }
    return kept, info


def _save_split_bundle(
    *,
    out_dir: str,
    dataset: str,
    method_tag: str,
    n_folds: int,
    folds_train_global: list[list[int]],
    folds_test_global: list[list[int]],
    folds_local_selected: list[list[int]],
    folds_params: list[dict],
) -> None:
    sel_dir = os.path.join(out_dir, "selection", dataset)
    os.makedirs(sel_dir, exist_ok=True)
    df_splits = pd.DataFrame(
        {"fold_id": list(range(n_folds)), "train_idxs": folds_train_global, "test_idxs": folds_test_global}
    )
    pkl_path = os.path.join(sel_dir, f"split_{n_folds}_{method_tag}.pkl")
    df_splits.to_pickle(pkl_path)
    pd.DataFrame({"fold_id": list(range(n_folds)), "train_idxs": folds_local_selected}).to_pickle(
        os.path.join(sel_dir, f"split_{n_folds}_{method_tag}_idxinfold.pkl")
    )
    with open(os.path.join(sel_dir, f"split_{n_folds}_{method_tag}_params.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "dataset": dataset,
                "method": method_tag,
                "n_folds": n_folds,
                "timestamp": datetime.now().isoformat(),
                "machine": socket.gethostname(),
                "folds": folds_params,
            },
            fh,
            indent=2,
        )
    with open(os.path.join(sel_dir, f"saida_{method_tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "dataset": dataset,
                "method": method_tag,
                "mean_reduction": float(np.mean([f["reduction"] for f in folds_params])),
                "mean_time_seconds": float(np.mean([f["time_seconds"] for f in folds_params])),
            },
            fh,
            indent=2,
        )
    logger.info(f"  saved {pkl_path} (mean red={100*np.mean([f['reduction'] for f in folds_params]):.1f}%)")


def run_scdp(datasets_dir: str, datasets: list[str], out_dir: str, n_folds: int = 10, overwrite: bool = False) -> None:
    ref_counts = load_reference_counts()
    for ds in datasets:
        with open(os.path.join(datasets_dir, ds, "texts.txt"), "r", encoding="utf-8") as fh:
            texts = [line.rstrip("\n") for line in fh]
        args = SimpleNamespace(dataset=ds, datasets_dir=datasets_dir, representation="jina-v5", folds=n_folds)
        X, y = get_data(args)
        splits = get_splits(args, X, y)

        for tag, count_key in (("h1-scdp-at-bio", "n_kept_biois"), ("h1-scdp-at-esae", "n_kept_esae_seed1")):
            pkl_path = os.path.join(out_dir, "selection", ds, f"split_{n_folds}_{tag}.pkl")
            if not overwrite and os.path.isfile(pkl_path):
                logger.info(f"[SCDP] {ds} {tag}: exists, skipping.")
                continue
            tr_g, te_g, loc_l, params = [], [], [], []
            for f in range(n_folds):
                tr_idx = np.asarray(splits.iloc[f]["train_idxs"], dtype=int)
                te_idx = np.asarray(splits.iloc[f]["test_idxs"], dtype=int)
                target_k = int(ref_counts[ds][count_key][f])
                fold_texts = [texts[i] for i in tr_idx]
                t0 = time.perf_counter()
                kept_local, info = scdp_select(fold_texts, target_keep_count=target_k, random_state=42 + f)
                dt = time.perf_counter() - t0
                tr_g.append(tr_idx[kept_local].tolist())
                te_g.append(te_idx.tolist())
                loc_l.append(kept_local.tolist())
                params.append({
                    "fold": f,
                    "n_train": int(len(tr_idx)),
                    "n_kept": int(len(kept_local)),
                    "target_keep_count": target_k,
                    "reduction": float(1.0 - len(kept_local) / len(tr_idx)),
                    "time_seconds": float(dt),
                    **info,
                })
            _save_split_bundle(
                out_dir=out_dir, dataset=ds, method_tag=tag, n_folds=n_folds,
                folds_train_global=tr_g, folds_test_global=te_g,
                folds_local_selected=loc_l, folds_params=params,
            )


def run_ccs_el2n(
    datasets_dir: str,
    datasets: list[str],
    el2n_scores_dir: str,
    out_dir: str,
    n_folds: int = 10,
    overwrite: bool = False,
) -> None:
    ref_counts = load_reference_counts()
    tag = "h1-ccs-el2n-at-bio"
    for ds in datasets:
        pkl_path = os.path.join(out_dir, "selection", ds, f"split_{n_folds}_{tag}.pkl")
        if not overwrite and os.path.isfile(pkl_path):
            logger.info(f"[CCS-EL2N] {ds}: exists, skipping.")
            continue
        args = SimpleNamespace(dataset=ds, datasets_dir=datasets_dir, representation="jina-v5", folds=n_folds)
        X, y = get_data(args)
        splits = get_splits(args, X, y)
        tr_g, te_g, loc_l, params = [], [], [], []
        for f in range(n_folds):
            tr_idx = np.asarray(splits.iloc[f]["train_idxs"], dtype=int)
            te_idx = np.asarray(splits.iloc[f]["test_idxs"], dtype=int)
            target_k = int(ref_counts[ds]["n_kept_biois"][f])
            npz_path = os.path.join(el2n_scores_dir, ds, f"fold_{f}_scores.npz")
            if not os.path.isfile(npz_path):
                raise FileNotFoundError(f"Saved EL2N scores missing: {npz_path}")
            npz = np.load(npz_path)
            saved_idxs = np.asarray(npz["global_train_idxs"], dtype=int)
            if not np.array_equal(saved_idxs, tr_idx):
                if set(saved_idxs.tolist()) != set(tr_idx.tolist()):
                    raise ValueError(f"{ds} fold {f}: EL2N global_train_idxs do not match outer fold!")
                # Align score order to tr_idx if permuted
                pos_map = {int(g): i for i, g in enumerate(saved_idxs)}
                scores = np.asarray([npz["mean_scores"][pos_map[int(g)]] for g in tr_idx], dtype=float)
            else:
                scores = np.asarray(npz["mean_scores"], dtype=float)

            t0 = time.perf_counter()
            kept_local, info = stratified_ccs_select(scores, target_keep_count=target_k, n_strata=50, random_state=42 + f)
            dt = time.perf_counter() - t0
            tr_g.append(tr_idx[kept_local].tolist())
            te_g.append(te_idx.tolist())
            loc_l.append(kept_local.tolist())
            params.append({
                "fold": f,
                "n_train": int(len(tr_idx)),
                "n_kept": int(len(kept_local)),
                "target_keep_count": target_k,
                "reduction": float(1.0 - len(kept_local) / len(tr_idx)),
                "time_seconds": float(dt),
                "ccs_variant": "CCS(EL2N, no_hard_cutoff, n_strata=50)",
                "reused_el2n_scores": npz_path,
                **info,
            })
        _save_split_bundle(
            out_dir=out_dir, dataset=ds, method_tag=tag, n_folds=n_folds,
            folds_train_global=tr_g, folds_test_global=te_g,
            folds_local_selected=loc_l, folds_params=params,
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["scdp", "ccs", "all"])
    ap.add_argument("--datasets", default=",".join(CONTROLLED_DATASETS))
    ap.add_argument("--datasets-dir", required=True)
    ap.add_argument("--el2n-scores-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if args.mode in ("scdp", "all"):
        run_scdp(args.datasets_dir, ds_list, args.out_dir, n_folds=args.folds, overwrite=args.overwrite)
    if args.mode in ("ccs", "all"):
        if not args.el2n_scores_dir:
            raise ValueError("--el2n-scores-dir is required for mode=ccs/all")
        run_ccs_el2n(args.datasets_dir, ds_list, args.el2n_scores_dir, args.out_dir, n_folds=args.folds, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
