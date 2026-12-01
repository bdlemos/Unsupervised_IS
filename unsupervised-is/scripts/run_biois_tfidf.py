#!/usr/bin/env python3
"""Run biO-IS on per-fold TF-IDF (zero train/test leakage) + matched-rate random splits.

Plan D-R4 / G2 (SIGIR'27 revision response):
  - For each dataset and fold f in 0..folds-1, fits sklearn TfidfVectorizer strictly on
    the fold's training texts (never inspecting test texts).
  - Runs BIOIS(beta, theta, random_state=fold_random_state(seed, f)) on the sparse CSR
    TF-IDF matrix for each requested seed (default: 1, 2, 3), writing:
      <out>/selection/<dataset>/split_<folds>_biois-tfidf-seed<N>.pkl
      <out>/selection/<dataset>/split_<folds>_biois-tfidf-seed<N>_idxinfold.pkl
      <out>/selection/<dataset>/split_<folds>_biois-tfidf-seed<N>_params.json
      <out>/selection/<dataset>/saida_biois-tfidf-seed<N>.json
  - Also generates matched-rate uniform random removal splits keeping the exact per-fold
    kept count of biois-tfidf-seed<N> (independent reproducible RNG stream per (seed, fold)):
      <out>/selection/<dataset>/split_<folds>_rnd-matchbiois-tfidf-seed<N>.pkl
      <out>/selection/<dataset>/split_<folds>_rnd-matchbiois-tfidf-seed<N>_idxinfold.pkl
      <out>/selection/<dataset>/split_<folds>_rnd-matchbiois-tfidf-seed<N>_params.json
      <out>/selection/<dataset>/saida_rnd-matchbiois-tfidf-seed<N>.json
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
from sklearn.preprocessing import LabelEncoder

# Allow running directly as `python scripts/run_biois_tfidf.py` from unsupervised-is/
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SCRIPT_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.iSel.biois import BIOIS
from src.utils.general import checkpoint_splits, get_splits, translate_train_idxinfold
from src.utils.save_results import code_version, save_results, save_selection_params, to_jsonable

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

BIOIS_METHOD = "biois-tfidf"
RND_METHOD = "rnd-matchbiois-tfidf"


def fold_random_state(seed: int, fold: int, stream: int = 0) -> int:
    """Independent, reproducible 31-bit random_state for (seed, fold, stream)."""
    entropy = [int(seed), int(fold)] if stream == 0 else [int(seed), int(fold), int(stream)]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0] % (2**31 - 1))


def load_raw_texts_and_labels(dataset_dir: str) -> tuple[list[str], list[str]]:
    """Load texts.txt and score.txt using the exact convention of atcBench."""
    texts_path = os.path.join(dataset_dir, "texts.txt")
    scores_path = os.path.join(dataset_dir, "score.txt")
    if not os.path.isfile(texts_path):
        raise FileNotFoundError(f"texts.txt not found: {texts_path}")
    if not os.path.isfile(scores_path):
        raise FileNotFoundError(f"score.txt not found: {scores_path}")
    with open(texts_path, "r", encoding="utf-8") as fh:
        texts = [line.rstrip("\n") for line in fh]
    with open(scores_path, "r", encoding="utf-8") as fh:
        labels = [line.rstrip("\n") for line in fh]
    if len(texts) != len(labels):
        raise ValueError(f"Line count mismatch in {dataset_dir}: texts={len(texts)} != labels={len(labels)}")
    return texts, labels


def fit_fold_tfidf(
    train_texts: list[str],
    *,
    min_df: int = 1,
    max_features: int | None = None,
    sublinear_tf: bool = False,
):
    """Fit TfidfVectorizer strictly on a fold's training texts only (zero test leakage)."""
    vectorizer = TfidfVectorizer(
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
    )
    t0 = time.perf_counter()
    X_train = vectorizer.fit_transform(train_texts)
    elapsed = time.perf_counter() - t0
    return X_train, vectorizer, elapsed


def select_biois_tfidf_fold(
    X_train,
    y_train: np.ndarray,
    *,
    beta: float = 0.25,
    theta: float = 0.50,
    random_state: int | None = None,
):
    """Run BIOIS on a fold's sparse TF-IDF matrix and return (kept_local_idxs, selector, elapsed_s)."""
    selector = BIOIS(beta=beta, theta=theta, random_state=random_state)
    t0 = time.perf_counter()
    selector.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    return np.asarray(selector.sample_indices_, dtype=int), selector, elapsed


def select_matched_random_fold(n_train: int, keep_count: int, *, random_state: int):
    """Uniformly sample exactly `keep_count` local indices out of `n_train` without replacement."""
    if not 0 < keep_count <= n_train:
        raise ValueError(f"keep_count must be in [1, {n_train}], got {keep_count}")
    t0 = time.perf_counter()
    rng = np.random.RandomState(random_state)
    keep_idx = np.sort(rng.choice(n_train, size=int(keep_count), replace=False))
    elapsed = time.perf_counter() - t0
    return keep_idx, elapsed


def _output_paths(outputdir: str, folds: int, method_tag: str) -> dict[str, str]:
    idxinfold = os.path.join(outputdir, f"split_{folds}_{method_tag}_idxinfold.pkl")
    translated = os.path.join(outputdir, f"split_{folds}_{method_tag}.pkl")
    params = os.path.join(outputdir, f"split_{folds}_{method_tag}_params.json")
    saida_base = os.path.join(outputdir, f"saida_{method_tag}")
    saida_json = f"{saida_base}.json"
    return {
        "idxinfold": idxinfold,
        "translated": translated,
        "params": params,
        "saida_base": saida_base,
        "saida_json": saida_json,
    }


def _outputs_complete(paths: dict[str, str]) -> bool:
    return all(os.path.isfile(paths[k]) for k in ("idxinfold", "translated", "params", "saida_json"))


def _save_method_outputs(
    *,
    dataset: str,
    method: str,
    method_tag: str,
    seed: int,
    folds: int,
    outputdir: str,
    splits_df: pd.DataFrame,
    local_train_idxs_per_fold: list[list[int]],
    folds_record: list[dict],
    info: dict,
    start_time: str,
    extra_args_str: str,
) -> dict[str, str]:
    paths = _output_paths(outputdir, folds, method_tag)
    os.makedirs(outputdir, exist_ok=True)

    splits_to_save = {c: [] for c in splits_df.columns if c.endswith("idxs")}
    for f in range(folds):
        splits_to_save["test_idxs"].append(splits_df.loc[f].test_idxs)
        splits_to_save["train_idxs"].append(local_train_idxs_per_fold[f])

    splits_to_save_df = pd.DataFrame(data=splits_to_save)
    checkpoint_splits(splits_df=splits_to_save_df, filename=paths["idxinfold"])

    splits_translated = translate_train_idxinfold(splits_to_save_df, splits_df)
    checkpoint_splits(splits_df=splits_translated, filename=paths["translated"])

    # Mirror run_generateSplit.py args namespace expected by save_selection_params / save_results
    ns = SimpleNamespace(
        dataset=dataset,
        method=method,
        method_tag=method_tag,
        seed=seed,
        inputrep="tfidf",
        folds=folds,
        outputdir=outputdir,
        filename=paths["saida_base"],
        start_time=start_time,
        extra=extra_args_str,
    )
    with open(paths["saida_base"], "w", encoding="utf-8") as fh:
        fh.write(f"{method_tag}\n{extra_args_str}\n")

    save_selection_params(ns, folds_record)
    save_results(ns, info)
    return paths


def run_dataset(
    *,
    dataset: str,
    datain: str,
    out: str,
    folds: int = 10,
    seeds: list[int] | tuple[int, ...] = (1, 2, 3),
    beta: float = 0.25,
    theta: float = 0.50,
    min_df: int = 1,
    max_features: int | None = None,
    sublinear_tf: bool = False,
    generate_matched_random: bool = True,
    overwrite: bool = False,
) -> dict[str, dict[str, str]]:
    """Run per-fold TF-IDF biO-IS (+ matched random) for all seeds on one dataset."""
    dataset_dir = os.path.join(datain, dataset)
    split_path = os.path.join(dataset_dir, "splits", f"split_{folds}.pkl")
    if not os.path.isfile(split_path):
        raise FileNotFoundError(f"Base split not found: {split_path}")

    outputdir = os.path.join(out, "selection", dataset)
    os.makedirs(outputdir, exist_ok=True)

    # Determine which seeds still need work
    pending_seeds = []
    written: dict[str, dict[str, str]] = {}
    for seed in seeds:
        bio_tag = f"{BIOIS_METHOD}-seed{seed}"
        rnd_tag = f"{RND_METHOD}-seed{seed}"
        bio_paths = _output_paths(outputdir, folds, bio_tag)
        rnd_paths = _output_paths(outputdir, folds, rnd_tag)
        bio_done = _outputs_complete(bio_paths)
        rnd_done = (not generate_matched_random) or _outputs_complete(rnd_paths)
        if not overwrite and bio_done and rnd_done:
            logger.info(f"[SKIP] {dataset} seed={seed}: outputs already exist in {outputdir}")
            written[bio_tag] = bio_paths
            if generate_matched_random:
                written[rnd_tag] = rnd_paths
            continue
        pending_seeds.append(seed)

    if not pending_seeds:
        return written

    texts, labels = load_raw_texts_and_labels(dataset_dir)
    splits_df = get_splits(split_path)
    if len(splits_df) != folds:
        raise ValueError(f"{split_path} has {len(splits_df)} folds, expected {folds}")

    # Fit TF-IDF strictly on each fold's training texts once; reuse the deterministic
    # per-fold matrix across seeds while recording true per-fold TF-IDF time on each seed.
    fold_cache: list[dict] = []
    for f in range(folds):
        train_idxs = list(splits_df.loc[f].train_idxs)
        train_texts = [texts[i] for i in train_idxs]
        train_labels_raw = [labels[i] for i in train_idxs]
        y_train = LabelEncoder().fit_transform(train_labels_raw)
        X_train, vectorizer, tfidf_time = fit_fold_tfidf(
            train_texts,
            min_df=min_df,
            max_features=max_features,
            sublinear_tf=sublinear_tf,
        )
        fold_cache.append({
            "X_train": X_train,
            "y_train": y_train,
            "n_train": len(y_train),
            "vocab_size": len(vectorizer.vocabulary_),
            "tfidf_time": tfidf_time,
            "vectorizer_params": {
                "min_df": min_df,
                "max_features": max_features,
                "sublinear_tf": sublinear_tf,
            },
        })
        logger.info(
            f"[{dataset}] fold {f}: n_train={len(y_train)}, vocab={len(vectorizer.vocabulary_)}, "
            f"tfidf_time={tfidf_time:.3f}s"
        )

    for seed in pending_seeds:
        start_time = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        bio_tag = f"{BIOIS_METHOD}-seed{seed}"
        bio_local_idxs: list[list[int]] = []
        bio_folds_record: list[dict] = []
        bio_info = {
            "reducion": [],
            "time_for_reduce": [],
            "original_len": [],
            "reduced_len": [],
        }

        for f in range(folds):
            fc = fold_cache[f]
            rs = fold_random_state(seed, f, stream=0)
            kept_local, selector, bio_time = select_biois_tfidf_fold(
                fc["X_train"],
                fc["y_train"],
                beta=beta,
                theta=theta,
                random_state=rs,
            )
            t_len = fc["n_train"]
            s_len = int(len(kept_local))
            red = (t_len - s_len) / t_len
            total_time = fc["tfidf_time"] + bio_time

            sel_rec = selector.selection_record()
            # Drop large per-instance alpha array from params json to keep files compact
            sel_info = dict(sel_rec.get("selection", {}))
            sel_info.pop("fitted_alpha", None)
            sel_rec["selection"] = sel_info

            bio_folds_record.append({
                "fold": f,
                "n_train": t_len,
                "n_kept": s_len,
                "reduction": red,
                "time_seconds": total_time,
                "time_tfidf_seconds": fc["tfidf_time"],
                "time_biois_seconds": bio_time,
                "vocab_size": fc["vocab_size"],
                "vectorizer": fc["vectorizer_params"],
                "random_state": rs,
                **sel_rec,
            })
            bio_info["time_for_reduce"].append(total_time)
            bio_info["original_len"].append(t_len)
            bio_info["reduced_len"].append(s_len)
            bio_info["reducion"].append(red)
            bio_local_idxs.append(kept_local.tolist())

        extra_bio = (
            f"dataset={dataset} method={bio_tag} beta={beta} theta={theta} "
            f"seed={seed} inputrep=tfidf min_df={min_df} max_features={max_features} "
            f"sublinear_tf={sublinear_tf}"
        )
        bio_paths = _save_method_outputs(
            dataset=dataset,
            method=BIOIS_METHOD,
            method_tag=bio_tag,
            seed=seed,
            folds=folds,
            outputdir=outputdir,
            splits_df=splits_df,
            local_train_idxs_per_fold=bio_local_idxs,
            folds_record=bio_folds_record,
            info=bio_info,
            start_time=start_time,
            extra_args_str=extra_bio,
        )
        written[bio_tag] = bio_paths
        logger.info(
            f"[DONE] {dataset} / {bio_tag}: mean_red={np.mean(bio_info['reducion']):.2%}, "
            f"mean_time={np.mean(bio_info['time_for_reduce']):.3f}s"
        )

        if generate_matched_random:
            rnd_start = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
            rnd_tag = f"{RND_METHOD}-seed{seed}"
            rnd_local_idxs: list[list[int]] = []
            rnd_folds_record: list[dict] = []
            rnd_info = {
                "reducion": [],
                "time_for_reduce": [],
                "original_len": [],
                "reduced_len": [],
            }

            for f in range(folds):
                t_len = fold_cache[f]["n_train"]
                target_kept = int(bio_info["reduced_len"][f])
                rs_rnd = fold_random_state(seed, f, stream=1)
                kept_local, rnd_time = select_matched_random_fold(
                    t_len, target_kept, random_state=rs_rnd
                )
                s_len = int(len(kept_local))
                red = (t_len - s_len) / t_len

                rnd_folds_record.append({
                    "fold": f,
                    "n_train": t_len,
                    "n_kept": s_len,
                    "reduction": red,
                    "time_seconds": rnd_time,
                    "random_state": rs_rnd,
                    "params": {
                        "rate": "matched",
                        "selection": "global",
                        "keep_count": target_kept,
                        "random_state": rs_rnd,
                    },
                    "selection": {
                        "n_samples": t_len,
                        "n_kept": s_len,
                        "reduction": red,
                        "rate_rule": "matched",
                        "target_keep_count": target_kept,
                        "target_reduction": red,
                    },
                    "match": {
                        "reference": bio_tag,
                        "split": bio_paths["translated"],
                        "target_n_kept": target_kept,
                        "target_n_removed": t_len - target_kept,
                    },
                })
                rnd_info["time_for_reduce"].append(rnd_time)
                rnd_info["original_len"].append(t_len)
                rnd_info["reduced_len"].append(s_len)
                rnd_info["reducion"].append(red)
                rnd_local_idxs.append(kept_local.tolist())

            extra_rnd = (
                f"dataset={dataset} method={rnd_tag} reference={bio_tag} "
                f"seed={seed} inputrep=tfidf"
            )
            rnd_paths = _save_method_outputs(
                dataset=dataset,
                method=RND_METHOD,
                method_tag=rnd_tag,
                seed=seed,
                folds=folds,
                outputdir=outputdir,
                splits_df=splits_df,
                local_train_idxs_per_fold=rnd_local_idxs,
                folds_record=rnd_folds_record,
                info=rnd_info,
                start_time=rnd_start,
                extra_args_str=extra_rnd,
            )
            written[rnd_tag] = rnd_paths
            logger.info(
                f"[DONE] {dataset} / {rnd_tag}: mean_red={np.mean(rnd_info['reducion']):.2%}, "
                f"mean_time={np.mean(rnd_info['time_for_reduce']):.5f}s"
            )

    return written


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run biO-IS on per-fold TF-IDF (train-only fit) and matched-rate random removal."
    )
    parser.add_argument("-d", "--dataset", required=True, help="Dataset name under --datain")
    parser.add_argument(
        "--datain",
        default=os.environ.get("DATASETS_DIR", ""),
        help="Root directory holding <dataset>/{texts.txt,score.txt,splits/split_<folds>.pkl}",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Instance selection output root (writes to <out>/selection/<dataset>/)",
    )
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--theta", type=float, default=0.50)
    parser.add_argument("--min-df", type=int, default=1)
    parser.add_argument("--max-features", type=int, default=None)
    parser.add_argument("--sublinear-tf", action="store_true", default=False)
    parser.add_argument("--no-matched-random", action="store_true", default=False)
    parser.add_argument("--overwrite", action="store_true", default=False)
    args = parser.parse_args(argv)
    if not args.datain:
        parser.error("--datain is required (or set DATASETS_DIR)")
    return args


def main(argv=None):
    args = parse_args(argv)
    run_dataset(
        dataset=args.dataset,
        datain=args.datain,
        out=args.out,
        folds=args.folds,
        seeds=args.seeds,
        beta=args.beta,
        theta=args.theta,
        min_df=args.min_df,
        max_features=args.max_features,
        sublinear_tf=args.sublinear_tf,
        generate_matched_random=not args.no_matched_random,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
