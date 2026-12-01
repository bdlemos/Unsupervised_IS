"""CLI runner for EL2N instance selection matched to a reference selector's per-fold count.

For each dataset and fold:
  1. Loads raw texts (`texts.txt`), labels (`score.txt`), and base folds (`splits/split_<F>.pkl`).
  2. Reads the reference selector's per-fold kept count from
     `<match-dir>/<dataset>/split_<F>_<reference>.pkl` (default reference: `biois`),
     verifying every kept index belongs to the fold's training set.
  3. Runs `probe_seeds` short ModernBERT fine-tuning probes (`probe_epochs=2` by default)
     STRICTLY on the fold's training set (zero test-fold leakage).
  4. Saves raw per-fold EL2N scores (`scores/<dataset>/fold_<f>_scores.{npz,json}`) so
     alternative pruning rates can be evaluated without re-running GPU probes.
  5. Selects the top-`target_n_kept` instances (highest EL2N scores) and writes:
       - `selection/<dataset>/split_<F>_<method_tag>_idxinfold.pkl`
       - `selection/<dataset>/split_<F>_<method_tag>.pkl`
       - `selection/<dataset>/split_<F>_<method_tag>_params.json`
       - `selection/<dataset>/saida_<method_tag>.json`
     Optionally (`--save-per-seed`), also writes per-seed selections tagged
     `<method_tag>-seed<N>` from the same probe runs without extra GPU work.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import pickle
import socket
import subprocess
import sys
import time
from datetime import datetime
from typing import Any, Sequence

import numpy as np
import pandas as pd

# Allow running directly as `python3 scripts/run_el2n_selection.py`
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SCRIPT_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.iSel.el2n import (  # noqa: E402
    EL2NProbeConfig,
    ProbeFn,
    load_probe_config_from_yaml,
    save_fold_el2n_scores,
    score_fold_el2n,
    score_summary,
    select_top_el2n_indices,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return repr(obj)


def _code_version() -> dict[str, Any]:
    if os.environ.get("GIT_COMMIT"):
        return {"commit": os.environ["GIT_COMMIT"], "dirty": None}
    try:
        commit = subprocess.check_output(
            ["git", "-C", _ROOT_DIR, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", _ROOT_DIR, "status", "--porcelain", "--untracked-files=no"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def parse_probe_seeds(raw: str | Sequence[int]) -> list[int]:
    """Parse probe seeds from space/comma-separated string or sequence of ints."""
    if isinstance(raw, str):
        tokens = [t for t in raw.replace(",", " ").split() if t]
        seeds = [int(t) for t in tokens]
    else:
        seeds = [int(s) for s in raw]
    if not seeds:
        raise ValueError("At least one probe seed is required")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate probe seeds are not allowed: {seeds}")
    return seeds


def load_raw_dataset(dataset_dir: str) -> tuple[list[str], np.ndarray, list[str]]:
    """Load raw `texts.txt` and `score.txt` matching `atcBench/src/utils/utils.py:get_data_from_biois`."""
    texts_path = os.path.join(dataset_dir, "texts.txt")
    scores_path = os.path.join(dataset_dir, "score.txt")
    if not os.path.isfile(texts_path):
        raise FileNotFoundError(f"texts.txt not found: {texts_path}")
    if not os.path.isfile(scores_path):
        raise FileNotFoundError(f"score.txt not found: {scores_path}")

    with open(texts_path, "r", encoding="utf-8") as fh:
        texts = [line.rstrip("\n") for line in fh]
    with open(scores_path, "r", encoding="utf-8") as fh:
        raw_labels = [line.rstrip("\n") for line in fh]

    if len(texts) != len(raw_labels):
        raise ValueError(f"Mismatch between texts ({len(texts)}) and labels ({len(raw_labels)}) in {dataset_dir}")

    # Deterministic lexicographical label encoding identical to sklearn LabelEncoder().fit(sorted(set(labels)))
    classes = sorted(set(raw_labels))
    label_to_id = {lbl: idx for idx, lbl in enumerate(classes)}
    encoded = np.array([label_to_id[lbl] for lbl in raw_labels], dtype=np.int64)
    return texts, encoded, classes


def load_reference_keep_counts(
    match_dir: str,
    dataset: str,
    folds: int,
    reference: str,
    base_splits: pd.DataFrame,
) -> tuple[list[int], str]:
    """Read exact per-fold kept counts from `<match_dir>/<dataset>/split_<folds>_<reference>.pkl`."""
    if not match_dir:
        raise FileNotFoundError(
            f"Matching '{reference}' requires --match-dir or MATCH_SELECTION_DIR "
            f"pointing to <dataset>/split_{folds}_{reference}.pkl"
        )
    ref_path = os.path.join(match_dir, dataset, f"split_{folds}_{reference}.pkl")
    if not os.path.isfile(ref_path):
        raise FileNotFoundError(f"Reference split not found: {ref_path}")

    ref_df = pd.read_pickle(ref_path)
    if len(ref_df) != folds:
        raise ValueError(f"{ref_path} has {len(ref_df)} folds, expected {folds}")

    counts: list[int] = []
    for f in range(folds):
        kept = set(np.asarray(ref_df.iloc[f]["train_idxs"]).tolist())
        train = set(np.asarray(base_splits.loc[f].train_idxs).tolist())
        if not kept <= train:
            raise ValueError(
                f"{ref_path} fold {f}: {len(kept - train)} kept indices are not in the fold's "
                f"training set; the reference was selected on different folds"
            )
        counts.append(len(kept))
    return counts, ref_path


def _translate_idxinfold(is_splits: pd.DataFrame, base_splits: pd.DataFrame) -> pd.DataFrame:
    translated = copy.deepcopy(is_splits)
    for f in range(len(translated)):
        old_train = list(base_splits.loc[f].train_idxs)
        new_local = list(is_splits.loc[f].train_idxs)
        translated.at[f, "train_idxs"] = [old_train[i] for i in new_local]
    return translated


def _write_selection_artifacts(
    *,
    selection_dir: str,
    dataset: str,
    folds: int,
    method: str,
    method_tag: str,
    seed: int | None,
    base_splits: pd.DataFrame,
    local_train_idxs_per_fold: list[list[int]],
    folds_record: list[dict[str, Any]],
    info: dict[str, list[Any]],
    hiperparams_str: str,
    started_at: str,
) -> dict[str, str]:
    """Write split pkls, `_params.json`, and `saida_<method_tag>.json` matching run_generateSplit.py."""
    os.makedirs(selection_dir, exist_ok=True)
    idxinfold_path = os.path.join(selection_dir, f"split_{folds}_{method_tag}_idxinfold.pkl")
    translated_path = os.path.join(selection_dir, f"split_{folds}_{method_tag}.pkl")
    params_path = os.path.join(selection_dir, f"split_{folds}_{method_tag}_params.json")
    saida_base = os.path.join(selection_dir, f"saida_{method_tag}")
    saida_json_path = f"{saida_base}.json"

    splits_to_save = pd.DataFrame(
        {
            "train_idxs": local_train_idxs_per_fold,
            "test_idxs": [list(base_splits.loc[f].test_idxs) for f in range(folds)],
        }
    )
    with open(idxinfold_path, "wb") as fh:
        pickle.dump(splits_to_save, fh)

    translated_df = _translate_idxinfold(splits_to_save, base_splits)
    with open(translated_path, "wb") as fh:
        pickle.dump(translated_df, fh)

    # Final leakage sanity assertion on translated global indices
    for f in range(folds):
        kept_global = set(translated_df.loc[f].train_idxs)
        base_train = set(base_splits.loc[f].train_idxs)
        base_test = set(base_splits.loc[f].test_idxs)
        assert kept_global <= base_train, f"Fold {f}: kept indices not subset of base train"
        assert kept_global.isdisjoint(base_test), f"Fold {f}: test-fold leakage detected!"

    reductions = [r["reduction"] for r in folds_record]
    times = [r["time_seconds"] for r in folds_record]
    params_payload = {
        "schema_version": 1,
        "dataset": dataset,
        "method": method,
        "method_tag": method_tag,
        "seed": seed,
        "inputrep": "raw",
        "n_folds": folds,
        "code": _code_version(),
        "machine": socket.gethostname(),
        "started_at": started_at,
        "finished_at": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        "summary": {
            "reduction_mean": float(np.mean(reductions)),
            "reduction_std": float(np.std(reductions)),
            "time_mean_seconds": float(np.mean(times)),
        },
        "folds": folds_record,
    }
    with open(params_path, "w", encoding="utf-8") as fh:
        json.dump(_to_jsonable(params_payload), fh, indent=2)

    info_out = dict(info)
    info_out["time_mean"] = float(np.mean(info["time_for_reduce"]))
    info_out["reduction_mean"] = float(np.mean(info["reducion"]))
    info_out["reduced_len_mean"] = float(np.mean(info["reduced_len"]))
    info_out["original_len_mean"] = float(np.mean(info["original_len"]))

    saida_payload = {
        "hiperparams": hiperparams_str,
        "dataset": dataset,
        "method": method_tag,
        "info": info_out,
        "machine": socket.gethostname(),
    }
    with open(saida_json_path, "w", encoding="utf-8") as fh:
        json.dump(_to_jsonable(saida_payload), fh, indent=4)

    return {
        "idxinfold_pkl": idxinfold_path,
        "split_pkl": translated_path,
        "params_json": params_path,
        "saida_json": saida_json_path,
    }


def run_dataset_el2n(
    *,
    dataset: str,
    datain: str,
    out: str,
    match_dir: str,
    config: EL2NProbeConfig,
    probe_seeds: Sequence[int] = (1, 2, 3),
    folds: int = 10,
    reference: str = "biois",
    method_tag: str = "el2n-matchbiois",
    mode: str = "avg",
    save_per_seed: bool = False,
    overwrite: bool = False,
    device: str | None = None,
    probe_fn: ProbeFn | None = None,
) -> dict[str, Any]:
    """Run EL2N selection for all folds of one dataset and write all standard artifacts."""
    if mode != "avg":
        raise ValueError(f"Unsupported mode {mode!r}; expected 'avg'")

    seeds = parse_probe_seeds(probe_seeds)
    selection_dir = os.path.join(out, "selection", dataset)
    scores_dir = os.path.join(out, "scores", dataset)

    primary_pkl = os.path.join(selection_dir, f"split_{folds}_{method_tag}.pkl")
    primary_saida = os.path.join(selection_dir, f"saida_{method_tag}.json")
    if os.path.isfile(primary_pkl) and os.path.isfile(primary_saida) and not overwrite:
        logger.info(f"[SKIP] {dataset} / {method_tag} already exists in {selection_dir}. Use --overwrite to recompute.")
        return {"skipped": True, "dataset": dataset, "method_tag": method_tag}

    started_at = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
    dataset_dir = os.path.join(datain, dataset)
    texts, encoded_labels, classes = load_raw_dataset(dataset_dir)
    num_classes = len(classes)

    base_splits_path = os.path.join(dataset_dir, "splits", f"split_{folds}.pkl")
    if not os.path.isfile(base_splits_path):
        raise FileNotFoundError(f"Base splits not found: {base_splits_path}")
    with open(base_splits_path, "rb") as fh:
        base_splits = pickle.load(fh)

    keep_counts, ref_path = load_reference_keep_counts(match_dir, dataset, folds, reference, base_splits)
    logger.info(
        f"[EL2N] dataset={dataset} | classes={num_classes} | folds={folds} | "
        f"probe_epochs={config.probe_epochs} | probe_seeds={seeds} | match={reference} ({ref_path})"
    )

    avg_local_idxs: list[list[int]] = []
    avg_folds_record: list[dict[str, Any]] = []
    avg_info: dict[str, list[Any]] = {
        "reducion": [],
        "time_for_reduce": [],
        "original_len": [],
        "reduced_len": [],
    }

    per_seed_local_idxs: dict[int, list[list[int]]] = {s: [] for s in seeds}
    per_seed_folds_record: dict[int, list[dict[str, Any]]] = {s: [] for s in seeds}
    per_seed_info: dict[int, dict[str, list[Any]]] = {
        s: {"reducion": [], "time_for_reduce": [], "original_len": [], "reduced_len": []}
        for s in seeds
    }

    for f in range(folds):
        train_idxs = list(base_splits.loc[f].train_idxs)
        test_idxs = list(base_splits.loc[f].test_idxs)
        if not set(train_idxs).isdisjoint(set(test_idxs)):
            raise ValueError(f"{dataset} fold {f}: train_idxs and test_idxs overlap in base split!")

        # Strictly slice training documents ONLY — test_idxs never touch the probe.
        train_texts = [texts[i] for i in train_idxs]
        train_labels = encoded_labels[train_idxs]
        n_train = len(train_idxs)
        target_k = keep_counts[f]

        logger.info(f"  [fold {f}/{folds - 1}] n_train={n_train} | target_n_kept={target_k} ({1 - target_k / n_train:.2%} red.)")
        t_fold = time.time()
        probe_out = score_fold_el2n(
            train_texts=train_texts,
            train_labels=train_labels,
            num_classes=num_classes,
            probe_seeds=seeds,
            config=config,
            probe_fn=probe_fn,
            device=device,
        )
        mean_scores = probe_out["mean_scores"]
        per_seed_scores = probe_out["per_seed_scores"]
        per_seed_times = probe_out["per_seed_times"]

        kept_local = select_top_el2n_indices(mean_scores, target_k)
        elapsed_fold = time.time() - t_fold

        save_fold_el2n_scores(
            scores_dir=scores_dir,
            fold=f,
            global_train_idxs=train_idxs,
            train_labels=train_labels,
            per_seed_scores=per_seed_scores,
            mean_scores=mean_scores,
            meta={
                "dataset": dataset,
                "reference": reference,
                "target_n_kept": target_k,
                "probe_config": config.to_dict(),
            },
        )

        n_kept = int(len(kept_local))
        reduction = float((n_train - n_kept) / n_train)
        avg_local_idxs.append(kept_local.tolist())
        avg_info["original_len"].append(n_train)
        avg_info["reduced_len"].append(n_kept)
        avg_info["reducion"].append(reduction)
        avg_info["time_for_reduce"].append(elapsed_fold)
        avg_folds_record.append(
            {
                "fold": f,
                "n_train": n_train,
                "n_kept": n_kept,
                "reduction": reduction,
                "time_seconds": elapsed_fold,
                "match": {
                    "reference": reference,
                    "split": ref_path,
                    "target_n_kept": target_k,
                    "target_n_removed": n_train - target_k,
                },
                "el2n": {
                    "mode": mode,
                    "probe_epochs": config.probe_epochs,
                    "probe_seeds": seeds,
                    "per_seed_times": {str(s): float(per_seed_times[s]) for s in seeds},
                    "model_name": config.model_name,
                    **score_summary(mean_scores, kept_local),
                },
            }
        )

        if save_per_seed:
            for s in seeds:
                t_sel = time.time()
                s_kept = select_top_el2n_indices(per_seed_scores[s], target_k)
                s_time = float(per_seed_times[s] + (time.time() - t_sel))
                s_n_kept = int(len(s_kept))
                s_red = float((n_train - s_n_kept) / n_train)
                per_seed_local_idxs[s].append(s_kept.tolist())
                per_seed_info[s]["original_len"].append(n_train)
                per_seed_info[s]["reduced_len"].append(s_n_kept)
                per_seed_info[s]["reducion"].append(s_red)
                per_seed_info[s]["time_for_reduce"].append(s_time)
                per_seed_folds_record[s].append(
                    {
                        "fold": f,
                        "n_train": n_train,
                        "n_kept": s_n_kept,
                        "reduction": s_red,
                        "time_seconds": s_time,
                        "match": {
                            "reference": reference,
                            "split": ref_path,
                            "target_n_kept": target_k,
                            "target_n_removed": n_train - target_k,
                        },
                        "el2n": {
                            "mode": "single_seed",
                            "probe_epochs": config.probe_epochs,
                            "probe_seed": s,
                            "model_name": config.model_name,
                            **score_summary(per_seed_scores[s], s_kept),
                        },
                    }
                )

    hiper_str = json.dumps(
        {
            "dataset": dataset,
            "method_tag": method_tag,
            "mode": mode,
            "reference": reference,
            "probe_seeds": seeds,
            "probe_config": config.to_dict(),
        },
        sort_keys=True,
    )

    written = {
        method_tag: _write_selection_artifacts(
            selection_dir=selection_dir,
            dataset=dataset,
            folds=folds,
            method=method_tag,
            method_tag=method_tag,
            seed=None,
            base_splits=base_splits,
            local_train_idxs_per_fold=avg_local_idxs,
            folds_record=avg_folds_record,
            info=avg_info,
            hiperparams_str=hiper_str,
            started_at=started_at,
        )
    }

    if save_per_seed:
        for s in seeds:
            s_tag = f"{method_tag}-seed{s}"
            written[s_tag] = _write_selection_artifacts(
                selection_dir=selection_dir,
                dataset=dataset,
                folds=folds,
                method=method_tag,
                method_tag=s_tag,
                seed=s,
                base_splits=base_splits,
                local_train_idxs_per_fold=per_seed_local_idxs[s],
                folds_record=per_seed_folds_record[s],
                info=per_seed_info[s],
                hiperparams_str=hiper_str,
                started_at=started_at,
            )

    logger.info(
        f"[EL2N DONE] {dataset}: mean reduction={np.mean(avg_info['reducion']):.2%}, "
        f"mean time={np.mean(avg_info['time_for_reduce']):.1f}s/fold"
    )
    return {
        "skipped": False,
        "dataset": dataset,
        "method_tag": method_tag,
        "scores_dir": scores_dir,
        "written": written,
    }


def build_parser() -> argparse.ArgumentParser:
    default_yaml = os.path.abspath(
        os.path.join(_ROOT_DIR, "..", "atcBench", "conf", "model", "modernbert.yaml")
    )
    parser = argparse.ArgumentParser(
        description="Run EL2N instance selection matched to biO-IS's per-fold kept count."
    )
    parser.add_argument("-d", "--dataset", type=str, default="", help="Single dataset name")
    parser.add_argument(
        "--datasets",
        type=str,
        default="",
        help="Comma-separated dataset names (alternative to --dataset)",
    )
    parser.add_argument("--datain", type=str, required=True, help="Datasets root directory")
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output instance_selection root (writes selection/<ds>/ and scores/<ds>/)",
    )
    parser.add_argument(
        "--match-dir",
        type=str,
        default=os.environ.get("MATCH_SELECTION_DIR", ""),
        help="Reference selection root containing <dataset>/split_<folds>_<reference>.pkl",
    )
    parser.add_argument("--reference", type=str, default="biois", help="Reference selector name (default: biois)")
    parser.add_argument("--folds", type=int, default=10, help="Number of CV folds (default: 10)")
    parser.add_argument(
        "--method-tag",
        type=str,
        default="el2n-matchbiois",
        help="Output method tag (default: el2n-matchbiois)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="avg",
        choices=("avg",),
        help="EL2N aggregation mode across probe seeds (default: avg)",
    )
    parser.add_argument(
        "--probe-epochs",
        type=int,
        default=2,
        help="Number of probe fine-tuning epochs per seed (default: 2)",
    )
    parser.add_argument(
        "--probe-seeds",
        type=str,
        default="1 2 3",
        help="Space- or comma-separated probe seeds (default: '1 2 3')",
    )
    parser.add_argument(
        "--model-config",
        type=str,
        default=default_yaml,
        help="Path to atcBench model YAML (default: atcBench/conf/model/modernbert.yaml)",
    )
    parser.add_argument(
        "--save-per-seed",
        action="store_true",
        help="Also save individual per-seed splits (<method-tag>-seed<N>) alongside averaged EL2N",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing EL2N split files",
    )
    parser.add_argument("--device", type=str, default=None, help="Optional torch device override")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    datasets: list[str] = []
    if args.dataset:
        datasets.append(args.dataset.strip())
    if args.datasets:
        datasets.extend(d.strip() for d in args.datasets.split(",") if d.strip())
    # Deduplicate preserving order
    datasets = list(dict.fromkeys(datasets))
    if not datasets:
        parser.error("Provide --dataset or --datasets")

    config = load_probe_config_from_yaml(args.model_config, probe_epochs=args.probe_epochs)
    seeds = parse_probe_seeds(args.probe_seeds)

    for ds in datasets:
        run_dataset_el2n(
            dataset=ds,
            datain=args.datain,
            out=args.out,
            match_dir=args.match_dir,
            config=config,
            probe_seeds=seeds,
            folds=args.folds,
            reference=args.reference,
            method_tag=args.method_tag,
            mode=args.mode,
            save_per_seed=args.save_per_seed,
            overwrite=args.overwrite,
            device=args.device,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
