#!/usr/bin/env python3
"""Generate P2 class-quota and proportional random controls (Q-B, Q-E, P).

Plano V5 (SIGIR 2027, pages 2-4):
  - Reuses the exact 10 outer folds and saved selections of biO-IS (Jina-v5, 1 run/fold)
    and ESAE-IS (fx-entropy-re-seed{1,2,3}, 3 seeds/fold) on the 8 controlled datasets.
  - Supports three selectable arms (--arms QB,QE,P):
      * QB (p2-qb-seed{1,2,3}): 3 independent uniform draws without replacement within
        each class from the full outer training fold reproducing the exact per-class
        counts of split_<folds>_biois.pkl in that fold (including zero-count classes).
      * QE (p2-qe-seed{1,2,3}): for each seed s in seeds, 1 uniform draw without
        replacement within each class from the full outer training fold reproducing the
        exact per-class counts of split_<folds>_fx-entropy-re-seed{s}.pkl in that fold
        (including zero-count classes).
      * P (p2-prop-bio-seed{1,2,3}): 3 independent uniform draws without replacement
        within each class preserving the original outer training fold class proportions
        at biO-IS's total kept count n_kept, allocating remainders by exact largest
        remainder with tie-breaking by ascending class ID, recording zeros without
        imposing a minimum quota.
  - Computes and stores in split_<folds>_<method_tag>_params.json per fold:
      * seed, random_state, original per-class counts, target and realized per-class
        counts, zero-count classes, and the pre-selection lower-quartile rare-class list
        (sort the K classes present in outer train by ascending frequency, take position
        ceil(K/4) 1-indexed, and include all classes with frequency <= that cutoff).
  - Writes standard split_<folds>_<method_tag>.pkl, _idxinfold.pkl, _params.json,
    and saida_<method_tag>.json under <out>/selection/<dataset>/.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import logging
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Allow running directly as `python scripts/run_p2_class_quotas.py` from unsupervised-is/
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SCRIPT_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.utils.general import checkpoint_splits, get_splits, translate_train_idxinfold
from src.utils.save_results import save_results, save_selection_params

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

ARM_SPECS = {
    "QB": {"method": "p2-qb", "stream": 101},
    "QE": {"method": "p2-qe", "stream": 102},
    "P": {"method": "p2-prop-bio", "stream": 103},
}


def fold_random_state(seed: int, fold: int, stream: int) -> int:
    """Independent, reproducible 31-bit random_state for (seed, fold, stream)."""
    entropy = [int(seed), int(fold), int(stream)]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0] % (2**31 - 1))


def load_labels(dataset_dir: str) -> tuple[list[str], np.ndarray, list[str]]:
    """Load score.txt and encode labels identically to atcBench (sorted unique strings)."""
    scores_path = os.path.join(dataset_dir, "score.txt")
    if not os.path.isfile(scores_path):
        raise FileNotFoundError(f"score.txt not found: {scores_path}")
    with open(scores_path, "r", encoding="utf-8") as fh:
        raw_labels = [line.rstrip("\n") for line in fh]
    encoder = LabelEncoder().fit(sorted(set(raw_labels)))
    encoded = encoder.transform(raw_labels).astype(int)
    class_names = [str(c) for c in encoder.classes_]
    return raw_labels, encoded, class_names


def compute_lower_quartile_rare_classes(
    orig_class_counts: dict[int, int],
    class_names: list[str] | None = None,
) -> dict:
    """Compute the pre-selection lower-quartile rare-class set on an outer training fold.

    Plano V5 (p. 4):
      - Sort the K classes present in the original outer training fold (count > 0)
        by ascending frequency.
      - Take position ceil(K / 4) (1-indexed) and use its frequency as the cutoff.
      - Include all present classes with frequency <= cutoff (so ties at the cutoff
        enter together).
      - Flag if the cutoff includes all K classes (does not distinguish rarity).
    """
    present = [(int(c), int(cnt)) for c, cnt in orig_class_counts.items() if int(cnt) > 0]
    k_present = len(present)
    if k_present == 0:
        return {
            "k_present": 0,
            "cutoff_position_1idx": 0,
            "cutoff_frequency": 0,
            "rare_class_ids": [],
            "rare_class_labels": [],
            "all_classes_included": True,
        }

    present.sort(key=lambda item: (item[1], item[0]))
    cutoff_pos = int(math.ceil(k_present / 4))
    cutoff_freq = present[cutoff_pos - 1][1]
    rare_ids = sorted(c for c, cnt in present if cnt <= cutoff_freq)
    rare_labels = [class_names[c] for c in rare_ids] if class_names is not None else [str(c) for c in rare_ids]

    return {
        "k_present": k_present,
        "cutoff_position_1idx": cutoff_pos,
        "cutoff_frequency": int(cutoff_freq),
        "rare_class_ids": rare_ids,
        "rare_class_labels": rare_labels,
        "all_classes_included": len(rare_ids) == k_present,
    }


def compute_proportional_quotas(
    orig_class_counts: dict[int, int],
    n_kept: int,
) -> dict[int, int]:
    """Allocate `n_kept` slots proportionally to `orig_class_counts` via largest remainder.

    Uses exact integer arithmetic (`(n_kept * count_c) // n_train` and remainder
    `(n_kept * count_c) % n_train`) to avoid floating-point tie ambiguity.
    Tie-breaking is strictly by ascending class ID. Zero quotas are preserved
    without imposing any minimum quota.
    """
    present = {int(c): int(cnt) for c, cnt in orig_class_counts.items() if int(cnt) > 0}
    n_train = sum(present.values())
    if n_kept < 0 or n_kept > n_train:
        raise ValueError(f"n_kept must be in [0, {n_train}], got {n_kept}")
    if n_train == 0:
        return {}

    quotas: dict[int, int] = {}
    remainders: list[tuple[int, int]] = []
    for c in sorted(present):
        num = n_kept * present[c]
        q = num // n_train
        r = num % n_train
        quotas[c] = int(q)
        remainders.append((int(r), int(c)))

    leftover = int(n_kept - sum(quotas.values()))
    if leftover > 0:
        # Largest remainder first; ties broken by ascending class ID
        remainders.sort(key=lambda item: (-item[0], item[1]))
        assigned = 0
        for _, c in remainders:
            if assigned == leftover:
                break
            if quotas[c] < present[c]:
                quotas[c] += 1
                assigned += 1
        if assigned != leftover:
            raise RuntimeError(f"Failed to allocate all {leftover} remainder slots (assigned {assigned})")

    assert sum(quotas.values()) == n_kept
    return quotas


def sample_by_class_quotas(
    y_train: np.ndarray,
    target_quotas: dict[int, int],
    *,
    random_state: int,
) -> tuple[np.ndarray, dict[int, int], float]:
    """Uniformly sample without replacement within each class to match `target_quotas`.

    Returns `(sorted_local_indices, realized_counts, elapsed_seconds)`.
    """
    t0 = time.perf_counter()
    y_arr = np.asarray(y_train, dtype=int)
    rng = np.random.RandomState(int(random_state))

    by_class: dict[int, np.ndarray] = {}
    for c in sorted(set(y_arr.tolist())):
        by_class[int(c)] = np.flatnonzero(y_arr == c)

    chosen_parts: list[np.ndarray] = []
    realized: dict[int, int] = {}

    all_classes = sorted(set(by_class.keys()) | {int(c) for c in target_quotas.keys()})
    for c in all_classes:
        quota = int(target_quotas.get(c, 0))
        pool = by_class.get(c, np.empty(0, dtype=int))
        if quota < 0 or quota > len(pool):
            raise ValueError(
                f"Invalid quota for class {c}: requested {quota}, available {len(pool)}"
            )
        if quota == 0:
            realized[c] = 0
            continue
        picked = rng.choice(pool, size=quota, replace=False)
        chosen_parts.append(np.asarray(picked, dtype=int))
        realized[c] = int(len(picked))

    kept_local = (
        np.sort(np.concatenate(chosen_parts)) if chosen_parts else np.empty(0, dtype=int)
    )
    elapsed = time.perf_counter() - t0
    return kept_local, realized, elapsed


def _extract_reference_quotas(
    outer_train_ids: list[int],
    outer_test_ids: list[int],
    ref_train_ids: list[int],
    y_all: np.ndarray,
) -> tuple[dict[int, int], dict[int, int]]:
    """Compute original outer-train per-class counts and exact reference per-class counts.

    Verifies that `outer_train_ids` and `outer_test_ids` are disjoint and that every
    ID in `ref_train_ids` belongs to `outer_train_ids` with no duplicates.
    """
    outer_train_set = set(int(i) for i in outer_train_ids)
    outer_test_set = set(int(i) for i in outer_test_ids)
    if not outer_train_set.isdisjoint(outer_test_set):
        overlap = outer_train_set & outer_test_set
        raise ValueError(f"Train/test overlap detected in base split ({len(overlap)} docs)")

    ref_list = [int(i) for i in ref_train_ids]
    if len(ref_list) != len(set(ref_list)):
        raise ValueError("Duplicate document IDs found in reference selection")
    invalid = set(ref_list) - outer_train_set
    if invalid:
        raise ValueError(
            f"Reference selection contains {len(invalid)} document IDs outside outer train fold"
        )

    orig_counter = Counter(int(y_all[i]) for i in outer_train_ids)
    ref_counter = Counter(int(y_all[i]) for i in ref_list)

    present_classes = sorted(orig_counter.keys())
    orig_counts = {c: int(orig_counter[c]) for c in present_classes}
    ref_counts = {c: int(ref_counter.get(c, 0)) for c in present_classes}
    return orig_counts, ref_counts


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

    ns = SimpleNamespace(
        dataset=dataset,
        method=method,
        method_tag=method_tag,
        seed=seed,
        inputrep="labels-only",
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


def parse_arms(arms_arg: str | list[str] | tuple[str, ...]) -> list[str]:
    """Parse and validate arm specification (e.g. 'QB,QE,P' or ['QB', 'QE'])."""
    if isinstance(arms_arg, str):
        tokens = [tok.strip().upper() for tok in arms_arg.replace(" ", ",").split(",") if tok.strip()]
    else:
        tokens = []
        for item in arms_arg:
            for tok in str(item).replace(" ", ",").split(","):
                if tok.strip():
                    tokens.append(tok.strip().upper())

    # Deduplicate preserving order
    arms: list[str] = []
    for tok in tokens:
        if tok == "Q-B":
            tok = "QB"
        elif tok == "Q-E":
            tok = "QE"
        if tok not in ARM_SPECS:
            raise ValueError(f"Unknown arm '{tok}'. Expected subset of {list(ARM_SPECS.keys())}")
        if tok not in arms:
            arms.append(tok)
    if not arms:
        raise ValueError("At least one arm must be specified (QB, QE, P)")
    return arms


def run_dataset(
    *,
    dataset: str,
    datain: str,
    out: str,
    biois_dir: str | None = None,
    factorial_dir: str | None = None,
    arms: list[str] | tuple[str, ...] | str = ("QB", "QE", "P"),
    folds: int = 10,
    seeds: list[int] | tuple[int, ...] = (1, 2, 3),
    overwrite: bool = False,
) -> dict[str, dict[str, str]]:
    """Generate P2 class-quota / proportional random splits for one dataset."""
    arm_list = parse_arms(arms)
    needs_biois = any(a in ("QB", "P") for a in arm_list)
    needs_factorial = "QE" in arm_list

    dataset_dir = os.path.join(datain, dataset)
    split_path = os.path.join(dataset_dir, "splits", f"split_{folds}.pkl")
    if not os.path.isfile(split_path):
        raise FileNotFoundError(f"Base split not found: {split_path}")

    outputdir = os.path.join(out, "selection", dataset)
    os.makedirs(outputdir, exist_ok=True)

    # Check which (arm, seed) pairs still need work
    pending: list[tuple[str, int]] = []
    written: dict[str, dict[str, str]] = {}
    for arm in arm_list:
        method = ARM_SPECS[arm]["method"]
        for seed in seeds:
            tag = f"{method}-seed{seed}"
            paths = _output_paths(outputdir, folds, tag)
            if not overwrite and _outputs_complete(paths):
                logger.info(f"[SKIP] {dataset} / {tag}: outputs already exist in {outputdir}")
                written[tag] = paths
            else:
                pending.append((arm, int(seed)))

    if not pending:
        return written

    _, y_all, class_names = load_labels(dataset_dir)
    splits_df = get_splits(split_path)
    if len(splits_df) != folds:
        raise ValueError(f"{split_path} has {len(splits_df)} folds, expected {folds}")

    # Load reference splits only for requested arms
    biois_splits_df = None
    biois_path = None
    if needs_biois and any(a in ("QB", "P") for a, _ in pending):
        if not biois_dir:
            raise ValueError("--biois-dir is required for arms QB and P")
        biois_path = os.path.join(biois_dir, dataset, f"split_{folds}_biois.pkl")
        if not os.path.isfile(biois_path):
            raise FileNotFoundError(f"biO-IS reference split not found: {biois_path}")
        biois_splits_df = get_splits(biois_path)
        if len(biois_splits_df) != folds:
            raise ValueError(f"{biois_path} has {len(biois_splits_df)} folds, expected {folds}")

    esae_splits_by_seed: dict[int, tuple[str, pd.DataFrame]] = {}
    if needs_factorial and any(a == "QE" for a, _ in pending):
        if not factorial_dir:
            raise ValueError("--factorial-dir is required for arm QE")
        for seed in sorted({s for a, s in pending if a == "QE"}):
            esae_path = os.path.join(factorial_dir, dataset, f"split_{folds}_fx-entropy-re-seed{seed}.pkl")
            if not os.path.isfile(esae_path):
                raise FileNotFoundError(f"ESAE-IS reference split not found: {esae_path}")
            esae_df = get_splits(esae_path)
            if len(esae_df) != folds:
                raise ValueError(f"{esae_path} has {len(esae_df)} folds, expected {folds}")
            esae_splits_by_seed[seed] = (esae_path, esae_df)

    # Precompute outer fold metadata & pre-selection lower-quartile rare classes
    fold_meta: list[dict] = []
    for f in range(folds):
        outer_train_ids = [int(i) for i in splits_df.loc[f].train_idxs]
        outer_test_ids = [int(i) for i in splits_df.loc[f].test_idxs]
        y_train = y_all[outer_train_ids]
        orig_counter = Counter(int(v) for v in y_train.tolist())
        orig_counts = {c: int(orig_counter[c]) for c in sorted(orig_counter.keys())}
        rare_info = compute_lower_quartile_rare_classes(orig_counts, class_names=class_names)
        fold_meta.append({
            "outer_train_ids": outer_train_ids,
            "outer_test_ids": outer_test_ids,
            "y_train": y_train,
            "n_train": len(outer_train_ids),
            "orig_counts": orig_counts,
            "rare_info": rare_info,
        })

    for arm, seed in pending:
        spec = ARM_SPECS[arm]
        method = spec["method"]
        stream = spec["stream"]
        tag = f"{method}-seed{seed}"
        start_time = datetime.now().strftime("%d-%m-%Y %H:%M:%S")

        local_idxs_per_fold: list[list[int]] = []
        folds_record: list[dict] = []
        info = {
            "reducion": [],
            "time_for_reduce": [],
            "original_len": [],
            "reduced_len": [],
        }

        if arm in ("QB", "P"):
            assert biois_splits_df is not None and biois_path is not None
            ref_name = "biois"
            ref_path = biois_path
            ref_df = biois_splits_df
        else:
            ref_name = f"fx-entropy-re-seed{seed}"
            ref_path, ref_df = esae_splits_by_seed[seed]

        for f in range(folds):
            fm = fold_meta[f]
            ref_train_ids = [int(i) for i in ref_df.loc[f].train_idxs]
            orig_counts, ref_counts = _extract_reference_quotas(
                fm["outer_train_ids"],
                fm["outer_test_ids"],
                ref_train_ids,
                y_all,
            )

            if arm in ("QB", "QE"):
                target_quotas = dict(ref_counts)
                quota_rule = "exact_selector_class_counts"
            else:
                target_quotas = compute_proportional_quotas(orig_counts, n_kept=len(ref_train_ids))
                quota_rule = "proportional_largest_remainder_asc_class_id"

            rs = fold_random_state(seed, f, stream=stream)
            kept_local, realized_counts, elapsed = sample_by_class_quotas(
                fm["y_train"],
                target_quotas,
                random_state=rs,
            )

            if realized_counts != target_quotas:
                raise RuntimeError(
                    f"{dataset} {tag} fold {f}: realized class counts != target quotas"
                )

            t_len = fm["n_train"]
            s_len = int(len(kept_local))
            red = (t_len - s_len) / t_len if t_len > 0 else 0.0
            zero_classes = sorted(c for c, cnt in realized_counts.items() if cnt == 0)

            folds_record.append({
                "fold": f,
                "arm": arm,
                "seed": seed,
                "random_state": rs,
                "n_train": t_len,
                "n_kept": s_len,
                "reduction": red,
                "time_seconds": elapsed,
                "quota_rule": quota_rule,
                "reference": {
                    "method": ref_name,
                    "split": ref_path,
                    "n_kept": len(ref_train_ids),
                    "class_counts": {str(c): v for c, v in ref_counts.items()},
                },
                "original_class_counts": {str(c): v for c, v in orig_counts.items()},
                "target_class_counts": {str(c): v for c, v in target_quotas.items()},
                "realized_class_counts": {str(c): v for c, v in realized_counts.items()},
                "zero_count_classes": zero_classes,
                "zero_count_class_labels": [class_names[c] for c in zero_classes],
                "lower_quartile_rare_classes": fm["rare_info"],
                "class_labels": {str(i): name for i, name in enumerate(class_names)},
            })

            info["time_for_reduce"].append(elapsed)
            info["original_len"].append(t_len)
            info["reduced_len"].append(s_len)
            info["reducion"].append(red)
            local_idxs_per_fold.append(kept_local.tolist())

        extra_str = (
            f"dataset={dataset} arm={arm} method={tag} reference={ref_name} "
            f"seed={seed} folds={folds}"
        )
        paths = _save_method_outputs(
            dataset=dataset,
            method=method,
            method_tag=tag,
            seed=seed,
            folds=folds,
            outputdir=outputdir,
            splits_df=splits_df,
            local_train_idxs_per_fold=local_idxs_per_fold,
            folds_record=folds_record,
            info=info,
            start_time=start_time,
            extra_args_str=extra_str,
        )
        written[tag] = paths
        logger.info(
            f"[DONE] {dataset} / {tag}: mean_red={np.mean(info['reducion']):.2%}, "
            f"mean_kept={np.mean(info['reduced_len']):.1f}, "
            f"mean_time={np.mean(info['time_for_reduce']):.5f}s"
        )

    return written


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate P2 class-quota (QB, QE) and proportional (P) random controls."
    )
    parser.add_argument("-d", "--dataset", required=True, help="Dataset name under --datain")
    parser.add_argument(
        "--datain",
        default=os.environ.get("DATASETS_DIR", ""),
        help="Root directory holding <dataset>/{score.txt,splits/split_<folds>.pkl}",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Instance selection output root (writes to <out>/selection/<dataset>/)",
    )
    parser.add_argument(
        "--biois-dir",
        default=os.environ.get("BIOIS_DIR", ""),
        help="Directory holding <dataset>/split_<folds>_biois.pkl (required for QB, P)",
    )
    parser.add_argument(
        "--factorial-dir",
        default=os.environ.get("FACTORIAL_DIR", ""),
        help="Directory holding <dataset>/split_<folds>_fx-entropy-re-seed{1,2,3}.pkl (required for QE)",
    )
    parser.add_argument(
        "--arms",
        default="QB,QE,P",
        help="Comma-separated list of P2 arms to generate: subset of QB,QE,P (default: QB,QE,P)",
    )
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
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
        biois_dir=args.biois_dir or None,
        factorial_dir=args.factorial_dir or None,
        arms=args.arms,
        folds=args.folds,
        seeds=args.seeds,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
