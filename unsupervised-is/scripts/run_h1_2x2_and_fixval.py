#!/usr/bin/env python3
"""Plan H1 — Pod 1: biO-IS Jina-v5 timing, 2x2 Crossover (E@B, B@E), and Fixed-Val Control.

Subcommands (--mode):
  * bench_biois : Time biO-IS(beta=0.25, theta=0.50) on Jina-v5 embeddings on this host
                  for all 8 controlled datasets x 10 folds -> biois_jina_timing.csv.
  * 2x2         : Generate exact-count 2x2 crossover splits on the 8 controlled datasets:
                    - h1-esae-at-bio : ESAE-IS (FactorialIS matched+re) at biO-IS's exact fold count
                    - h1-bio-at-esae : biO-IS scaled proportionally to ESAE-IS's exact fold count
  * fixval      : Generate fixed pre-selection 10% validation splits on ohsumed, reuters90, webkb
                  (5 arms: fv-no-is, fv-biois, fv-rnd-bio, fv-esae, fv-rnd-esae), storing
                  'val_idxs' inside split_10_<arm>.pkl so atcBench uses identical validation
                  across all arms in each fold.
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
from scipy import stats
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SCRIPT_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.iSel import biois
from src.utils.general import checkpoint_splits, get_data, get_splits, translate_train_idxinfold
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
FIXVAL_DATASETS = ("ohsumed", "reuters90", "webkb")
REF_COUNTS_PATH = os.path.join(_SCRIPT_DIR, "h1_reference_counts.json")


def load_reference_counts(path: str = REF_COUNTS_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def biois_select_to_target(
    X: np.ndarray,
    y: np.ndarray,
    target_keep_count: int,
    beta: float = 0.25,
    theta: float = 0.50,
    random_state: int = 42,
) -> tuple[np.ndarray, dict]:
    """Run biO-IS's LR confidence + inverse-entropy noise scoring, scaled to exact target_keep_count.

    Preserves biO-IS's natural ratio between redundancy removal (beta * N) and
    entropy-weighted error removal (theta * n_wrong), clamped cleanly to available
    non-zero candidates so len(selected_local) == target_keep_count always holds.
    """
    n = len(y)
    if not (0 < target_keep_count <= n):
        raise ValueError(f"target_keep_count={target_keep_count} out of range (0, {n}]")
    target_remove = n - target_keep_count
    if target_remove == 0:
        return np.arange(n, dtype=int), {"n_removed_redundant": 0, "n_removed_noise": 0, "n_removed_fallback": 0}

    sel = biois.BIOIS(beta=beta, theta=theta, random_state=random_state)
    sel._rng = np.random.RandomState(random_state)
    alpha = sel.fitting_alpha(X, y)  # normalized over correctly predicted instances

    wrong_mask = y != sel._pred
    n_wrong = int(np.sum(wrong_mask))

    # Build inverse-entropy removal distribution over wrongly predicted instances
    noise_proba = np.zeros(n, dtype=float)
    if n_wrong > 0:
        nnentropy = np.array([stats.entropy(p) for p in sel._probaEveryone[wrong_mask]], dtype=float)
        span = nnentropy.max() - nnentropy.min()
        if span > 0:
            w = 1.0 - (nnentropy - nnentropy.min()) / span
            w_sum = w.sum()
            w = w / w_sum if w_sum > 0 else np.full(n_wrong, 1.0 / n_wrong)
        else:
            w = np.full(n_wrong, 1.0 / n_wrong)
        noise_proba[wrong_mask] = w

    # Proportional split of target_remove between redundancy and noise pools
    nat_red = beta * n
    nat_noise = theta * n_wrong
    nat_total = nat_red + nat_noise
    frac_red = (nat_red / nat_total) if nat_total > 0 else 1.0

    n_red_avail = int(np.count_nonzero(alpha > 0))
    n_noise_avail = int(np.count_nonzero(noise_proba > 0))

    n_red = min(int(round(target_remove * frac_red)), n_red_avail)
    n_noise = min(target_remove - n_red, n_noise_avail)
    # Spillover if noise pool was smaller than requested
    rem = target_remove - (n_red + n_noise)
    if rem > 0 and n_red < n_red_avail:
        add_red = min(rem, n_red_avail - n_red)
        n_red += add_red
        rem -= add_red
    if rem > 0 and n_noise < n_noise_avail:
        add_noise = min(rem, n_noise_avail - n_noise)
        n_noise += add_noise
        rem -= add_noise

    rng = sel._rng
    removed = np.zeros(n, dtype=bool)
    if n_red > 0:
        p_red = alpha / alpha.sum()
        idx_red = rng.choice(n, size=n_red, replace=False, p=p_red)
        removed[idx_red] = True
    if n_noise > 0:
        p_noise = noise_proba / noise_proba.sum()
        idx_noise = rng.choice(n, size=n_noise, replace=False, p=p_noise)
        removed[idx_noise] = True

    n_fallback = 0
    if rem > 0:
        avail = np.flatnonzero(~removed)
        idx_fb = rng.choice(avail, size=rem, replace=False)
        removed[idx_fb] = True
        n_fallback = int(len(idx_fb))

    kept = np.flatnonzero(~removed)
    assert len(kept) == target_keep_count, f"Expected {target_keep_count}, got {len(kept)}"
    info = {
        "n_removed_redundant": int(n_red),
        "n_removed_noise": int(n_noise),
        "n_removed_fallback": int(n_fallback),
        "n_wrong_lr": int(n_wrong),
        "frac_red_natural": float(frac_red),
    }
    return kept, info


def split_fixed_val(y_outer: np.ndarray, test_size: float = 0.1, random_state: int = 2018) -> tuple[np.ndarray, np.ndarray]:
    """Stratified pre-selection validation split matching slmdatahandle.py's seed (2018)."""
    idx = np.arange(len(y_outer), dtype=int)
    try:
        sss = StratifiedShuffleSplit(n_splits=2, test_size=test_size, random_state=random_state)
        train_local, val_local = None, None
        for tr, va in sss.split(idx, y_outer):
            train_local, val_local = tr, va
        return np.asarray(train_local, dtype=int), np.asarray(val_local, dtype=int)
    except ValueError:
        tr, va = train_test_split(idx, test_size=test_size, random_state=random_state)
        return np.asarray(tr, dtype=int), np.asarray(va, dtype=int)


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
    folds_val_global: list[list[int]] | None = None,
) -> None:
    sel_dir = os.path.join(out_dir, "selection", dataset)
    os.makedirs(sel_dir, exist_ok=True)
    data = {
        "fold_id": list(range(n_folds)),
        "train_idxs": folds_train_global,
        "test_idxs": folds_test_global,
    }
    if folds_val_global is not None:
        data["val_idxs"] = folds_val_global
    df_splits = pd.DataFrame(data)
    pkl_path = os.path.join(sel_dir, f"split_{n_folds}_{method_tag}.pkl")
    df_splits.to_pickle(pkl_path)

    idx_path = os.path.join(sel_dir, f"split_{n_folds}_{method_tag}_idxinfold.pkl")
    pd.DataFrame({"fold_id": list(range(n_folds)), "train_idxs": folds_local_selected}).to_pickle(idx_path)

    params_payload = {
        "dataset": dataset,
        "method": method_tag,
        "n_folds": n_folds,
        "timestamp": datetime.now().isoformat(),
        "machine": socket.gethostname(),
        "folds": folds_params,
    }
    params_path = os.path.join(sel_dir, f"split_{n_folds}_{method_tag}_params.json")
    with open(params_path, "w", encoding="utf-8") as fh:
        json.dump(params_payload, fh, indent=2)

    saida_path = os.path.join(sel_dir, f"saida_{method_tag}.json")
    with open(saida_path, "w", encoding="utf-8") as fh:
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


def run_bench_biois(datasets_dir: str, datasets: list[str], out_csv: str, n_folds: int = 10) -> None:
    rows = []
    machine = socket.gethostname()
    for ds in datasets:
        inputdir = os.path.join(datasets_dir, ds, "jina-v5") + os.sep
        fold_times, fold_reds = [], []
        for f in range(n_folds):
            Xf, yf, _, _, _ = get_data(inputdir, f)
            t0 = time.perf_counter()
            sel = biois.BIOIS(beta=0.25, theta=0.50, random_state=42)
            sel.select_data(Xf, yf)
            dt = time.perf_counter() - t0
            fold_times.append(dt)
            fold_reds.append(float(sel.reduction_))
        row = {
            "dataset": ds,
            "n_folds": n_folds,
            "mean_sel_s": float(np.mean(fold_times)),
            "std_sel_s": float(np.std(fold_times, ddof=1)),
            "total_10fold_s": float(np.sum(fold_times)),
            "mean_reduction": float(np.mean(fold_reds)),
            "machine": machine,
        }
        rows.append(row)
        logger.info(f"[bench_biois] {ds:12s} | mean={row['mean_sel_s']:.2f}s/fold | red={100*row['mean_reduction']:.1f}%")
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    logger.info(f"Wrote {out_csv}")


def run_2x2(datasets_dir: str, datasets: list[str], out_dir: str, n_folds: int = 10, overwrite: bool = False) -> None:
    from src.iSel import factorial_is
    ref_counts = load_reference_counts()
    for ds in datasets:
        inputdir = os.path.join(datasets_dir, ds, "jina-v5") + os.sep
        splits = get_splits(os.path.join(datasets_dir, ds, "splits", f"split_{n_folds}.pkl"))

        # 1. E@B: ESAE-IS at biO-IS exact fold count
        tag_eb = "h1-esae-at-bio"
        pkl_eb = os.path.join(out_dir, "selection", ds, f"split_{n_folds}_{tag_eb}.pkl")
        if overwrite or not os.path.isfile(pkl_eb):
            tr_g, te_g, loc_l, params = [], [], [], []
            for f in range(n_folds):
                tr_idx = np.asarray(splits.loc[f].train_idxs, dtype=int)
                te_idx = np.asarray(splits.loc[f].test_idxs, dtype=int)
                Xf, yf, _, _, _ = get_data(inputdir, f)
                assert len(yf) == len(tr_idx), f"{ds} f{f}: jina-v5 rows {len(yf)} != split {len(tr_idx)}"
                target_k = int(ref_counts[ds]["n_kept_biois"][f])
                t0 = time.perf_counter()
                sel = factorial_is.FactorialIS(rate="matched", selection="re", keep_count=target_k, random_state=13)
                sel.select_data(Xf, yf)
                dt = time.perf_counter() - t0
                kept_local = np.asarray(sel.sample_indices_, dtype=int)
                # FactorialIS sublinear cluster rounding can differ by +-1..2 docs;
                # reconcile deterministically by reconstruction error (keep highest RE)
                # so E@B matches biO-IS's exact fold count.
                diff = len(kept_local) - target_k
                if diff > 0:
                    order = np.argsort(sel.scores_[kept_local], kind="mergesort")
                    kept_local = np.sort(kept_local[order[diff:]])
                elif diff < 0:
                    mask = np.ones(len(yf), dtype=bool)
                    mask[kept_local] = False
                    rem_idx = np.flatnonzero(mask)
                    order = np.argsort(-sel.scores_[rem_idx], kind="mergesort")
                    kept_local = np.sort(np.concatenate([kept_local, rem_idx[order[:-diff]]]))
                assert len(kept_local) == target_k, f"{ds} f{f} E@B: got {len(kept_local)} != {target_k}"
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
                })
            _save_split_bundle(
                out_dir=out_dir, dataset=ds, method_tag=tag_eb, n_folds=n_folds,
                folds_train_global=tr_g, folds_test_global=te_g,
                folds_local_selected=loc_l, folds_params=params,
            )

        # 2. B@E: biO-IS at ESAE-IS exact fold count
        tag_be = "h1-bio-at-esae"
        pkl_be = os.path.join(out_dir, "selection", ds, f"split_{n_folds}_{tag_be}.pkl")
        if overwrite or not os.path.isfile(pkl_be):
            tr_g, te_g, loc_l, params = [], [], [], []
            for f in range(n_folds):
                tr_idx = np.asarray(splits.loc[f].train_idxs, dtype=int)
                te_idx = np.asarray(splits.loc[f].test_idxs, dtype=int)
                Xf, yf, _, _, _ = get_data(inputdir, f)
                assert len(yf) == len(tr_idx), f"{ds} f{f}: jina-v5 rows {len(yf)} != split {len(tr_idx)}"
                target_k = int(ref_counts[ds]["n_kept_esae_seed1"][f])
                t0 = time.perf_counter()
                kept_local, info = biois_select_to_target(Xf, yf, target_keep_count=target_k, random_state=42)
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
                out_dir=out_dir, dataset=ds, method_tag=tag_be, n_folds=n_folds,
                folds_train_global=tr_g, folds_test_global=te_g,
                folds_local_selected=loc_l, folds_params=params,
            )


def run_fixval(datasets_dir: str, datasets: list[str], out_dir: str, n_folds: int = 10, overwrite: bool = False) -> None:
    from src.iSel import factorial_is
    arms = ("fv-no-is", "fv-biois", "fv-rnd-bio", "fv-esae", "fv-rnd-esae")
    for ds in datasets:
        if all(os.path.isfile(os.path.join(out_dir, "selection", ds, f"split_{n_folds}_{a}.pkl")) for a in arms) and not overwrite:
            logger.info(f"[fixval] {ds}: all 5 arms exist, skipping.")
            continue
        inputdir = os.path.join(datasets_dir, ds, "jina-v5") + os.sep
        splits = get_splits(os.path.join(datasets_dir, ds, "splits", f"split_{n_folds}.pkl"))

        arm_tr = {a: [] for a in arms}
        arm_te = {a: [] for a in arms}
        arm_va = {a: [] for a in arms}
        arm_loc = {a: [] for a in arms}
        arm_par = {a: [] for a in arms}

        for f in range(n_folds):
            tr_outer = np.asarray(splits.loc[f].train_idxs, dtype=int)
            te_outer = np.asarray(splits.loc[f].test_idxs, dtype=int)
            Xf, yf, _, _, _ = get_data(inputdir, f)
            assert len(yf) == len(tr_outer), f"{ds} f{f}: jina-v5 rows {len(yf)} != split {len(tr_outer)}"
            pool_loc, val_loc = split_fixed_val(yf, test_size=0.1, random_state=2018)
            pool_global = tr_outer[pool_loc]
            val_global = tr_outer[val_loc]
            Xp, yp = Xf[pool_loc], yf[pool_loc]
            n_pool = len(pool_global)

            # 1. fv-no-is (full 90% pool)
            all_loc = np.arange(n_pool, dtype=int)
            arm_tr["fv-no-is"].append(pool_global.tolist())
            arm_te["fv-no-is"].append(te_outer.tolist())
            arm_va["fv-no-is"].append(val_global.tolist())
            arm_loc["fv-no-is"].append(all_loc.tolist())
            arm_par["fv-no-is"].append({"fold": f, "n_train": n_pool, "n_val_fixed": len(val_global), "n_kept": n_pool, "reduction": 0.0, "time_seconds": 0.0})

            # 2. fv-biois
            t0 = time.perf_counter()
            sb = biois.BIOIS(beta=0.25, theta=0.50, random_state=42)
            sb.select_data(Xp, yp)
            dt_b = time.perf_counter() - t0
            kb = np.asarray(sb.sample_indices_, dtype=int)
            arm_tr["fv-biois"].append(pool_global[kb].tolist())
            arm_te["fv-biois"].append(te_outer.tolist())
            arm_va["fv-biois"].append(val_global.tolist())
            arm_loc["fv-biois"].append(kb.tolist())
            arm_par["fv-biois"].append({"fold": f, "n_train": n_pool, "n_val_fixed": len(val_global), "n_kept": len(kb), "reduction": 1.0 - len(kb) / n_pool, "time_seconds": dt_b})

            # 3. fv-rnd-bio (exact count of fv-biois)
            rng_b = np.random.RandomState(1000 + f)
            krb = np.sort(rng_b.choice(n_pool, size=len(kb), replace=False))
            arm_tr["fv-rnd-bio"].append(pool_global[krb].tolist())
            arm_te["fv-rnd-bio"].append(te_outer.tolist())
            arm_va["fv-rnd-bio"].append(val_global.tolist())
            arm_loc["fv-rnd-bio"].append(krb.tolist())
            arm_par["fv-rnd-bio"].append({"fold": f, "n_train": n_pool, "n_val_fixed": len(val_global), "n_kept": len(krb), "reduction": 1.0 - len(krb) / n_pool, "time_seconds": 0.0})

            # 4. fv-esae
            t0 = time.perf_counter()
            se = factorial_is.FactorialIS(rate="entropy", selection="re", random_state=13)
            se.select_data(Xp, yp)
            dt_e = time.perf_counter() - t0
            ke = np.asarray(se.sample_indices_, dtype=int)
            arm_tr["fv-esae"].append(pool_global[ke].tolist())
            arm_te["fv-esae"].append(te_outer.tolist())
            arm_va["fv-esae"].append(val_global.tolist())
            arm_loc["fv-esae"].append(ke.tolist())
            arm_par["fv-esae"].append({"fold": f, "n_train": n_pool, "n_val_fixed": len(val_global), "n_kept": len(ke), "reduction": 1.0 - len(ke) / n_pool, "time_seconds": dt_e})

            # 5. fv-rnd-esae (exact count of fv-esae)
            rng_e = np.random.RandomState(2000 + f)
            kre = np.sort(rng_e.choice(n_pool, size=len(ke), replace=False))
            arm_tr["fv-rnd-esae"].append(pool_global[kre].tolist())
            arm_te["fv-rnd-esae"].append(te_outer.tolist())
            arm_va["fv-rnd-esae"].append(val_global.tolist())
            arm_loc["fv-rnd-esae"].append(kre.tolist())
            arm_par["fv-rnd-esae"].append({"fold": f, "n_train": n_pool, "n_val_fixed": len(val_global), "n_kept": len(kre), "reduction": 1.0 - len(kre) / n_pool, "time_seconds": 0.0})

        for a in arms:
            _save_split_bundle(
                out_dir=out_dir, dataset=ds, method_tag=a, n_folds=n_folds,
                folds_train_global=arm_tr[a], folds_test_global=arm_te[a],
                folds_val_global=arm_va[a], folds_local_selected=arm_loc[a],
                folds_params=arm_par[a],
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["bench_biois", "2x2", "fixval"])
    ap.add_argument("--datasets", default=",".join(CONTROLLED_DATASETS))
    ap.add_argument("--datasets-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-csv", default="")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if args.mode == "bench_biois":
        out_csv = args.out_csv or os.path.join(args.out_dir, "biois_jina_timing.csv")
        run_bench_biois(args.datasets_dir, ds_list, out_csv, n_folds=args.folds)
    elif args.mode == "2x2":
        run_2x2(args.datasets_dir, ds_list, args.out_dir, n_folds=args.folds, overwrite=args.overwrite)
    elif args.mode == "fixval":
        run_fixval(args.datasets_dir, ds_list, args.out_dir, n_folds=args.folds, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
