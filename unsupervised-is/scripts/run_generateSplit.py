from src.utils.general import get_data, get_splits, checkpoint_splits, translate_train_idxinfold
from src.utils.arguments import arguments
from src.utils.save_results import save_results, save_selection_params
import argparse
from datetime import datetime
import time
import numpy as np
import gc
import io
import os
import re
import pandas as pd
from collections import Counter
from src.iSel import biois, autoencoder_is
from src.iSel import random_is, no_is, sublinear_ae_is
from src.iSel import entropy_sublinear_ae_is
from src.iSel import ablation_methods
from src.iSel import e2sc, cnn, lssm, lsbo
from src.iSel import cluster_random_is, factorial_is

import socket

import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def get_selector(method: str, args=None):

    #Baselines
    if method == 'no-is':   return no_is.NoIS()
    if method == 'biois':   return biois.BIOIS(beta=0.25, theta=0.50)
    if method == 'random-is': return random_is.RandomIS(selection_rate=0.5, random_state=28101994)

    #unsupervised
    if method == 'autoencoder-is': return autoencoder_is.AutoencoderIS(
                                                                        n_epochs=20, batch_size=64, bottleneck_ratio=0.05,
                                                                        beta=0.50, theta=0.1666666, low_percentile=40, high_percentile=70
                                                                    )

    if method == 'sublinear-ae-is': return sublinear_ae_is.SublinearAEIS(
        target_reduction=0.25, # target 25% reduction
        n_clusters=-1,         # sqrt(N) micro-clusters
        gamma=0.5,             # square-root sublinear sampling
        ae_epochs=50,          # autoencoder epochs
        random_state=13
    )

    # Entropy-adaptive version (no per-dataset tuning)
    if method == 'entropy-sublinear-ae-is': return entropy_sublinear_ae_is.EntropySublinearAEIS(
        r_max=0.50,            # max reduction
        alpha=15.0,            # entropy sensitivity (high due to K-Means uniform distribution)
        n_clusters=-1,         # sqrt(N) micro-clusters
        gamma=0.5,             # square-root sublinear
        ae_epochs=50,          # autoencoder epochs
        random_state=13
    )

    # E2SC — Effective, Efficient, and Scalable Confidence-Based IS
    if method == 'e2sc': return e2sc.E2SC(
                                            alphaMode="exact",
                                            betaMode="iterative",
                                            beta=0.0,
                                            maxreduction=1.0,
                                            delta=0.05,
                                            n_neighbors=0
                                        )

    if method == 'e2sc-is': return e2sc.E2SC(
                                            alphaMode="approximated",
                                            betaMode="heuristic",
                                            n_neighbors=10
                                        )

    # CNN — Condensed Nearest Neighbor
    if method == 'cnn-is': return cnn.CNN(n_neighbors=1)

    # LSSm — Local Set-based Smoother
    if method == 'lssm-is': return lssm.LSSm(n_neighbors=1)

    # LSBo — Local Set Border Selector
    if method == 'lsbo-is': return lsbo.LSBo()

    # ── Ablation variants (Exp 2 / Exp 6) ────────────────────────────────
    if method == 'ablation-random-esae-rate' or method == 'random-matched-esae':
        return ablation_methods.AblationRandomESAERate()

    if method == 'ablation-cluster-uniform':
        return ablation_methods.AblationClusterUniform()

    if method == 'ablation-cluster-sublinear-random':
        return ablation_methods.AblationClusterSublinearRandom()

    if method == 'ablation-ae-esae-rate':
        return ablation_methods.AblationAEESAERate()

    if method == 'ablation-cluster-uniform-ae':
        return ablation_methods.AblationClusterUniformAE()

    # ── SAE-IS at fixed rates (Exp 4 & Diag) ──────────────────────────────
    # Method names: sae-rate-10, sae-rate-40, sae-cleaning-rate-40, sae-beta10-rate-40, etc.
    # Every setting comes from the method name, so the name identifies the configuration.
    if method.startswith(('sae-', 'sae_', 'original-rate-', 'cleaning-rate-')):
        import re
        mode = 'cleaning' if 'clean' in method else 'original'

        m_beta = re.search(r'beta([0-9.]+)', method)
        beta_val = float(m_beta.group(1)) if m_beta else 1.0

        m_rate = re.search(r'rate[-_]?(\d+)', method)
        rate = int(m_rate.group(1)) / 100.0 if m_rate else 0.30

        return sublinear_ae_is.SublinearAEIS(
            target_reduction=rate,
            n_clusters=-1,
            gamma=0.5,
            ae_epochs=50,
            random_state=13,
            mode=mode,
            beta=beta_val
        )

    # ── Random IS at fixed reduction rates ──────────────────────────────
    # Method names: random-rate-40, random-rate-60, etc. (rate_pct = % of data removed)
    if method.startswith('random-rate-'):
        rate_pct = int(method.split('-')[-1])
        selection_rate = 1.0 - (rate_pct / 100.0)
        return random_is.RandomIS(selection_rate=selection_rate, random_state=28101994)

    # ── ESAE sensitivity variants (Exp 3) ────────────────────────────────
    # Method names: esae-K50, esae-K100, esae-alpha5, esae-gamma03, esae-rmax03, etc.
    if method.startswith('esae-'):
        # Parse the parameter override from the method name
        suffix = method[5:]  # strip 'esae-'
        # Default ESAE params
        params = dict(r_max=0.50, alpha=15.0, n_clusters=-1, gamma=0.5,
                      ae_epochs=50, random_state=13)

        if suffix.startswith('K'):
            val = suffix[1:]
            if val == 'sqrtN':
                params['n_clusters'] = -1  # sentinel: use sqrt(N) — this is the default in ESAE
            else:
                params['n_clusters'] = int(val)
        elif suffix.startswith('alpha'):
            params['alpha'] = float(suffix[5:])
        elif suffix.startswith('gamma'):
            # gamma03 -> 0.3, gamma05 -> 0.5, gamma07 -> 0.7
            params['gamma'] = float(suffix[5:]) / 10.0 if len(suffix[5:]) <= 2 else float(suffix[5:])
        elif suffix.startswith('rmax'):
            # rmax03 -> 0.3, rmax04 -> 0.4, etc.
            params['rmax_val'] = float(suffix[4:]) / 10.0 if len(suffix[4:]) <= 2 else float(suffix[4:])
            params['r_max'] = params.pop('rmax_val')

        # n_clusters=-1 means sqrt(N), the ESAE default
        return entropy_sublinear_ae_is.EntropySublinearAEIS(**params)

    # ── Rate x selection factorial (Marcos) ────────────────────────────
    # Method names: fx-<rate>-<selection>, rate = entropy | r<percent> (r20, r21.3) | match<ref>,
    # selection = re | cells | global. E.g. fx-entropy-cells, fx-r20-global, fx-matchbiois-global.
    # match<ref> keeps, in every fold, exactly as many instances as the selection of method <ref>
    # did (read from its split by main(), see reference_keep_counts).
    if method.startswith('fx-'):
        if matched_reference(method) is not None:
            selection = method.rsplit('-', 1)[1]
            return factorial_is.FactorialIS(rate='matched', selection=selection, random_state=13)
        import re
        m = re.fullmatch(r'fx-(entropy|r(\d+(?:\.\d+)?))-(re|cells|global)', method)
        if m is None:
            return None
        rate = 'entropy' if m.group(1) == 'entropy' else float(m.group(2)) / 100.0
        return factorial_is.FactorialIS(rate=rate, selection=m.group(3), random_state=13)

    # ── Cluster-Random IS ──────────────────────────────────────────────
    if method.startswith(('cluster-random-', 'cluster-random_')):
        import re
        m_rate = re.search(r'rate[-_]?(\d+)', method)
        rate = int(m_rate.group(1)) / 100.0 if m_rate else 0.50
        m_gamma = re.search(r'gamma[-_]?([0-9.]+)', method)
        gamma = float(m_gamma.group(1)) if m_gamma else 0.5
        return cluster_random_is.ClusterRandomIS(
            target_reduction=rate,
            gamma=gamma,
            random_state=42
        )

    return None


MATCHED_METHOD = re.compile(r'fx-match([a-z0-9]+(?:-[a-z0-9]+)*)-(re|cells|global)')


def matched_reference(method):
    """'fx-matchbiois-global' -> 'biois', 'fx-matche2sc-is-global' -> 'e2sc-is'; else None."""
    m = MATCHED_METHOD.fullmatch(method)
    return m.group(1) if m else None


def reference_split_path(match_dir, dataset, folds, reference):
    return os.path.join(match_dir, dataset, f"split_{folds}_{reference}.pkl")


def reference_keep_counts(match_dir, dataset, folds, reference, base_splits):
    """Per-fold number of training instances the `reference` selection kept, from its split pkl.

    `match_dir` is a selection root laid out as <match_dir>/<dataset>/split_<folds>_<reference>.pkl
    (e.g. results/jina-results/jina-v5/instance_selection/selection). Each fold's kept indices
    must be a subset of the same fold's training indices in `base_splits`, so the reference was
    selected on the same folds as this run.
    """
    if not match_dir:
        raise FileNotFoundError(
            f"matching '{reference}' needs its selection: pass --match-dir or set MATCH_SELECTION_DIR "
            f"to the folder holding <dataset>/split_{folds}_{reference}.pkl")
    path = reference_split_path(match_dir, dataset, folds, reference)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"reference selection not found: {path} (the {reference} split of {dataset})")
    ref = pd.read_pickle(path)
    if len(ref) != folds:
        raise ValueError(f"{path} has {len(ref)} folds, expected {folds}")
    counts = []
    for f in range(folds):
        kept = set(np.asarray(ref.iloc[f]['train_idxs']).tolist())
        train = set(np.asarray(base_splits.loc[f].train_idxs).tolist())
        if not kept <= train:
            raise ValueError(f"{path} fold {f}: {len(kept - train)} kept indices are not in the fold's "
                             f"training set; the reference was selected on other folds")
        counts.append(len(kept))
    return counts, path


def fold_random_state(seed, fold):
    """Independent, reproducible random_state for repetition `seed` and fold `fold`."""
    return int(np.random.SeedSequence([seed, fold]).generate_state(1)[0] % (2**31 - 1))


def get_selection(X, y, fold, args, old_train_idxs=None, keep_count=None):
    """Fit the selector on one fold. Returns (kept indices, selector).

    keep_count, when given, is the exact number of instances a matched-rate selector keeps.
    """

    method = args.method

    total = Counter(y)
    logger.debug(f"Total instances number: {total}")

    selector = get_selector(method, args=args)
    if selector is None:
        raise ValueError(f"Unknown selection method: {method}")

    # --seed replaces the method's fixed random_state, giving one independent draw per (seed, fold)
    if args.seed is not None and 'random_state' in selector.get_params():
        selector.set_params(random_state=fold_random_state(args.seed, fold))

    if keep_count is not None:
        selector.set_params(keep_count=keep_count)

    selector.fit(X, y)

    logger.info(f"Result: {Counter(y[selector.sample_indices_])}")

    # Diagnostic parquet saving (turned OFF by default)
    save_diag = getattr(args, 'save_diag', False) or (os.environ.get('SAE_SAVE_DIAG', '0').lower() in ('1', 'true'))
    if save_diag and hasattr(selector, 'scores_') and hasattr(selector, 'labels_') and old_train_idxs is not None:
        diag_base = getattr(args, 'diag_dir', '') or os.environ.get('SAE_DIAG_DIR', '')
        if not diag_base:
            diag_base = os.path.abspath(os.path.join(args.out, '..'))
        diag_dir = os.path.join(diag_base, 'diag', args.dataset, args.method_tag)
        os.makedirs(diag_dir, exist_ok=True)
        diag_file = os.path.join(diag_dir, f"fold_{fold}.parquet")

        df_diag = pd.DataFrame({
            'idx': np.array(old_train_idxs, dtype=np.int64),
            're_score': selector.scores_.astype(np.float64),
            'cell_id': selector.labels_.astype(np.int64),
            'cell_size': selector.cluster_sizes_[selector.labels_].astype(np.int64),
            'cell_quota_keep': selector.cluster_quotas_[selector.labels_].astype(np.int64),
            'kept': selector.mask.astype(bool),
        })
        df_diag.to_parquet(diag_file, index=False)
        print(f"[DIAG] Saved {diag_file}")

    return selector.sample_indices_, selector


def main():

    gc.collect()

    args, info = arguments()
    logger.info(str(args))

    # ── Verifica se o split já foi gerado para esse dataset/método ─────────
    filename = f"{args.outputdir}/split_{args.folds}_{args.method_tag}_idxinfold.pkl"
    translated_filename = filename.replace("_idxinfold", "")

    already_exists = os.path.isfile(filename) and os.path.isfile(translated_filename)

    if already_exists and not args.overwrite:
        logger.info(f"SKIP: split já existe em '{filename}' e overwrite=False. Pulando execução.")
        print(f"SKIP: {args.dataset} / {args.method_tag} já processado. Use --overwrite para forçar.")
        exit(0)

    if already_exists and args.overwrite:
        logger.info(f"OVERWRITE: split já existe em '{filename}', mas overwrite=True. Reprocessando.")

    print(f"{args.splitdir}/split_{args.folds}.pkl")
    splits_df = get_splits(f"{args.splitdir}/split_{args.folds}.pkl")

    splits_to_save = {c: [] for c in splits_df.columns if c.endswith("idxs")}
    folds_record = []

    reference = matched_reference(args.method)
    keep_counts = [None] * args.folds
    if reference is not None:
        keep_counts, reference_path = reference_keep_counts(
            args.match_dir, args.dataset, args.folds, reference, splits_df)
        logger.info(f"Matching {reference}: keep counts per fold {keep_counts} from {reference_path}")

    for f in range(args.folds):
    # for f in range(1):

        logger.info("Fold {}".format(f))
        print("Fold {}".format(f))

        splits_to_save['test_idxs'].append(splits_df.loc[f].test_idxs)


        X_train, y_train, _, _, _ = get_data(args.inputdir, f)
        t = len(y_train)
        if reference is not None and t != len(splits_df.loc[f].train_idxs):
            raise ValueError(f"fold {f}: {args.inputrep} has {t} training rows but the split has "
                             f"{len(splits_df.loc[f].train_idxs)}; the matched count would not match {reference}")

        ti = time.time()

        idxs_docs, selector = get_selection(X_train, y_train, f, args, old_train_idxs=splits_df.loc[f].train_idxs,
                                            keep_count=keep_counts[f])
        elapsed = time.time() - ti

        s = len(y_train[idxs_docs])
        r = (t-s)/t

        record = {
            "fold": f,
            "n_train": t,
            "n_kept": s,
            "reduction": r,
            "time_seconds": elapsed,
            **selector.selection_record(),
        }
        if reference is not None:
            record["match"] = {"reference": reference, "split": reference_path,
                               "target_n_kept": keep_counts[f], "target_n_removed": t - keep_counts[f]}
        folds_record.append(record)

        info['time_for_reduce'].append(elapsed)
        print(info['time_for_reduce'])
        info['original_len'].append(t)
        info['reduced_len'].append(s)
        info['reducion'].append(r)

        splits_to_save['train_idxs'].append(idxs_docs)

    logger.info(f"time: {np.mean(info['time_for_reduce'])}")
    logger.info(f"time std: {np.std(info['time_for_reduce'])}")
    logger.info(f"reducion: {np.mean(info['reducion'])}")
    logger.info(f"reducion std: {np.std(info['reducion'])}")

    splits_to_save_df = pd.DataFrame(data=splits_to_save)

    checkpoint_splits(
        splits_df=splits_to_save_df,
        filename=filename
    )

    splits_to_save_df_traslated = translate_train_idxinfold(
        splits_to_save_df, splits_df)

    checkpoint_splits(
        splits_df=splits_to_save_df_traslated,
        filename=translated_filename
    )

    save_selection_params(args, folds_record)

    if args.save:
        save_results(args, info)

    print("END")


if __name__ == '__main__':
    main()
