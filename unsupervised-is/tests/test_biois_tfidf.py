"""Tests for per-fold TF-IDF biO-IS + matched-rate random selection (Plan D-R4 / G2).

Runs cleanly under both `python -m unittest` and `pytest`.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_TESTS_DIR)
_SCRIPTS_DIR = os.path.join(_ROOT_DIR, "scripts")
for _p in (_ROOT_DIR, _SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_biois_tfidf
from src.iSel.biois import BIOIS


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _make_text_dataset(root: str, dataset: str = "toy", n_samples: int = 180, n_folds: int = 3, seed: int = 42):
    """Create a synthetic raw-text dataset in the exact layout expected by atcBench / run_biois_tfidf."""
    rng = np.random.RandomState(seed)
    vocab_c0 = [f"alpha{i}" for i in range(25)]
    vocab_c1 = [f"beta{i}" for i in range(25)]
    vocab_c2 = [f"gamma{i}" for i in range(25)]
    shared = [f"common{i}" for i in range(30)]
    class_vocabs = [vocab_c0, vocab_c1, vocab_c2]

    texts = []
    labels = []
    for i in range(n_samples):
        cls = i % 3
        # Mix class-informative and noisy/shared tokens so LR has both correct and wrong predictions
        if rng.rand() < 0.25:
            # Noisy document: draws tokens from another class
            toks = list(rng.choice(class_vocabs[(cls + 1) % 3], size=6, replace=True))
        else:
            toks = list(rng.choice(class_vocabs[cls], size=6, replace=True))
        toks += list(rng.choice(shared, size=4, replace=True))
        texts.append(" ".join(toks))
        labels.append(f"class_{cls}")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rows = []
    for f, (tr, te) in enumerate(skf.split(texts, labels)):
        rows.append({"fold_id": f, "train_idxs": tr.tolist(), "test_idxs": te.tolist()})
    splits_df = pd.DataFrame(rows)

    ds_dir = os.path.join(root, dataset)
    splits_dir = os.path.join(ds_dir, "splits")
    os.makedirs(splits_dir, exist_ok=True)
    with open(os.path.join(ds_dir, "texts.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(texts) + "\n")
    with open(os.path.join(ds_dir, "score.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(labels) + "\n")
    with open(os.path.join(splits_dir, f"split_{n_folds}.pkl"), "wb") as fh:
        pickle.dump(splits_df, fh)

    return ds_dir, texts, labels, splits_df


class TestBioISTfidfZeroLeakage(unittest.TestCase):
    def test_test_fold_tokens_never_enter_vectorizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir, texts, labels, splits_df = _make_text_dataset(tmp, n_samples=150, n_folds=3)
            # Inject unique sentinel tokens into fold 0's test documents ONLY
            test_idxs_f0 = set(splits_df.loc[0].test_idxs)
            sentinel_tokens = [f"testonlysentinelxyz{i}" for i in range(10)]
            for idx in test_idxs_f0:
                texts[idx] = texts[idx] + " " + " ".join(sentinel_tokens)

            train_texts_f0 = [texts[i] for i in splits_df.loc[0].train_idxs]
            X_train, vectorizer, _ = run_biois_tfidf.fit_fold_tfidf(train_texts_f0)

            vocab = set(vectorizer.vocabulary_.keys())
            for tok in sentinel_tokens:
                self.assertNotIn(tok, vocab)
            self.assertEqual(X_train.shape[0], len(train_texts_f0))

    def test_perturbing_test_fold_texts_does_not_change_fold_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir, texts, labels, splits_df = _make_text_dataset(tmp, n_samples=150, n_folds=3)
            out_a = os.path.join(tmp, "out_a")
            run_biois_tfidf.run_dataset(
                dataset="toy",
                datain=tmp,
                out=out_a,
                folds=3,
                seeds=[1],
                beta=0.25,
                theta=0.50,
            )

            # Corrupt fold 0 test texts massively and re-run into out_b
            modified_texts = list(texts)
            for idx in splits_df.loc[0].test_idxs:
                modified_texts[idx] = "completelydifferenttesttokenxyz999 " * 20
            with open(os.path.join(ds_dir, "texts.txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(modified_texts) + "\n")

            out_b = os.path.join(tmp, "out_b")
            run_biois_tfidf.run_dataset(
                dataset="toy",
                datain=tmp,
                out=out_b,
                folds=3,
                seeds=[1],
                beta=0.25,
                theta=0.50,
            )

            split_a = pd.read_pickle(os.path.join(out_a, "selection", "toy", "split_3_biois-tfidf-seed1.pkl"))
            split_b = pd.read_pickle(os.path.join(out_b, "selection", "toy", "split_3_biois-tfidf-seed1.pkl"))
            # Fold 0 never saw its test texts, so fold 0's selection & vocab must be byte-for-byte identical
            self.assertEqual(list(split_a.loc[0].train_idxs), list(split_b.loc[0].train_idxs))
            params_a = _load_json(os.path.join(out_a, "selection", "toy", "split_3_biois-tfidf-seed1_params.json"))
            params_b = _load_json(os.path.join(out_b, "selection", "toy", "split_3_biois-tfidf-seed1_params.json"))
            self.assertEqual(params_a["folds"][0]["vocab_size"], params_b["folds"][0]["vocab_size"])


class TestBioISRandomStateAndSeeds(unittest.TestCase):
    def test_backward_compatible_biois_without_random_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, texts, labels, splits_df = _make_text_dataset(tmp, n_samples=150, n_folds=3)
            train_texts = [texts[i] for i in splits_df.loc[0].train_idxs]
            y_train = np.array([int(labels[i].split("_")[1]) for i in splits_df.loc[0].train_idxs])
            X_train, _, _ = run_biois_tfidf.fit_fold_tfidf(train_texts)

            selector = BIOIS(beta=0.25, theta=0.50)
            self.assertIsNone(selector.random_state)
            selector.fit(X_train, y_train)
            self.assertGreater(len(selector.sample_indices_), 0)
            self.assertLess(len(selector.sample_indices_), len(y_train))

    def test_same_seed_is_reproducible_and_different_seeds_differ(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_text_dataset(tmp, n_samples=180, n_folds=3)
            out1 = os.path.join(tmp, "run1")
            out2 = os.path.join(tmp, "run2")

            run_biois_tfidf.run_dataset(dataset="toy", datain=tmp, out=out1, folds=3, seeds=[1, 2, 3])
            run_biois_tfidf.run_dataset(dataset="toy", datain=tmp, out=out2, folds=3, seeds=[1])

            s1_a = pd.read_pickle(os.path.join(out1, "selection", "toy", "split_3_biois-tfidf-seed1.pkl"))
            s1_b = pd.read_pickle(os.path.join(out2, "selection", "toy", "split_3_biois-tfidf-seed1.pkl"))
            s2 = pd.read_pickle(os.path.join(out1, "selection", "toy", "split_3_biois-tfidf-seed2.pkl"))
            s3 = pd.read_pickle(os.path.join(out1, "selection", "toy", "split_3_biois-tfidf-seed3.pkl"))

            r1_a = pd.read_pickle(os.path.join(out1, "selection", "toy", "split_3_rnd-matchbiois-tfidf-seed1.pkl"))
            r1_b = pd.read_pickle(os.path.join(out2, "selection", "toy", "split_3_rnd-matchbiois-tfidf-seed1.pkl"))
            r2 = pd.read_pickle(os.path.join(out1, "selection", "toy", "split_3_rnd-matchbiois-tfidf-seed2.pkl"))

            for f in range(3):
                # Reproducibility
                self.assertEqual(list(s1_a.loc[f].train_idxs), list(s1_b.loc[f].train_idxs))
                self.assertEqual(list(r1_a.loc[f].train_idxs), list(r1_b.loc[f].train_idxs))
                # Distinct seeds produce distinct selections
                self.assertNotEqual(sorted(s1_a.loc[f].train_idxs), sorted(s2.loc[f].train_idxs))
                self.assertNotEqual(sorted(s1_a.loc[f].train_idxs), sorted(s3.loc[f].train_idxs))
                self.assertNotEqual(sorted(r1_a.loc[f].train_idxs), sorted(r2.loc[f].train_idxs))
                # Random differs from biO-IS
                self.assertNotEqual(sorted(s1_a.loc[f].train_idxs), sorted(r1_a.loc[f].train_idxs))


class TestMatchedCountsAndSchemas(unittest.TestCase):
    def test_exact_kept_counts_and_valid_schemas(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, base_splits = _make_text_dataset(tmp, n_samples=180, n_folds=3)
            out = os.path.join(tmp, "out")
            run_biois_tfidf.run_dataset(dataset="toy", datain=tmp, out=out, folds=3, seeds=[1, 2, 3])
            sel_dir = os.path.join(out, "selection", "toy")

            for seed in (1, 2, 3):
                bio_tag = f"biois-tfidf-seed{seed}"
                rnd_tag = f"rnd-matchbiois-tfidf-seed{seed}"

                bio_split = pd.read_pickle(os.path.join(sel_dir, f"split_3_{bio_tag}.pkl"))
                rnd_split = pd.read_pickle(os.path.join(sel_dir, f"split_3_{rnd_tag}.pkl"))
                bio_params = _load_json(os.path.join(sel_dir, f"split_3_{bio_tag}_params.json"))
                rnd_params = _load_json(os.path.join(sel_dir, f"split_3_{rnd_tag}_params.json"))
                bio_saida = _load_json(os.path.join(sel_dir, f"saida_{bio_tag}.json"))
                rnd_saida = _load_json(os.path.join(sel_dir, f"saida_{rnd_tag}.json"))

                # Schema checks
                for tag, params, saida in ((bio_tag, bio_params, bio_saida), (rnd_tag, rnd_params, rnd_saida)):
                    self.assertEqual(params["schema_version"], 1)
                    self.assertEqual(params["dataset"], "toy")
                    self.assertEqual(params["method_tag"], tag)
                    self.assertEqual(params["seed"], seed)
                    self.assertEqual(params["inputrep"], "tfidf")
                    self.assertEqual(params["n_folds"], 3)
                    self.assertEqual(len(params["folds"]), 3)
                    self.assertEqual(saida["dataset"], "toy")
                    self.assertEqual(saida["method"], tag)
                    for key in ("reducion", "time_for_reduce", "original_len", "reduced_len",
                                "time_mean", "reduction_mean", "reduced_len_mean", "original_len_mean"):
                        self.assertIn(key, saida["info"])

                for f in range(3):
                    base_tr = set(base_splits.loc[f].train_idxs)
                    base_te = list(base_splits.loc[f].test_idxs)
                    bio_tr = list(bio_split.loc[f].train_idxs)
                    rnd_tr = list(rnd_split.loc[f].train_idxs)

                    # Exact kept-count matching
                    self.assertEqual(len(rnd_tr), len(bio_tr))
                    self.assertEqual(bio_saida["info"]["reduced_len"][f], len(bio_tr))
                    self.assertEqual(rnd_saida["info"]["reduced_len"][f], len(rnd_tr))
                    self.assertEqual(bio_params["folds"][f]["n_kept"], len(bio_tr))
                    self.assertEqual(rnd_params["folds"][f]["n_kept"], len(rnd_tr))
                    self.assertEqual(rnd_params["folds"][f]["match"]["reference"], bio_tag)
                    self.assertEqual(rnd_params["folds"][f]["match"]["target_n_kept"], len(bio_tr))

                    # Subset validity & unchanged test set
                    self.assertTrue(set(bio_tr) <= base_tr)
                    self.assertTrue(set(rnd_tr) <= base_tr)
                    self.assertEqual(len(set(bio_tr)), len(bio_tr))
                    self.assertEqual(len(set(rnd_tr)), len(rnd_tr))
                    self.assertEqual(list(bio_split.loc[f].test_idxs), base_te)
                    self.assertEqual(list(rnd_split.loc[f].test_idxs), base_te)

                    # Timing fields recorded
                    self.assertGreaterEqual(bio_params["folds"][f]["time_tfidf_seconds"], 0.0)
                    self.assertGreaterEqual(bio_params["folds"][f]["time_biois_seconds"], 0.0)
                    self.assertGreater(bio_params["folds"][f]["vocab_size"], 0)

    def test_skips_completed_seeds_when_not_overwriting(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_text_dataset(tmp, n_samples=150, n_folds=3)
            out = os.path.join(tmp, "out")
            run_biois_tfidf.run_dataset(dataset="toy", datain=tmp, out=out, folds=3, seeds=[1])
            p = os.path.join(out, "selection", "toy", "saida_biois-tfidf-seed1.json")
            mtime1 = os.path.getmtime(p)

            # Second call with overwrite=False must not rewrite existing files
            run_biois_tfidf.run_dataset(dataset="toy", datain=tmp, out=out, folds=3, seeds=[1], overwrite=False)
            self.assertEqual(os.path.getmtime(p), mtime1)


if __name__ == "__main__":
    unittest.main()
