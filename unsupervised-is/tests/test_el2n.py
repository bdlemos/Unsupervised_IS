"""CPU-only unit tests for EL2N scoring, selection, zero-leakage guarantees, and output schemas.

Run with either:
    python3 -m unittest tests/test_el2n.py -v
or:
    pytest tests/test_el2n.py -v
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

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_TESTS_DIR)
_SCRIPTS_DIR = os.path.join(_ROOT_DIR, "scripts")
for _p in (_ROOT_DIR, _SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_el2n_selection  # noqa: E402
from src.iSel.el2n import (  # noqa: E402
    EL2NProbeConfig,
    average_seed_scores,
    compute_el2n_scores,
    load_probe_config_from_yaml,
    select_top_el2n_indices,
    softmax_logits,
)


class TestEL2NFormula(unittest.TestCase):
    """Verify exact EL2N = ||p(x) - one_hot(y)||_2 formula for binary and multiclass."""

    def test_binary_exact_l2_norm(self):
        probs = np.array([
            [1.0, 0.0],   # y=0 -> perfect -> 0.0
            [0.0, 1.0],   # y=0 -> worst   -> sqrt(2)
            [0.7, 0.3],   # y=0 -> sqrt((0.7-1)^2 + 0.3^2) = sqrt(0.18)
            [0.2, 0.8],   # y=1 -> sqrt(0.2^2 + (0.8-1)^2) = sqrt(0.08)
            [0.5, 0.5],   # y=1 -> sqrt(0.25 + 0.25) = sqrt(0.5)
        ], dtype=np.float64)
        labels = np.array([0, 0, 0, 1, 1], dtype=np.int64)

        scores = compute_el2n_scores(probs, labels, from_logits=False)
        expected = np.array([
            0.0,
            np.sqrt(2.0),
            np.sqrt(0.3**2 + 0.3**2),
            np.sqrt(0.2**2 + 0.2**2),
            np.sqrt(0.5),
        ], dtype=np.float64)
        np.testing.assert_allclose(scores, expected, rtol=1e-12, atol=1e-12)

    def test_multiclass_exact_l2_norm(self):
        probs = np.array([
            [0.1, 0.6, 0.3],             # y=1 -> sqrt(0.1^2 + (-0.4)^2 + 0.3^2) = sqrt(0.26)
            [0.25, 0.25, 0.25, 0.25],    # tested separately below
        ][:1], dtype=np.float64)
        labels = np.array([1], dtype=np.int64)
        scores = compute_el2n_scores(probs, labels, from_logits=False)
        np.testing.assert_allclose(scores, [np.sqrt(0.01 + 0.16 + 0.09)], rtol=1e-12, atol=1e-12)

        # 5-class uniform distribution: ||(1/5,...,1/5) - e_k||_2 = sqrt((4/5)^2 + 4*(1/5)^2) = sqrt(20/25)
        probs5 = np.full((5, 5), 0.2, dtype=np.float64)
        labels5 = np.arange(5, dtype=np.int64)
        scores5 = compute_el2n_scores(probs5, labels5, from_logits=False)
        np.testing.assert_allclose(scores5, np.full(5, np.sqrt(0.8)), rtol=1e-12, atol=1e-12)

    def test_from_logits_matches_explicit_softmax_and_is_stable(self):
        logits = np.array([
            [2.0, -1.0, 0.5],
            [-3.0, 1.5, 1.5],
            [1000.0, -1000.0, -1000.0],  # extreme logits must not overflow
        ], dtype=np.float64)
        labels = np.array([0, 2, 0], dtype=np.int64)

        probs = softmax_logits(logits)
        expected = np.array([
            np.sqrt(np.sum((probs[i] - np.eye(3)[labels[i]]) ** 2))
            for i in range(len(labels))
        ])
        got = compute_el2n_scores(logits, labels, from_logits=True)
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(got[2], 0.0, places=12)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            compute_el2n_scores(np.array([0.5, 0.5]), np.array([0]))  # 1D
        with self.assertRaises(ValueError):
            compute_el2n_scores(np.array([[0.5, 0.5]]), np.array([2]))  # label out of range
        with self.assertRaises(ValueError):
            compute_el2n_scores(np.array([[0.5, 0.5]]), np.array([0, 1]))  # length mismatch


class TestEL2NAveragingAndSelection(unittest.TestCase):
    """Verify multi-seed averaging and exact top-k pruning of lowest-EL2N instances."""

    def test_average_seed_scores_and_prune_lowest(self):
        # 6 training instances scored by 3 probe seeds
        seed1 = np.array([0.10, 0.90, 0.40, 0.80, 0.20, 0.60])
        seed2 = np.array([0.20, 0.70, 0.50, 0.60, 0.10, 0.90])
        seed3 = np.array([0.30, 0.80, 0.30, 0.70, 0.30, 0.90])
        # Exact means: [0.20, 0.80, 0.40, 0.70, 0.20, 0.80]
        mean = average_seed_scores({1: seed1, 2: seed2, 3: seed3})
        np.testing.assert_allclose(mean, [0.20, 0.80, 0.40, 0.70, 0.20, 0.80], rtol=1e-12)

        # Keep top 3: indices 1 (0.80), 5 (0.80), 3 (0.70) -> sorted ascending: [1, 3, 5]
        kept3 = select_top_el2n_indices(mean, target_n_kept=3)
        self.assertEqual(kept3.tolist(), [1, 3, 5])

        # Keep top 4: adds index 2 (0.40) -> [1, 2, 3, 5]
        kept4 = select_top_el2n_indices(mean, target_n_kept=4)
        self.assertEqual(kept4.tolist(), [1, 2, 3, 5])

        # Tie-breaking for top 1 between index 1 (0.80) and index 5 (0.80): smaller index wins
        kept1 = select_top_el2n_indices(mean, target_n_kept=1)
        self.assertEqual(kept1.tolist(), [1])

        # Keep all 6
        kept_all = select_top_el2n_indices(mean, target_n_kept=6)
        self.assertEqual(kept_all.tolist(), [0, 1, 2, 3, 4, 5])

    def test_select_rejects_invalid_target_n_kept(self):
        scores = np.array([0.1, 0.2, 0.3])
        for bad_k in (0, -1, 4):
            with self.assertRaises(ValueError):
                select_top_el2n_indices(scores, target_n_kept=bad_k)

    def test_load_modernbert_yaml_config(self):
        yaml_path = os.path.abspath(
            os.path.join(_ROOT_DIR, "..", "atcBench", "conf", "model", "modernbert.yaml")
        )
        cfg = load_probe_config_from_yaml(yaml_path, probe_epochs=2)
        self.assertEqual(cfg.model_name, "answerdotai/ModernBERT-base")
        self.assertEqual(cfg.model_tag, "modernbert")
        self.assertEqual(cfg.max_len, 256)
        self.assertEqual(cfg.batch_size, 32)
        self.assertAlmostEqual(cfg.lr, 5e-5)
        self.assertEqual(cfg.probe_epochs, 2)
        self.assertAlmostEqual(cfg.weight_decay_rate, 0.01)
        self.assertAlmostEqual(cfg.max_grad_norm, 1.0)
        self.assertAlmostEqual(cfg.warmup_ratio, 0.06)


class TestEL2NRunnerEndToEnd(unittest.TestCase):
    """End-to-end runner tests with synthetic dataset and mock probe (CPU-only)."""

    def _make_synthetic_workspace(self, root: str, n_docs: int = 30, n_folds: int = 3):
        ds_dir = os.path.join(root, "datasets", "toy")
        splits_dir = os.path.join(ds_dir, "splits")
        os.makedirs(splits_dir, exist_ok=True)

        # Unique text per document so we can verify zero test-fold leakage directly!
        texts = [f"doc_{i:03d}" for i in range(n_docs)]
        labels = [str(i % 3) for i in range(n_docs)]
        with open(os.path.join(ds_dir, "texts.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(texts) + "\n")
        with open(os.path.join(ds_dir, "score.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(labels) + "\n")

        # 3 disjoint test folds of size 10 each -> train size 20 each
        base_rows = []
        for f in range(n_folds):
            test_idxs = list(range(f * 10, (f + 1) * 10))
            train_idxs = [i for i in range(n_docs) if i not in test_idxs]
            base_rows.append({"train_idxs": train_idxs, "test_idxs": test_idxs})
        base_df = pd.DataFrame(base_rows)
        with open(os.path.join(splits_dir, f"split_{n_folds}.pkl"), "wb") as fh:
            pickle.dump(base_df, fh)

        # Reference biO-IS split with different per-fold kept counts: [12, 15, 11]
        ref_counts = [12, 15, 11]
        ref_rows = []
        for f in range(n_folds):
            ref_rows.append({
                "train_idxs": base_rows[f]["train_idxs"][: ref_counts[f]],
                "test_idxs": base_rows[f]["test_idxs"],
            })
        match_dir = os.path.join(root, "match_biois")
        os.makedirs(os.path.join(match_dir, "toy"), exist_ok=True)
        with open(os.path.join(match_dir, "toy", f"split_{n_folds}_biois.pkl"), "wb") as fh:
            pickle.dump(pd.DataFrame(ref_rows), fh)

        return base_df, ref_counts, os.path.join(root, "datasets"), match_dir, os.path.join(root, "out")

    def test_zero_leakage_exact_counts_and_output_schemas(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_df, ref_counts, datain, match_dir, out = self._make_synthetic_workspace(tmp)
            seen_calls: list[tuple[int, list[str]]] = []

            def mock_probe(train_texts, train_labels, num_classes, seed, config):
                seen_calls.append((seed, list(train_texts)))
                # Deterministic logits derived from doc id and seed so we can verify exact selection
                logits = np.zeros((len(train_texts), num_classes), dtype=np.float64)
                for pos, txt in enumerate(train_texts):
                    doc_id = int(txt.split("_")[1])
                    # Make higher doc_id harder (lower logit on true class), with slight seed offset
                    true_c = int(train_labels[pos])
                    logits[pos, :] = 0.0
                    logits[pos, true_c] = 3.0 - 0.1 * doc_id + 0.05 * seed
                return compute_el2n_scores(logits, train_labels, from_logits=True)

            cfg = EL2NProbeConfig(probe_epochs=2)
            res = run_el2n_selection.run_dataset_el2n(
                dataset="toy",
                datain=datain,
                out=out,
                match_dir=match_dir,
                config=cfg,
                probe_seeds=(1, 2, 3),
                folds=3,
                reference="biois",
                method_tag="el2n-matchbiois",
                save_per_seed=True,
                overwrite=True,
                probe_fn=mock_probe,
            )
            self.assertFalse(res["skipped"])

            # 3 folds x 3 seeds = 9 probe calls; verify zero test-fold leakage in every call!
            self.assertEqual(len(seen_calls), 9)
            for f in range(3):
                test_docs = {f"doc_{i:03d}" for i in base_df.loc[f].test_idxs}
                train_docs = {f"doc_{i:03d}" for i in base_df.loc[f].train_idxs}
                for s_idx in range(3):
                    _seed, docs_seen = seen_calls[f * 3 + s_idx]
                    self.assertEqual(set(docs_seen), train_docs)
                    self.assertTrue(set(docs_seen).isdisjoint(test_docs))

            # Check primary averaged split pkl & idxinfold pkl
            sel_dir = os.path.join(out, "selection", "toy")
            split_df = pd.read_pickle(os.path.join(sel_dir, "split_3_el2n-matchbiois.pkl"))
            idxinfold_df = pd.read_pickle(os.path.join(sel_dir, "split_3_el2n-matchbiois_idxinfold.pkl"))
            self.assertEqual(len(split_df), 3)
            self.assertEqual(len(idxinfold_df), 3)

            for f in range(3):
                kept_global = split_df.loc[f].train_idxs
                test_global = split_df.loc[f].test_idxs
                base_train = list(base_df.loc[f].train_idxs)
                base_test = list(base_df.loc[f].test_idxs)

                self.assertEqual(len(kept_global), ref_counts[f])
                self.assertEqual(test_global, base_test)
                self.assertTrue(set(kept_global) <= set(base_train))
                self.assertTrue(set(kept_global).isdisjoint(set(base_test)))
                # Because higher doc_id has higher EL2N in mock_probe, top-k must be the largest doc_ids in train
                expected_top = sorted(base_train)[-ref_counts[f]:]
                self.assertEqual(kept_global, expected_top)
                # idxinfold translates cleanly back to global
                translated = [base_train[i] for i in idxinfold_df.loc[f].train_idxs]
                self.assertEqual(translated, kept_global)

            # Check saida_el2n-matchbiois.json schema
            with open(os.path.join(sel_dir, "saida_el2n-matchbiois.json"), "r", encoding="utf-8") as fh:
                saida = json.load(fh)
            self.assertEqual(saida["dataset"], "toy")
            self.assertEqual(saida["method"], "el2n-matchbiois")
            self.assertEqual(saida["info"]["original_len"], [20, 20, 20])
            self.assertEqual(saida["info"]["reduced_len"], ref_counts)
            self.assertEqual(len(saida["info"]["reducion"]), 3)
            self.assertEqual(len(saida["info"]["time_for_reduce"]), 3)
            self.assertAlmostEqual(
                saida["info"]["reduction_mean"],
                np.mean([(20 - k) / 20 for k in ref_counts]),
            )

            # Check split_3_el2n-matchbiois_params.json schema
            with open(os.path.join(sel_dir, "split_3_el2n-matchbiois_params.json"), "r", encoding="utf-8") as fh:
                params = json.load(fh)
            self.assertEqual(params["schema_version"], 1)
            self.assertEqual(params["n_folds"], 3)
            self.assertEqual(len(params["folds"]), 3)
            for f, fd in enumerate(params["folds"]):
                self.assertEqual(fd["fold"], f)
                self.assertEqual(fd["n_train"], 20)
                self.assertEqual(fd["n_kept"], ref_counts[f])
                self.assertEqual(fd["match"]["target_n_kept"], ref_counts[f])
                self.assertEqual(fd["el2n"]["probe_seeds"], [1, 2, 3])
                self.assertEqual(fd["el2n"]["probe_epochs"], 2)
                self.assertGreaterEqual(fd["el2n"]["kept_score_min"], fd["el2n"]["pruned_score_max"])

            # Check raw scores .npz and .json files
            scores_dir = os.path.join(out, "scores", "toy")
            for f in range(3):
                npz = np.load(os.path.join(scores_dir, f"fold_{f}_scores.npz"))
                self.assertIn("mean_scores", npz.files)
                self.assertIn("global_train_idxs", npz.files)
                for s in (1, 2, 3):
                    self.assertIn(f"seed_{s}", npz.files)
                np.testing.assert_allclose(
                    npz["mean_scores"],
                    (npz["seed_1"] + npz["seed_2"] + npz["seed_3"]) / 3.0,
                )
                with open(os.path.join(scores_dir, f"fold_{f}_scores.json"), "r", encoding="utf-8") as fh:
                    s_meta = json.load(fh)
                self.assertEqual(s_meta["fold"], f)
                self.assertEqual(s_meta["n_train"], 20)

            # Check --save-per-seed artifacts
            for s in (1, 2, 3):
                s_pkl = os.path.join(sel_dir, f"split_3_el2n-matchbiois-seed{s}.pkl")
                s_saida = os.path.join(sel_dir, f"saida_el2n-matchbiois-seed{s}.json")
                s_params = os.path.join(sel_dir, f"split_3_el2n-matchbiois-seed{s}_params.json")
                self.assertTrue(os.path.isfile(s_pkl))
                self.assertTrue(os.path.isfile(s_saida))
                self.assertTrue(os.path.isfile(s_params))

            # Check skip-if-exists when overwrite=False
            res_skip = run_el2n_selection.run_dataset_el2n(
                dataset="toy",
                datain=datain,
                out=out,
                match_dir=match_dir,
                config=cfg,
                probe_seeds=(1, 2, 3),
                folds=3,
                overwrite=False,
                probe_fn=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should have skipped!")),
            )
            self.assertTrue(res_skip["skipped"])


if __name__ == "__main__":
    unittest.main()
