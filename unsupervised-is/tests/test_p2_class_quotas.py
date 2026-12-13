"""CPU-only unit tests for P2 class-quota and proportional controls (run_p2_class_quotas.py)."""

from __future__ import annotations

from collections import Counter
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
for p in (_ROOT_DIR, _SCRIPTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_p2_class_quotas as p2  # noqa: E402


def _write_pkl(path: str, df: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(df, fh)


def _read_pkl(path: str) -> pd.DataFrame:
    with open(path, "rb") as fh:
        return pickle.load(fh)


class TestLowerQuartileRareClasses(unittest.TestCase):
    def test_cutoff_positions_match_plano_v5_table(self):
        # K = 5 -> pos 2; K = 6 -> pos 2; K = 7 -> pos 2; K = 20 -> pos 5; K = 23 -> pos 6; K = 90 -> pos 23
        expected = {5: 2, 6: 2, 7: 2, 20: 5, 23: 6, 90: 23}
        for k, exp_pos in expected.items():
            counts = {c: (c + 1) * 10 for c in range(k)}
            res = p2.compute_lower_quartile_rare_classes(counts)
            self.assertEqual(res["k_present"], k)
            self.assertEqual(res["cutoff_position_1idx"], exp_pos)
            self.assertEqual(res["rare_class_ids"], list(range(exp_pos)))
            self.assertFalse(res["all_classes_included"])

    def test_ties_at_cutoff_are_included_together(self):
        # 6 classes: counts [5, 10, 10, 10, 50, 80] -> ceil(6/4)=2 -> cutoff_freq=10
        # All classes with freq <= 10 (IDs 0, 1, 2, 3) must be included.
        counts = {0: 5, 1: 10, 2: 10, 3: 10, 4: 50, 5: 80}
        res = p2.compute_lower_quartile_rare_classes(counts)
        self.assertEqual(res["cutoff_position_1idx"], 2)
        self.assertEqual(res["cutoff_frequency"], 10)
        self.assertEqual(res["rare_class_ids"], [0, 1, 2, 3])
        self.assertFalse(res["all_classes_included"])

    def test_all_tied_flags_all_classes_included(self):
        counts = {0: 20, 1: 20, 2: 20, 3: 20, 4: 20}
        res = p2.compute_lower_quartile_rare_classes(counts)
        self.assertEqual(res["rare_class_ids"], [0, 1, 2, 3, 4])
        self.assertTrue(res["all_classes_included"])


class TestProportionalQuotas(unittest.TestCase):
    def test_largest_remainder_and_ascending_class_id_tiebreak(self):
        # 3 classes of equal size 10 (total 30), n_kept = 10 -> exact 3.333 each -> floor 3, rem 1/3 each.
        # 1 leftover slot must go to smallest class ID (class 0).
        orig = {0: 10, 1: 10, 2: 10}
        q = p2.compute_proportional_quotas(orig, n_kept=10)
        self.assertEqual(q, {0: 4, 1: 3, 2: 3})
        self.assertEqual(sum(q.values()), 10)

        # n_kept = 11 -> 2 leftover slots go to class 0 and class 1.
        q2 = p2.compute_proportional_quotas(orig, n_kept=11)
        self.assertEqual(q2, {0: 4, 1: 4, 2: 3})

    def test_largest_remainder_ordering_before_tiebreak(self):
        # orig = {0: 50, 1: 30, 2: 20} (total 100), n_kept = 7:
        # exact: c0=3.5 (rem 50), c1=2.1 (rem 10), c2=1.4 (rem 40) -> floors 3,2,1 (sum 6)
        # 1 leftover goes to c0 (rem 50).
        q = p2.compute_proportional_quotas({0: 50, 1: 30, 2: 20}, n_kept=7)
        self.assertEqual(q, {0: 4, 1: 2, 2: 1})

        # n_kept = 8: exact c0=4.0 (rem 0), c1=2.4 (rem 40), c2=1.6 (rem 60) -> floors 4,2,1 (sum 7)
        # 1 leftover goes to c2 (rem 60 > 40 > 0).
        q2 = p2.compute_proportional_quotas({0: 50, 1: 30, 2: 20}, n_kept=8)
        self.assertEqual(q2, {0: 4, 1: 2, 2: 2})

    def test_zero_quota_preserved_without_minimum_floor(self):
        # orig = {0: 98, 1: 1, 2: 1} (total 100), n_kept = 10:
        # exact: c0=9.8 (floor 9, rem 80), c1=0.1 (floor 0, rem 10), c2=0.1 (floor 0, rem 10)
        # 1 leftover goes to c0 -> quotas {0: 10, 1: 0, 2: 0}. No forced minimum quota!
        q = p2.compute_proportional_quotas({0: 98, 1: 1, 2: 1}, n_kept=10)
        self.assertEqual(q, {0: 10, 1: 0, 2: 0})


class TestEndToEndP2Pipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.dataset = "synth6"
        self.folds = 3
        self.datain = os.path.join(self.root, "datasets")
        self.biois_dir = os.path.join(self.root, "biois")
        self.fact_dir = os.path.join(self.root, "factorial")
        self.out_dir = os.path.join(self.root, "out")

        # Build 6-class imbalanced dataset with 120 docs:
        # c0: 50, c1: 30, c2: 15, c3: 12, c4: 8, c5: 5
        counts = [50, 30, 15, 12, 8, 5]
        labels = []
        for cls_idx, n in enumerate(counts):
            labels.extend([f"cls_{cls_idx}"] * n)
        self.labels = labels
        self.n_docs = len(labels)

        ds_dir = os.path.join(self.datain, self.dataset)
        os.makedirs(os.path.join(ds_dir, "splits"), exist_ok=True)
        with open(os.path.join(ds_dir, "score.txt"), "w", encoding="utf-8") as fh:
            for lbl in labels:
                fh.write(f"{lbl}\n")

        # 3 folds: disjoint test folds of 40 docs each (strided so every fold has all classes)
        base_rows = []
        for f in range(self.folds):
            test_idxs = [i for i in range(self.n_docs) if i % self.folds == f]
            train_idxs = [i for i in range(self.n_docs) if i % self.folds != f]
            base_rows.append({"train_idxs": train_idxs, "test_idxs": test_idxs})
        self.base_df = pd.DataFrame(base_rows)
        _write_pkl(os.path.join(ds_dir, "splits", f"split_{self.folds}.pkl"), self.base_df)

        # biO-IS reference selection: intentionally eliminates cls_5 completely in fold 0!
        bio_rows = []
        for f in range(self.folds):
            tr = self.base_df.loc[f].train_idxs
            te = self.base_df.loc[f].test_idxs
            kept = []
            for idx in tr:
                if f == 0 and labels[idx] == "cls_5":
                    continue  # zero-count class in fold 0!
                if idx % 2 == 0:
                    kept.append(idx)
            bio_rows.append({"train_idxs": kept, "test_idxs": te})
        self.bio_df = pd.DataFrame(bio_rows)
        _write_pkl(
            os.path.join(self.biois_dir, self.dataset, f"split_{self.folds}_biois.pkl"),
            self.bio_df,
        )

        # ESAE-IS reference selections for seeds 1, 2, 3 (different per-seed counts; seed 2 drops cls_4 in fold 1)
        self.esae_dfs = {}
        for seed in (1, 2, 3):
            esae_rows = []
            for f in range(self.folds):
                tr = self.base_df.loc[f].train_idxs
                te = self.base_df.loc[f].test_idxs
                kept = []
                for pos, idx in enumerate(tr):
                    if seed == 2 and f == 1 and labels[idx] == "cls_4":
                        continue  # zero-count class in fold 1 for seed 2
                    if (pos + seed) % 3 != 0:
                        kept.append(idx)
                esae_rows.append({"train_idxs": kept, "test_idxs": te})
            df_s = pd.DataFrame(esae_rows)
            self.esae_dfs[seed] = df_s
            _write_pkl(
                os.path.join(
                    self.fact_dir,
                    self.dataset,
                    f"split_{self.folds}_fx-entropy-re-seed{seed}.pkl",
                ),
                df_s,
            )

    def tearDown(self):
        self.tmp.cleanup()

    def _class_counts(self, doc_ids):
        return Counter(self.labels[i] for i in doc_ids)

    def test_qb_qe_p_exact_quotas_zero_leakage_and_reproducibility(self):
        written = p2.run_dataset(
            dataset=self.dataset,
            datain=self.datain,
            out=self.out_dir,
            biois_dir=self.biois_dir,
            factorial_dir=self.fact_dir,
            arms="QB,QE,P",
            folds=self.folds,
            seeds=[1, 2, 3],
            overwrite=False,
        )
        self.assertEqual(len(written), 9)

        # 1. Verify QB matches exact biO-IS per-class counts (including 0 for cls_5 in fold 0)
        qb_draws_fold0 = []
        for seed in (1, 2, 3):
            tag = f"p2-qb-seed{seed}"
            df_out = _read_pkl(written[tag]["translated"])
            with open(written[tag]["params"], "r", encoding="utf-8") as fh:
                params = json.load(fh)
            for f in range(self.folds):
                out_train = list(df_out.loc[f].train_idxs)
                out_test = list(df_out.loc[f].test_idxs)
                base_train = set(self.base_df.loc[f].train_idxs)
                base_test = list(self.base_df.loc[f].test_idxs)
                ref_train = list(self.bio_df.loc[f].train_idxs)

                # Zero test-fold leakage & exact test_idxs preservation
                self.assertEqual(out_test, base_test)
                self.assertTrue(set(out_train).issubset(base_train))
                self.assertTrue(set(out_train).isdisjoint(base_test))
                self.assertEqual(len(out_train), len(set(out_train)))

                # Exact per-class counts match biO-IS
                self.assertEqual(self._class_counts(out_train), self._class_counts(ref_train))

                # Check fold 0 zero-count class recorded
                fd = params["folds"][f]
                if f == 0:
                    self.assertIn("cls_5", fd["zero_count_class_labels"])
                    self.assertEqual(fd["realized_class_counts"]["5"], 0)
                # Pre-selection lower-quartile rare classes (K=6 -> pos 2 -> cls_4, cls_5)
                self.assertEqual(fd["lower_quartile_rare_classes"]["k_present"], 6)
                self.assertEqual(fd["lower_quartile_rare_classes"]["cutoff_position_1idx"], 2)
                self.assertEqual(fd["lower_quartile_rare_classes"]["rare_class_labels"], ["cls_4", "cls_5"])
            qb_draws_fold0.append(tuple(df_out.loc[0].train_idxs))

        # Three QB seeds should produce distinct draws
        self.assertEqual(len(set(qb_draws_fold0)), 3)

        # 2. Verify QE matches each seed's exact ESAE-IS per-class counts (including 0 for cls_4 in seed 2 fold 1)
        for seed in (1, 2, 3):
            tag = f"p2-qe-seed{seed}"
            df_out = _read_pkl(written[tag]["translated"])
            with open(written[tag]["params"], "r", encoding="utf-8") as fh:
                params = json.load(fh)
            for f in range(self.folds):
                out_train = list(df_out.loc[f].train_idxs)
                ref_train = list(self.esae_dfs[seed].loc[f].train_idxs)
                self.assertEqual(self._class_counts(out_train), self._class_counts(ref_train))
                if seed == 2 and f == 1:
                    self.assertIn("cls_4", params["folds"][f]["zero_count_class_labels"])

        # 3. Verify P matches total kept of biO-IS and proportional largest-remainder quotas
        for seed in (1, 2, 3):
            tag = f"p2-prop-bio-seed{seed}"
            df_out = _read_pkl(written[tag]["translated"])
            with open(written[tag]["params"], "r", encoding="utf-8") as fh:
                params = json.load(fh)
            for f in range(self.folds):
                out_train = list(df_out.loc[f].train_idxs)
                ref_n_kept = len(self.bio_df.loc[f].train_idxs)
                self.assertEqual(len(out_train), ref_n_kept)
                fd = params["folds"][f]
                orig = {int(k): int(v) for k, v in fd["original_class_counts"].items()}
                expected_q = p2.compute_proportional_quotas(orig, n_kept=ref_n_kept)
                realized_q = {int(k): int(v) for k, v in fd["realized_class_counts"].items()}
                self.assertEqual(realized_q, expected_q)

        # 4. Reproducibility by seed: overwrite produces identical train_idxs
        snap_before = _read_pkl(written["p2-qb-seed1"]["translated"]).loc[0].train_idxs
        written2 = p2.run_dataset(
            dataset=self.dataset,
            datain=self.datain,
            out=self.out_dir,
            biois_dir=self.biois_dir,
            factorial_dir=self.fact_dir,
            arms="QB",
            folds=self.folds,
            seeds=[1],
            overwrite=True,
        )
        snap_after = _read_pkl(written2["p2-qb-seed1"]["translated"]).loc[0].train_idxs
        self.assertEqual(list(snap_before), list(snap_after))

    def test_rejects_test_fold_leakage_in_reference_split(self):
        # Corrupt biois split fold 0 by inserting a test_idx
        bad_df = self.bio_df.copy(deep=True)
        leaked_id = self.base_df.loc[0].test_idxs[0]
        bad_df.at[0, "train_idxs"] = list(bad_df.loc[0].train_idxs) + [leaked_id]
        bad_bio_dir = os.path.join(self.root, "bad_biois")
        _write_pkl(
            os.path.join(bad_bio_dir, self.dataset, f"split_{self.folds}_biois.pkl"),
            bad_df,
        )
        with self.assertRaises(ValueError):
            p2.run_dataset(
                dataset=self.dataset,
                datain=self.datain,
                out=self.out_dir,
                biois_dir=bad_bio_dir,
                arms="QB",
                folds=self.folds,
                seeds=[1],
                overwrite=True,
            )


if __name__ == "__main__":
    unittest.main()
