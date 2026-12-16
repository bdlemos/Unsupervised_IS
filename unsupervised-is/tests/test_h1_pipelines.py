"""Unit tests for Plan H1 pipelines (2x2 crossover, fixed-val, SCDP, CCS-EL2N)."""
from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.datasets import make_classification

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_UNSUP_DIR = os.path.dirname(_THIS_DIR)
_SCRIPTS_DIR = os.path.join(_UNSUP_DIR, "scripts")
for p in (_UNSUP_DIR, _SCRIPTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_h1_2x2_and_fixval import biois_select_to_target, split_fixed_val
from run_h1_external_methods import scdp_select, stratified_ccs_select


def test_biois_select_to_target_exact_count():
    X, y = make_classification(
        n_samples=300, n_features=12, n_informative=8, n_classes=3, random_state=7
    )
    for target_k in (250, 180, 120):
        kept, info = biois_select_to_target(X, y, target_keep_count=target_k, random_state=42)
        assert len(kept) == target_k
        assert len(np.unique(kept)) == target_k
        assert kept.min() >= 0 and kept.max() < 300
        assert info["n_removed_redundant"] + info["n_removed_noise"] + info["n_removed_fallback"] == 300 - target_k


def test_split_fixed_val_disjoint_and_complete():
    y = np.repeat(np.arange(5), 40)
    tr, va = split_fixed_val(y, test_size=0.1, random_state=2018)
    assert len(va) == 20
    assert len(tr) == 180
    assert len(set(tr.tolist()) & set(va.tolist())) == 0
    assert set(tr.tolist()) | set(va.tolist()) == set(range(200))


def test_stratified_ccs_select_exact_and_balanced():
    rng = np.random.RandomState(0)
    scores = np.concatenate([rng.uniform(0.0, 0.1, 400), rng.uniform(0.5, 1.0, 100)])
    for target_k in (50, 200, 499):
        kept, info = stratified_ccs_select(scores, target_keep_count=target_k, n_strata=50, random_state=42)
        assert len(kept) == target_k
        assert len(np.unique(kept)) == target_k
        assert info["n_strata_nonempty"] > 1


def test_stratified_ccs_constant_scores():
    scores = np.ones(100)
    kept, _ = stratified_ccs_select(scores, target_keep_count=40, n_strata=50, random_state=1)
    assert len(kept) == 40


def test_scdp_select_farthest_and_stratified_rules():
    vocab = ["medical", "cancer", "review", "movie", "sports", "hockey", "politics", "economy", "science", "space"]
    rng = np.random.RandomState(123)
    texts = [" ".join(rng.choice(vocab, size=8)) for _ in range(120)]

    kept_f, info_f = scdp_select(texts, target_keep_count=60, threshold_farthest=80, random_state=42)
    assert len(kept_f) == 60
    assert info_f["rule_triggered"] == "farthest"

    kept_s, info_s = scdp_select(texts, target_keep_count=90, threshold_farthest=80, random_state=42)
    assert len(kept_s) == 90
    assert info_s["rule_triggered"] == "stratified"
    assert info_s["weiszfeld_iters"] >= 1
