#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# Plan 2026-12, block G4: E2SC + matched random x3, LEGACY regime, 19 datasets
# ══════════════════════════════════════════════════════════════════════════════
#
# Tests whether E2SC (the strongest supervised IS method in the 2026-09 main table,
# method tag `e2sc-is` in jina-v5) outperforms uniform random removal at E2SC's exact
# per-fold kept count across all 19 legacy datasets, with both arms classified in the
# exact same regime (modernbert_legacy) and machine:
#   - e2sc-is                            (re-classified on its saved split_10_e2sc-is.pkl, 1 run)
#   - fx-matche2sc-is-global-seed{1,2,3} (uniform random at E2SC's exact per-fold count, 3 seeds)
# Total: 19 datasets x 4 methods x 10 folds = 760 fine-tunings.
# No-IS is not re-run here (Block C already has legacy No-IS on all 19 datasets).
#
# DATASETS is overridable so the 19 datasets can also be split across multiple GPU pods.
# REFERENCE defaults to `e2sc-is` (matching 2026-09 `split_10_e2sc-is.pkl`), overridable via REFERENCE=...
#
# Usage:
#   DRY_RUN=1 bash bash/run_plan_g4_e2sc19.sh
#   bash bash/run_plan_g4_e2sc19.sh
#   DATASETS=mpqa,trec,sst2 bash bash/run_plan_g4_e2sc19.sh
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
RESULTS_BASE="${RESULTS_BASE:-${ROOT_DIR}/results}"
# The 19 datasets of paper/gen_main_table.py, roughly ascending size (overridable for pod splitting)
DATASETS="${DATASETS:-mpqa,trec,sst2,twitter,vader_movie,movie_review,sst1,pang_movie,subj,yelp_reviews,wos5736,reuters90,webkb,wos11967,ohsumed,20ng,acm,dblp,books}"
REFERENCE="${REFERENCE:-e2sc-is}"
SEEDS="${SEEDS-1 2 3}"

MODEL_CONFIG=modernbert_legacy \
REFERENCE="${REFERENCE}" \
SEEDS="${SEEDS}" \
INCLUDE_NO_IS=0 \
DATASETS="${DATASETS}" \
ANCHOR_DATASETS="${DATASETS}" \
RESULTS_DIR="${RESULTS_DIR:-${RESULTS_BASE}/exp-g4-e2sc19-legacy}" \
    bash "${SCRIPT_DIR}/run_random_at_biois.sh"
