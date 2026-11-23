#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# Plan 2026-11, block E: ESAE and random at ESAE's rate, LEGACY regime, the 19 main-table datasets
# ══════════════════════════════════════════════════════════════════════════════
#
# Marcos' priority 2 on all 19 datasets (it exists only on the 8 factorial datasets, current regime).
# Both arms are re-run in the same environment as block C (biO-IS and No-IS, legacy) and the existing
# random at biO-IS's rate, so the 19-dataset table compares no-IS, biO-IS, ESAE and both randoms
# under one regime and machine:
#   fx-entropy-re-seedN      ESAE (FactorialIS reproduces entropy-sublinear-ae-is bit for bit)
#   fx-entropy-global-seedN  uniform random at the same per-fold entropy rate
# No-IS is not re-run here (block C has it). Decision: IC/notes/decisions/2026-11-23_esqueleto-decisoes.md (D8)
#
# Usage: bash bash/run_plan_e_legacy_esae.sh   (DRY_RUN=1 to print the plan)
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
RESULTS_BASE="${RESULTS_BASE:-${ROOT_DIR}/results}"

export MODEL_CONFIG=modernbert_legacy
# The 19 datasets of paper/gen_main_table.py, roughly ascending size
DATASETS="mpqa,trec,sst2,twitter,vader_movie,movie_review,sst1,pang_movie,subj,yelp_reviews,wos5736,reuters90,webkb,wos11967,ohsumed,20ng,acm,dblp,books" \
RATES="entropy" \
SELECTIONS="re global" \
SEEDS="1 2 3" \
INCLUDE_NO_IS=0 \
RESULTS_DIR="${RESULTS_BASE}/exp-legacy-esae" \
    bash "${SCRIPT_DIR}/run_factorial.sh"
