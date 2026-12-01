#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# Plan 2026-12, block G1: RoBERTa (20-epoch cap + epoch-10 snapshot), CURRENT regime, 8 datasets
# ══════════════════════════════════════════════════════════════════════════════
#
# Rebuttal experiment D-R3 / G1 for SIGIR'27: tests whether RoBERTa's divergence from ModernBERT
# in Block D (4 datasets, 10 epochs, where ohsumed averaged 9.7 epochs) is due to the 10-epoch cap
# or to encoder dependence, while expanding RoBERTa to all 8 controlled datasets of Block A.
#
# Arms (all new, same machine and regime): No-IS, biO-IS (re-classified on its original split),
# and random at biO-IS's per-fold count (seeds 1-3) = 40 combos = 400 fine-tunings.
# Model: conf/model/roberta_20ep.yaml (current regime, patience 2, num_max_epochs 20,
# snapshot_epochs [10]); output under output/roberta_20ep/.
# Decision: IC/notes/decisions/2026-12-01_plano-resposta-revisao.md (D-R3 / G1)
#
# Usage: bash bash/run_plan_g1_roberta8.sh   (DRY_RUN=1 to check the biO-IS splits and print the plan)
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
RESULTS_BASE="${RESULTS_BASE:-${ROOT_DIR}/results}"
DATASETS="yelp_reviews,trec,webkb,mpqa,sst1,reuters90,ohsumed,20ng"

MODEL_CONFIG=roberta_20ep \
SEEDS="1 2 3" \
INCLUDE_NO_IS=1 \
DATASETS="${DATASETS}" \
ANCHOR_DATASETS="${DATASETS}" \
RESULTS_DIR="${RESULTS_BASE}/exp-g1-roberta8-20ep" \
    bash "${SCRIPT_DIR}/run_random_at_biois.sh"
