#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# Plan 2026-12, block G5: Pre-registered RE vs. random at 40%/60% + 20% policy check
# ══════════════════════════════════════════════════════════════════════════════
#
# Marcos' priority (2026-12-10):
#   1. Confirm or refute the exploratory 40%/60% RE > random trend on 6 held-out datasets
#      outside the Block B curves (yelp_reviews, mpqa, trec, webkb, reuters90, ohsumed):
#        wos5736, twitter, subj, sst1, wos11967, 20ng  (ascending size)
#      Arms: fx-r{40,60}-{re,global}-seed{1,2,3} (6 datasets x 4 arms x 3 seeds = 720 folds).
#   2. Out-of-sample check of the fixed 20% global random policy (selected from Block B curves)
#      on the 4 datasets not yet in the current-regime factorial (wos5736, twitter, subj, wos11967;
#      sst1 and 20ng already have no-is and fx-r20-global in exp-factorial):
#      Arms: no-is + fx-r20-global-seed{1,2,3} (4 datasets x 4 runs = 160 folds).
#
# Pre-registered decision: IC/notes/decisions/2026-12-10_escopo-fechado-marcos.md
#
# Usage (from Unsupervised_IS root, inside the GPU container):
#   DRY_RUN=1 bash bash/run_plan_g5_highrates.sh
#   bash bash/run_plan_g5_highrates.sh
#   INCLUDE_POLICY20=0 bash bash/run_plan_g5_highrates.sh   # skip part 2
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
RESULTS_BASE="${RESULTS_BASE:-${ROOT_DIR}/results}"
RESULTS_DIR="${RESULTS_DIR:-${RESULTS_BASE}/exp-g5-highrates}"
DATASETS_HIGH="${DATASETS_HIGH:-wos5736,twitter,subj,sst1,wos11967,20ng}"
DATASETS_POLICY="${DATASETS_POLICY:-wos5736,twitter,subj,wos11967}"
INCLUDE_POLICY20="${INCLUDE_POLICY20:-1}"

export MODEL_CONFIG=modernbert

echo "=== Part 1: RE vs. random at 40% and 60% (${DATASETS_HIGH}) ==="
DATASETS="${DATASETS_HIGH}" \
RATES="r40 r60" \
SELECTIONS="re global" \
SEEDS="1 2 3" \
INCLUDE_NO_IS=0 \
RESULTS_DIR="${RESULTS_DIR}" \
    bash "${SCRIPT_DIR}/run_factorial.sh"

if [[ "${INCLUDE_POLICY20}" == "1" ]]; then
    echo ""
    echo "=== Part 2: Out-of-sample 20% global random policy vs. No-IS (${DATASETS_POLICY}) ==="
    DATASETS="${DATASETS_POLICY}" \
    RATES="r20" \
    SELECTIONS="global" \
    SEEDS="1 2 3" \
    INCLUDE_NO_IS=1 \
    RESULTS_DIR="${RESULTS_DIR}" \
        bash "${SCRIPT_DIR}/run_factorial.sh"
fi
