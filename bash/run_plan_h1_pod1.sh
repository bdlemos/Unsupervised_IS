#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# Plan H1 — Pod 1:
#   1. biO-IS Jina-v5 selection timing on RTX 4090 (8 datasets x 10 folds)
#   2. 2x2 Crossover (h1-esae-at-bio, h1-bio-at-esae) on 8 datasets (160 folds)
#   3. Fixed pre-selection 10% validation control on ohsumed, reuters90, webkb
#      (5 arms x 3 datasets x 10 folds = 150 folds)
# Total: ~18 h GPU on 1x RTX 4090.
# ══════════════════════════════════════════════════════════════════════════════
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
export RESULTS_DIR="${RESULTS_DIR:-${ROOT_DIR}/results/exp-h1-pod1}"
export DATASETS_DIR="${DATASETS_DIR:-${ROOT_DIR}/datasets}"
DATASETS_8="${DATASETS_8:-yelp_reviews,trec,webkb,mpqa,sst1,reuters90,ohsumed,20ng}"
DATASETS_FV="${DATASETS_FV:-ohsumed,reuters90,webkb}"
MODEL_CONFIG="${MODEL_CONFIG:-modernbert}"
FOLDS="${FOLDS:-10}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
DRY_RUN="${DRY_RUN:-0}"
OVERWRITE="${OVERWRITE:-0}"

if [[ -d "/app/venv" ]]; then
    export VENV_PATH="/app/venv"
else
    export VENV_PATH="${VENV_PATH:-${ROOT_DIR}/venv}"
fi
PY="${VENV_PATH}/bin/python"
[[ -x "${PY}" ]] || PY="${VENV_PATH}/bin/python3"

echo "═══════════════════════════════════════════════════════════════════"
echo "  Plan H1 — Pod 1 (2x2 Crossover + biO-IS Timing + Fixed-Val)"
echo "  ROOT_DIR:    ${ROOT_DIR}"
echo "  RESULTS_DIR: ${RESULTS_DIR}"
echo "  DATASETS_8:  ${DATASETS_8}"
echo "  DATASETS_FV: ${DATASETS_FV}"
echo "═══════════════════════════════════════════════════════════════════"

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[DRY_RUN] Preflight OK."
    exit 0
fi

mkdir -p "${RESULTS_DIR}/instance_selection"
OW_FLAG=""
[[ "${OVERWRITE}" == "1" ]] && OW_FLAG="--overwrite"

# 1. biO-IS Jina-v5 timing on this RTX 4090
if [[ ! -f "${RESULTS_DIR}/biois_jina_timing.csv" ]] || [[ "${OVERWRITE}" == "1" ]]; then
    echo ">>> [1/5] Benchmarking biO-IS (Jina-v5) selection time..."
    (
        cd "${ROOT_DIR}/unsupervised-is"
        "${PY}" scripts/run_h1_2x2_and_fixval.py \
            --mode bench_biois \
            --datasets "${DATASETS_8}" \
            --datasets-dir "${DATASETS_DIR}" \
            --out-dir "${RESULTS_DIR}/instance_selection" \
            --out-csv "${RESULTS_DIR}/biois_jina_timing.csv" \
            --folds "${FOLDS}"
    )
fi

# 2. Generate 2x2 crossover splits
echo ">>> [2/5] Generating 2x2 crossover splits (h1-esae-at-bio, h1-bio-at-esae)..."
(
    cd "${ROOT_DIR}/unsupervised-is"
    "${PY}" scripts/run_h1_2x2_and_fixval.py \
        --mode 2x2 \
        --datasets "${DATASETS_8}" \
        --datasets-dir "${DATASETS_DIR}" \
        --out-dir "${RESULTS_DIR}/instance_selection" \
        --folds "${FOLDS}" ${OW_FLAG}
)

# 3. Classify 2x2 crossover via atcBench (160 folds)
echo ">>> [3/5] Classifying 2x2 crossover via atcBench (160 folds)..."
(
    cd "${ROOT_DIR}/atcBench"
    RESULTS_DIR="${RESULTS_DIR}" bash run.sh \
        --num-processes "${NUM_PROCESSES}" \
        --methods "h1-esae-at-bio,h1-bio-at-esae" \
        --datasets "${DATASETS_8}" \
        --model-config "${MODEL_CONFIG}"
)

# 4. Generate Fixed-Val splits (3 datasets x 5 arms)
echo ">>> [4/5] Generating Fixed-Val splits (${DATASETS_FV})..."
(
    cd "${ROOT_DIR}/unsupervised-is"
    "${PY}" scripts/run_h1_2x2_and_fixval.py \
        --mode fixval \
        --datasets "${DATASETS_FV}" \
        --datasets-dir "${DATASETS_DIR}" \
        --out-dir "${RESULTS_DIR}/instance_selection" \
        --folds "${FOLDS}" ${OW_FLAG}
)

# 5. Classify Fixed-Val via atcBench (150 folds)
echo ">>> [5/5] Classifying Fixed-Val via atcBench (150 folds)..."
(
    cd "${ROOT_DIR}/atcBench"
    RESULTS_DIR="${RESULTS_DIR}" bash run.sh \
        --num-processes "${NUM_PROCESSES}" \
        --methods "fv-no-is,fv-biois,fv-rnd-bio,fv-esae,fv-rnd-esae" \
        --datasets "${DATASETS_FV}" \
        --model-config "${MODEL_CONFIG}"
)

echo "✅ Plan H1 Pod 1 COMPLETE!"
