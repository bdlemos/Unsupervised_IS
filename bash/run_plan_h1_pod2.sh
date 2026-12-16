#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# Plan H1 — Pod 2: External Published Methods (SCDP + CCS)
#   1. SCDP (COLING 2025) at biO-IS & ESAE-IS exact fold counts (160 folds)
#   2. CCS(EL2N, no hard cutoff) (ICLR 2023) at biO-IS exact fold count (80 folds)
# Total: 240 folds (~18.8 h GPU on 1x RTX 4090, 0 probe time reusing G3 EL2N scores).
# ══════════════════════════════════════════════════════════════════════════════
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
export RESULTS_DIR="${RESULTS_DIR:-${ROOT_DIR}/results/exp-h1-pod2}"
export DATASETS_DIR="${DATASETS_DIR:-${ROOT_DIR}/datasets}"
EL2N_SCORES_DIR="${EL2N_SCORES_DIR:-${ROOT_DIR}/results/exp-g3-el2n/instance_selection/scores}"
DATASETS="${DATASETS:-yelp_reviews,trec,webkb,mpqa,sst1,reuters90,ohsumed,20ng}"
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
echo "  Plan H1 — Pod 2 (External Methods: SCDP + CCS-EL2N)"
echo "  ROOT_DIR:        ${ROOT_DIR}"
echo "  RESULTS_DIR:     ${RESULTS_DIR}"
echo "  EL2N_SCORES_DIR: ${EL2N_SCORES_DIR}"
echo "  DATASETS:        ${DATASETS}"
echo "═══════════════════════════════════════════════════════════════════"

# Preflight: check EL2N score files exist
missing=0
IFS=',' read -ra DS_ARR <<< "${DATASETS}"
for ds in "${DS_ARR[@]}"; do
    if [[ ! -f "${EL2N_SCORES_DIR}/${ds}/fold_0_scores.npz" ]]; then
        echo "WARNING: Missing EL2N scores at ${EL2N_SCORES_DIR}/${ds}/fold_0_scores.npz"
        missing=$((missing + 1))
    fi
done

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[DRY_RUN] Preflight done (missing EL2N datasets: ${missing})."
    exit 0
fi

if [[ "${missing}" -gt 0 ]]; then
    echo "ERROR: ${missing} datasets missing EL2N scores! Set EL2N_SCORES_DIR or copy scores/ first."
    exit 1
fi

mkdir -p "${RESULTS_DIR}/instance_selection"
OW_FLAG=""
[[ "${OVERWRITE}" == "1" ]] && OW_FLAG="--overwrite"

# 1. Generate SCDP + CCS(EL2N) splits (CPU, ~1-2 min total)
echo ">>> [1/2] Generating SCDP (at biO-IS & ESAE-IS counts) + CCS(EL2N, no cutoff) splits..."
(
    cd "${ROOT_DIR}/unsupervised-is"
    "${PY}" scripts/run_h1_external_methods.py \
        --mode all \
        --datasets "${DATASETS}" \
        --datasets-dir "${DATASETS_DIR}" \
        --el2n-scores-dir "${EL2N_SCORES_DIR}" \
        --out-dir "${RESULTS_DIR}/instance_selection" \
        --folds "${FOLDS}" ${OW_FLAG}
)

# 2. Classify all 3 external arms via atcBench (240 folds)
echo ">>> [2/2] Classifying SCDP & CCS(EL2N) via atcBench (240 folds)..."
(
    cd "${ROOT_DIR}/atcBench"
    RESULTS_DIR="${RESULTS_DIR}" bash run.sh \
        --num-processes "${NUM_PROCESSES}" \
        --methods "h1-scdp-at-bio,h1-scdp-at-esae,h1-ccs-el2n-at-bio" \
        --datasets "${DATASETS}" \
        --model-config "${MODEL_CONFIG}"
)

echo "✅ Plan H1 Pod 2 COMPLETE!"
