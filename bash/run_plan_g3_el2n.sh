#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# Plan 2026-12, G3 (D-R5): EL2N at biO-IS's per-fold rate, ModernBERT CURRENT regime
# ══════════════════════════════════════════════════════════════════════════════
#
# Tests whether a training-dynamics supervised criterion (EL2N; Paul et al., 2021;
# Fayyaz et al., 2022) outperforms uniform random removal at biO-IS's exact per-fold
# kept count across the 8 controlled datasets.
#
# Paired baselines already exist under ModernBERT (current regime):
#   - Block A (results/exp-consolidation-current): biO-IS (biois) and paired random
#     at biO-IS's per-fold count (fx-matchbiois-global-seed{1,2,3}).
#   - Factorial (experiments/2026-11_factorial-rate-selection): No-IS (no-is).
#
# For each (dataset, fold):
#   1. Runs PROBE_SEEDS (default: 1 2 3) short ModernBERT probes (PROBE_EPOCHS=2)
#      strictly on the fold's training set (zero test-fold leakage).
#   2. Averages EL2N scores across probe seeds, saves raw scores (.npz/.json) so
#      other pruning rates can be inspected without re-running GPU probes, and keeps
#      the top-target_n_kept highest-EL2N instances matching biO-IS's per-fold count.
#   3. Classifies `el2n-matchbiois` with atcBench/run.sh under conf/model/modernbert.yaml.
#
# Decision: IC/notes/decisions/2026-12-01_plano-resposta-revisao.md (D-R5 / G3)
#
# Usage:
#   DRY_RUN=1 bash bash/run_plan_g3_el2n.sh        # print plan, verify biO-IS splits, exit
#   bash bash/run_plan_g3_el2n.sh                  # run EL2N selection + ModernBERT classification
#   SAVE_PER_SEED=1 bash bash/run_plan_g3_el2n.sh  # also save per-seed splits (no extra probes)
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
RESULTS_BASE="${RESULTS_BASE:-${ROOT_DIR}/results}"

DATASETS="${DATASETS:-yelp_reviews,trec,webkb,mpqa,sst1,reuters90,ohsumed,20ng}"
MODEL_CONFIG="${MODEL_CONFIG:-modernbert}"
PROBE_EPOCHS="${PROBE_EPOCHS:-2}"
PROBE_SEEDS="${PROBE_SEEDS:-1 2 3}"
METHOD_TAG="${METHOD_TAG:-el2n-matchbiois}"
REFERENCE="biois"
FOLDS=10
SAVE_PER_SEED="${SAVE_PER_SEED:-0}"
CLASSIFY_PER_SEED="${CLASSIFY_PER_SEED:-0}"
OVERWRITE="${OVERWRITE:-0}"

RESULTS_DIR="${RESULTS_DIR:-${RESULTS_BASE}/exp-g3-el2n}"
MATCH_SELECTION_DIR="${MATCH_SELECTION_DIR:-${ROOT_DIR}/results/jina-results/jina-v5/instance_selection/selection}"
export DATASETS_DIR="${DATASETS_DIR:-${ROOT_DIR}/datasets}"
export MODEL_CONFIG
export MATCH_SELECTION_DIR
export RESULTS_DIR

if [[ -d "/app/venv" ]]; then
    export VENV_PATH="/app/venv"
else
    export VENV_PATH="${VENV_PATH:-${ROOT_DIR}/venv}"
fi

if [[ -x "${VENV_PATH}/bin/python" ]]; then
    PYTHON_BIN="${VENV_PATH}/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
else
    PYTHON_BIN="python"
fi

MODEL_YAML="${ROOT_DIR}/atcBench/conf/model/${MODEL_CONFIG}.yaml"
MODEL_TAG="$(awk '/^model_tag:/ {print $2}' "${MODEL_YAML}" 2>/dev/null || true)"
if [[ -z "${MODEL_TAG}" ]]; then
    echo "ERROR: no model_tag in ${MODEL_YAML}"
    exit 1
fi

classify_methods=("${METHOD_TAG}")
if [[ "${SAVE_PER_SEED}" == "1" && "${CLASSIFY_PER_SEED}" == "1" ]]; then
    for s in ${PROBE_SEEDS}; do
        classify_methods+=("${METHOD_TAG}-seed${s}")
    done
fi
CLASSIFY_METHODS="$(IFS=,; echo "${classify_methods[*]}")"

IFS=',' read -ra dataset_list <<< "${DATASETS}"
n_datasets="${#dataset_list[@]}"
read -ra seed_list <<< "${PROBE_SEEDS}"
n_seeds="${#seed_list[@]}"

echo "═══════════════════════════════════════════════════════════════════"
echo "  Plan 2026-12 G3: EL2N at biO-IS rate (${MODEL_CONFIG})"
echo "  Datasets:      ${DATASETS} (${n_datasets} datasets)"
echo "  Probe model:   conf/model/${MODEL_CONFIG}.yaml (tag=${MODEL_TAG})"
echo "  Probe setup:   epochs=${PROBE_EPOCHS}, seeds=[${PROBE_SEEDS}] (${n_seeds} probes/fold)"
echo "  Method tag:    ${METHOD_TAG} (save_per_seed=${SAVE_PER_SEED})"
echo "  biO-IS from:   ${MATCH_SELECTION_DIR}/<dataset>/split_${FOLDS}_${REFERENCE}.pkl"
echo "  Probes total:  ${n_datasets} × ${FOLDS} folds × ${n_seeds} seeds = $((n_datasets * FOLDS * n_seeds)) short probes"
echo "  Fine-tunings:  ${n_datasets} × ${#classify_methods[@]} methods × ${FOLDS} folds = $((n_datasets * ${#classify_methods[@]} * FOLDS))"
echo "  Paired rnd:    reused from Block A (exp-consolidation-current: fx-matchbiois-global-seed{1,2,3})"
echo "  Results Dir:   ${RESULTS_DIR}"
echo "═══════════════════════════════════════════════════════════════════"

# Verify every dataset has its biO-IS reference split before starting
missing=()
for dataset in "${dataset_list[@]}"; do
    reference_split="${MATCH_SELECTION_DIR}/${dataset}/split_${FOLDS}_${REFERENCE}.pkl"
    if [[ -f "${reference_split}" ]]; then
        reduction="$("${PYTHON_BIN}" -c "import json,sys; i=json.load(open(sys.argv[1]))['info']; print(f\"{sum(1-k/n for k,n in zip(i['reduced_len'],i['original_len']))/len(i['reduced_len']):.2%}\")" \
            "${MATCH_SELECTION_DIR}/${dataset}/saida_${REFERENCE}.json" 2>/dev/null || echo "?")"
        echo "  [ok] ${dataset}: biO-IS mean reduction ${reduction}"
    else
        missing+=("${reference_split}")
    fi
done
if [[ "${#missing[@]}" -gt 0 ]]; then
    echo "ERROR: biO-IS selection splits not found (set MATCH_SELECTION_DIR to the folder holding <dataset>/split_${FOLDS}_${REFERENCE}.pkl):"
    printf '  %s\n' "${missing[@]}"
    exit 1
fi

if [[ -n "${DRY_RUN:-}" ]]; then
    echo "DRY_RUN=1: selection methods to classify -> ${CLASSIFY_METHODS}"
    exit 0
fi

GIT_COMMIT="${GIT_COMMIT:-$(git -C "${ROOT_DIR}" rev-parse HEAD 2>/dev/null || echo unknown)}"
export GIT_COMMIT

# Step 1: EL2N probe scoring + matched-rate instance selection
SEL_ARGS=(
    --datasets "${DATASETS}"
    --datain "${DATASETS_DIR}"
    --out "${RESULTS_DIR}/instance_selection"
    --match-dir "${MATCH_SELECTION_DIR}"
    --reference "${REFERENCE}"
    --folds "${FOLDS}"
    --method-tag "${METHOD_TAG}"
    --mode avg
    --probe-epochs "${PROBE_EPOCHS}"
    --probe-seeds "${PROBE_SEEDS}"
    --model-config "${MODEL_YAML}"
)
if [[ "${SAVE_PER_SEED}" == "1" ]]; then
    SEL_ARGS+=(--save-per-seed)
fi
if [[ "${OVERWRITE}" == "1" ]]; then
    SEL_ARGS+=(--overwrite)
fi

echo ""
echo "[Step 1/2] Running EL2N probe & selection..."
(
    cd "${ROOT_DIR}/unsupervised-is"
    "${PYTHON_BIN}" scripts/run_el2n_selection.py "${SEL_ARGS[@]}"
)

# Step 2: Classify EL2N-selected splits with ModernBERT (current regime)
echo ""
echo "[Step 2/2] Classifying EL2N splits with atcBench (${MODEL_CONFIG})..."
(
    cd "${ROOT_DIR}/atcBench"
    RESULTS_DIR="${RESULTS_DIR}" bash run.sh \
        --num-processes 1 \
        --methods "${CLASSIFY_METHODS}" \
        --datasets "${DATASETS}" \
        --model-config "${MODEL_CONFIG}"
)

echo ""
echo "═══════════════════════════════════════════════════════════════════"
echo "  Plan 2026-12 G3 (EL2N) COMPLETE — results in ${RESULTS_DIR}"
echo "═══════════════════════════════════════════════════════════════════"
