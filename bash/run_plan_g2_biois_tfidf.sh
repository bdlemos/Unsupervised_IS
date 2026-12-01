#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# Plan 2026-12, G2 (D-R4): biO-IS on per-fold TF-IDF (train-only fit, 3 seeds)
# + matched-rate uniform random (3 seeds), CURRENT ModernBERT regime, 8 datasets
# ══════════════════════════════════════════════════════════════════════════════
#
# Tests whether biO-IS beats matched-rate uniform random removal when run on its
# native sparse TF-IDF representation (fitted strictly on each fold's training
# texts, zero train/test leakage) instead of dense Jina-v5 embeddings, with 3
# seeds on both sides.
#
# Decision: notes/decisions/2026-12-01_plano-resposta-revisao.md (D-R4 / G2)
#
# Methods generated & benchmarked per dataset (for SEEDS="1 2 3"):
#   - biois-tfidf-seed{1,2,3}
#   - rnd-matchbiois-tfidf-seed{1,2,3}  (exact per-fold kept count of biois-tfidf-seed<N>)
#
# Usage:
#   DRY_RUN=1 bash bash/run_plan_g2_biois_tfidf.sh                 # print plan & check inputs
#   STEPS=selection bash bash/run_plan_g2_biois_tfidf.sh           # selection only (CPU)
#   STEPS=benchmark bash bash/run_plan_g2_biois_tfidf.sh           # classification only (GPU)
#   SEEDS=1 DATASETS=trec bash bash/run_plan_g2_biois_tfidf.sh     # quick single-dataset smoke
#   bash bash/run_plan_g2_biois_tfidf.sh                           # full G2 (completed work skipped)
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
RESULTS_BASE="${RESULTS_BASE:-${ROOT_DIR}/results}"

DATASETS="${DATASETS:-yelp_reviews,trec,webkb,mpqa,sst1,reuters90,ohsumed,20ng}"
SEEDS="${SEEDS:-1 2 3}"
FOLDS="${FOLDS:-10}"
BETA="${BETA:-0.25}"
THETA="${THETA:-0.50}"
STEPS="${STEPS:-}"
OVERWRITE="${OVERWRITE:-0}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"

export MODEL_CONFIG="${MODEL_CONFIG:-modernbert}"
export RESULTS_DIR="${RESULTS_DIR:-${RESULTS_BASE}/exp-g2-biois-tfidf}"
export DATASETS_DIR="${DATASETS_DIR:-${ROOT_DIR}/datasets}"

if [[ -d "/app/venv" ]]; then
    export VENV_PATH="/app/venv"
else
    export VENV_PATH="${VENV_PATH:-${ROOT_DIR}/venv}"
fi

MODEL_TAG="$(awk '/^model_tag:/ {print $2}' "${ROOT_DIR}/atcBench/conf/model/${MODEL_CONFIG}.yaml" 2>/dev/null || true)"
if [[ -z "${MODEL_TAG}" ]]; then
    echo "ERROR: no model_tag in ${ROOT_DIR}/atcBench/conf/model/${MODEL_CONFIG}.yaml"
    exit 1
fi

run_step() {
    local step_name="$1"
    if [[ -z "${STEPS}" ]]; then
        return 0
    fi
    if [[ ",${STEPS}," =~ ,${step_name}, ]]; then
        return 0
    fi
    return 1
}

methods=()
for seed in ${SEEDS}; do
    methods+=("biois-tfidf-seed${seed}")
    methods+=("rnd-matchbiois-tfidf-seed${seed}")
done
METHODS="$(IFS=,; echo "${methods[*]}")"

IFS=',' read -ra dataset_list <<< "${DATASETS}"
n_datasets="${#dataset_list[@]}"
n_methods="${#methods[@]}"

echo "═══════════════════════════════════════════════════════════════════"
echo "  Plan G2 (D-R4): biO-IS on per-fold TF-IDF + matched random"
echo "  Datasets:     ${DATASETS} (${n_datasets})"
echo "  Seeds:        ${SEEDS}"
echo "  biO-IS:       beta=${BETA}, theta=${THETA}, TF-IDF train-only"
echo "  Model:        conf/model/${MODEL_CONFIG}.yaml (model_tag=${MODEL_TAG})"
echo "  Steps:        ${STEPS:-selection,benchmark}"
echo "  Methods:      ${n_methods} (${METHODS})"
echo "  Fine-tunings: ${n_datasets} × ${n_methods} × ${FOLDS} folds = $((n_datasets * n_methods * FOLDS))"
echo "  Datasets Dir: ${DATASETS_DIR}"
echo "  Results Dir:  ${RESULTS_DIR}"
echo "═══════════════════════════════════════════════════════════════════"

missing=()
for dataset in "${dataset_list[@]}"; do
    ds_dir="${DATASETS_DIR}/${dataset}"
    if [[ -f "${ds_dir}/texts.txt" && -f "${ds_dir}/score.txt" && -f "${ds_dir}/splits/split_${FOLDS}.pkl" ]]; then
        echo "  [ok]      ${dataset}"
    else
        echo "  [missing] ${dataset} (expected texts.txt, score.txt, splits/split_${FOLDS}.pkl under ${ds_dir})"
        missing+=("${ds_dir}")
    fi
done

if [[ -n "${DRY_RUN:-}" ]]; then
    echo ""
    echo "DRY_RUN=1 — methods that would run:"
    printf '  %s\n' "${methods[@]}"
    exit 0
fi

if [[ "${#missing[@]}" -gt 0 ]]; then
    echo "ERROR: missing dataset files under DATASETS_DIR=${DATASETS_DIR}:"
    printf '  %s\n' "${missing[@]}"
    exit 1
fi

GIT_COMMIT="${GIT_COMMIT:-$(git -C "${ROOT_DIR}" rev-parse HEAD 2>/dev/null || echo unknown)}"
export GIT_COMMIT

if [[ -x "${VENV_PATH}/bin/python" ]]; then
    PYTHON_BIN="${VENV_PATH}/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
else
    PYTHON_BIN="python"
fi

# ── Step 1: Selection (per-fold TF-IDF biO-IS + matched random) ──────────────
if run_step selection; then
    echo ""
    echo "================================================="
    echo "Step 1 (selection): biO-IS on per-fold TF-IDF + matched random"
    echo "================================================="
    mkdir -p "${RESULTS_DIR}/instance_selection/logs"
    OVERWRITE_FLAG=()
    if [[ "${OVERWRITE}" == "1" ]]; then
        OVERWRITE_FLAG=(--overwrite)
    fi
    # shellcheck disable=SC2206
    SEED_ARR=(${SEEDS})
    for dataset in "${dataset_list[@]}"; do
        echo "[SELECT] ${dataset} (seeds: ${SEEDS})"
        (
            cd "${ROOT_DIR}/unsupervised-is"
            "${PYTHON_BIN}" scripts/run_biois_tfidf.py \
                --dataset "${dataset}" \
                --datain "${DATASETS_DIR}" \
                --out "${RESULTS_DIR}/instance_selection" \
                --folds "${FOLDS}" \
                --seeds "${SEED_ARR[@]}" \
                --beta "${BETA}" \
                --theta "${THETA}" \
                ${OVERWRITE_FLAG[@]+"${OVERWRITE_FLAG[@]}"}
        )
    done
fi

# ── Step 2: Benchmark (ModernBERT current regime via atcBench) ───────────────
if run_step benchmark; then
    echo ""
    echo "================================================="
    echo "Step 2 (benchmark): atcBench (${MODEL_CONFIG})"
    echo "================================================="
    (
        cd "${ROOT_DIR}/atcBench"
        RESULTS_DIR="${RESULTS_DIR}" bash run.sh \
            --num-processes "${NUM_PROCESSES}" \
            --methods "${METHODS}" \
            --datasets "${DATASETS}" \
            --model-config "${MODEL_CONFIG}"
    )
fi

echo ""
echo "═══════════════════════════════════════════════════════════════════"
echo "  Plan G2 (biO-IS TF-IDF) COMPLETE — results in ${RESULTS_DIR}"
echo "═══════════════════════════════════════════════════════════════════"
