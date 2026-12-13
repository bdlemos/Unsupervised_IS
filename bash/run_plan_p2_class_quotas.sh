#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# Plan 2026-12, P2 (Plano V5): Class-Quota & Proportional Random Controls
# (Q-B, Q-E, optional P), CURRENT ModernBERT regime, 8 controlled datasets
# ══════════════════════════════════════════════════════════════════════════════
#
# Decomposes S - U = (S - Q) + (Q - U) for biO-IS (Jina-v5) and ESAE-IS, and
# optionally Q - U = (Q - P) + (P - U) for biO-IS via proportional quotas P.
#
# Protocol: notes/advisors/Bernardo_SIGIR_2027_Plano_v5 (1).pdf (pages 2-4)
#           experiments/2026-12_plan-P2-class-quotas/README.md
#
# Methods generated & benchmarked per dataset (for SEEDS="1 2 3"):
#   - Arm QB -> p2-qb-seed{1,2,3}       (exact per-class counts of biois, 3 draws)
#   - Arm QE -> p2-qe-seed{1,2,3}       (exact per-class counts of fx-entropy-re-seed<N>)
#   - Arm P  -> p2-prop-bio-seed{1,2,3} (proportional largest-remainder at biois n_kept)
#
# Usage:
#   DRY_RUN=1 bash bash/run_plan_p2_class_quotas.sh                       # print plan & check inputs
#   STEPS=selection bash bash/run_plan_p2_class_quotas.sh                 # selection only (CPU)
#   STEPS=benchmark bash bash/run_plan_p2_class_quotas.sh                 # classification only (GPU)
#   ARMS="QB QE" bash bash/run_plan_p2_class_quotas.sh                    # priority arms only (480 runs)
#   ARMS="P" bash bash/run_plan_p2_class_quotas.sh                        # optional P arm only (240 runs)
#   ARMS="QB" DATASETS="20ng,ohsumed" bash bash/run_plan_p2_class_quotas.sh  # pod slice
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
RESULTS_BASE="${RESULTS_BASE:-${ROOT_DIR}/results}"

ARMS="${ARMS:-QB QE P}"
DATASETS="${DATASETS:-yelp_reviews,trec,webkb,mpqa,sst1,reuters90,ohsumed,20ng}"
SEEDS="${SEEDS:-1 2 3}"
FOLDS="${FOLDS:-10}"
STEPS="${STEPS:-}"
OVERWRITE="${OVERWRITE:-0}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"

export MODEL_CONFIG="${MODEL_CONFIG:-modernbert}"
export RESULTS_DIR="${RESULTS_DIR:-${RESULTS_BASE}/exp-p2-class-quotas}"
export DATASETS_DIR="${DATASETS_DIR:-${ROOT_DIR}/datasets}"
export BIOIS_DIR="${BIOIS_DIR:-${ROOT_DIR}/results/jina-results/jina-v5/instance_selection/selection}"
export FACTORIAL_DIR="${FACTORIAL_DIR:-${ROOT_DIR}/../../experiments/2026-11_factorial-rate-selection/instance_selection/selection}"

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

# Normalize ARMS (accept space or comma separated, case-insensitive, Q-B/Q-E aliases)
ARMS_NORM_STR="$(echo "${ARMS}" | tr ',' ' ' | tr '[:lower:]' '[:upper:]')"
arm_list=()
needs_biois=0
needs_factorial=0
for raw_arm in ${ARMS_NORM_STR}; do
    case "${raw_arm}" in
        QB|Q-B)
            arm="QB"
            needs_biois=1
            ;;
        QE|Q-E)
            arm="QE"
            needs_factorial=1
            ;;
        P)
            arm="P"
            needs_biois=1
            ;;
        *)
            echo "ERROR: unknown arm '${raw_arm}'. Expected subset of: QB, QE, P"
            exit 1
            ;;
    esac
    # Deduplicate while preserving order
    dup=0
    for existing in "${arm_list[@]+"${arm_list[@]}"}"; do
        if [[ "${existing}" == "${arm}" ]]; then
            dup=1
            break
        fi
    done
    if [[ "${dup}" == "0" ]]; then
        arm_list+=("${arm}")
    fi
done

if [[ "${#arm_list[@]}" -eq 0 ]]; then
    echo "ERROR: ARMS is empty"
    exit 1
fi

ARMS_CSV="$(IFS=,; echo "${arm_list[*]}")"

methods=()
for arm in "${arm_list[@]}"; do
    case "${arm}" in
        QB) prefix="p2-qb" ;;
        QE) prefix="p2-qe" ;;
        P)  prefix="p2-prop-bio" ;;
    esac
    for seed in ${SEEDS}; do
        methods+=("${prefix}-seed${seed}")
    done
done
METHODS="$(IFS=,; echo "${methods[*]}")"

IFS=',' read -ra dataset_list <<< "${DATASETS}"
n_datasets="${#dataset_list[@]}"
n_methods="${#methods[@]}"

echo "═══════════════════════════════════════════════════════════════════"
echo "  Plan P2 (Plano V5): Class-Quota & Proportional Random Controls"
echo "  Arms:          ${ARMS_CSV}"
echo "  Datasets:      ${DATASETS} (${n_datasets})"
echo "  Seeds:         ${SEEDS}"
echo "  Model:         conf/model/${MODEL_CONFIG}.yaml (model_tag=${MODEL_TAG})"
echo "  Steps:         ${STEPS:-selection,benchmark}"
echo "  Methods:       ${n_methods} (${METHODS})"
echo "  Fine-tunings:  ${n_datasets} × ${n_methods} × ${FOLDS} folds = $((n_datasets * n_methods * FOLDS))"
echo "  Datasets Dir:  ${DATASETS_DIR}"
echo "  biO-IS Dir:    ${BIOIS_DIR}"
echo "  Factorial Dir: ${FACTORIAL_DIR}"
echo "  Results Dir:   ${RESULTS_DIR}"
echo "═══════════════════════════════════════════════════════════════════"

missing=()
for dataset in "${dataset_list[@]}"; do
    ds_dir="${DATASETS_DIR}/${dataset}"
    ds_ok=1
    if [[ ! -f "${ds_dir}/score.txt" || ! -f "${ds_dir}/splits/split_${FOLDS}.pkl" ]]; then
        ds_ok=0
        missing+=("${ds_dir}/{score.txt,splits/split_${FOLDS}.pkl}")
    fi
    if run_step benchmark && [[ ! -f "${ds_dir}/texts.txt" ]]; then
        ds_ok=0
        missing+=("${ds_dir}/texts.txt")
    fi
    if run_step selection && [[ "${needs_biois}" == "1" ]]; then
        bio_pkl="${BIOIS_DIR}/${dataset}/split_${FOLDS}_biois.pkl"
        if [[ ! -f "${bio_pkl}" ]]; then
            ds_ok=0
            missing+=("${bio_pkl}")
        fi
    fi
    if run_step selection && [[ "${needs_factorial}" == "1" ]]; then
        for seed in ${SEEDS}; do
            esae_pkl="${FACTORIAL_DIR}/${dataset}/split_${FOLDS}_fx-entropy-re-seed${seed}.pkl"
            if [[ ! -f "${esae_pkl}" ]]; then
                ds_ok=0
                missing+=("${esae_pkl}")
            fi
        done
    fi
    if [[ "${ds_ok}" == "1" ]]; then
        echo "  [ok]      ${dataset}"
    else
        echo "  [missing] ${dataset}"
    fi
done

if [[ -n "${DRY_RUN:-}" ]]; then
    echo ""
    echo "DRY_RUN=1 — methods that would run:"
    printf '  %s\n' "${methods[@]}"
    if [[ "${#missing[@]}" -gt 0 ]]; then
        echo ""
        echo "Missing inputs (would block real run):"
        printf '  %s\n' "${missing[@]}"
    fi
    exit 0
fi

if [[ "${#missing[@]}" -gt 0 ]]; then
    echo "ERROR: missing required input files:"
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

# ── Step 1: Selection (class-quota QB/QE and optional proportional P) ────────
if run_step selection; then
    echo ""
    echo "================================================="
    echo "Step 1 (selection): P2 class-quota controls (${ARMS_CSV})"
    echo "================================================="
    mkdir -p "${RESULTS_DIR}/instance_selection/logs"
    OVERWRITE_FLAG=()
    if [[ "${OVERWRITE}" == "1" ]]; then
        OVERWRITE_FLAG=(--overwrite)
    fi
    # shellcheck disable=SC2206
    SEED_ARR=(${SEEDS})
    for dataset in "${dataset_list[@]}"; do
        echo "[SELECT] ${dataset} (arms: ${ARMS_CSV}, seeds: ${SEEDS})"
        (
            cd "${ROOT_DIR}/unsupervised-is"
            "${PYTHON_BIN}" scripts/run_p2_class_quotas.py \
                --dataset "${dataset}" \
                --datain "${DATASETS_DIR}" \
                --biois-dir "${BIOIS_DIR}" \
                --factorial-dir "${FACTORIAL_DIR}" \
                --out "${RESULTS_DIR}/instance_selection" \
                --arms "${ARMS_CSV}" \
                --folds "${FOLDS}" \
                --seeds "${SEED_ARR[@]}" \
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
echo "  Plan P2 (${ARMS_CSV}) COMPLETE — results in ${RESULTS_DIR}"
echo "═══════════════════════════════════════════════════════════════════"
