#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# Plan 2026-12: SIGIR'27 review response GPU queue (G2 -> G3 -> G1 -> G4), back to back
# ══════════════════════════════════════════════════════════════════════════════
#
# Blocks in Marcos' priority order (each also runs alone; see its script):
#   G2  run_plan_g2_biois_tfidf.sh  biO-IS on per-fold TF-IDF (3 seeds) + matched random x3, ModernBERT   ~33 h
#   G3  run_plan_g3_el2n.sh         EL2N (2-ep probe x3) at biO-IS rate, 8 datasets, ModernBERT           ~12 h
#   G1  run_plan_g1_roberta8.sh     RoBERTa-base, current regime, 8 datasets, 20-ep cap + ep-10 snapshot  ~28 h
#   G4  run_plan_g4_e2sc19.sh       E2SC (`e2sc-is`) + matched random x3, legacy ModernBERT, 19 datasets  ~25 h
#   M   (optional, CPU-only)        D-R2 mechanism analysis (per-class removal + Jaccard overlap)         <1 min
# Decision and estimates: IC/notes/decisions/2026-12-01_plano-resposta-revisao.md
#
# What this script adds over running the blocks by hand (same design as run_plan_2026-11.sh):
#   - preflight before any GPU hour: machine, GPU, the 8 controlled datasets, and every block's
#     DRY_RUN plan, so a missing file fails immediately and not hours into the queue;
#   - blocks run strictly one after another (no overlap: concurrent jobs would distort time_train,
#     which the cost analysis uses); a failed block does not stop the queue, the next one starts;
#   - failed blocks are retried once at the end (completed selections and folds are skipped);
#   - provenance (machine, GPU, driver, library versions, commit) and a status line per block.
#
# Paired comparisons against Block A (ModernBERT full/rnd@biO) require the same machine
# (e6463628b158). The script refuses another hostname unless ALLOW_OTHER_MACHINE=1.
#
# Usage (from the Unsupervised_IS repo root, inside the GPU container):
#   DRY_RUN=1 bash bash/run_plan_2026-12.sh                    # preflight only
#   nohup bash bash/run_plan_2026-12.sh > plan_2026-12.log 2>&1 &
#   BLOCKS="G1 G2" bash bash/run_plan_2026-12.sh               # a subset, in this order
#   BLOCKS="M G1 G2 G3" bash bash/run_plan_2026-12.sh          # include CPU mechanism analysis first
#   tail -f results/plan-2026-12/status.tsv                    # progress
# ══════════════════════════════════════════════════════════════════════════════

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
IC_ROOT="${IC_ROOT:-$(cd "${ROOT_DIR}/../.." 2>/dev/null && pwd || echo "")}"
export ROOT_DIR
export RESULTS_BASE="${RESULTS_BASE:-${ROOT_DIR}/results}"
export DATASETS_DIR="${DATASETS_DIR:-${ROOT_DIR}/datasets}"
export MATCH_SELECTION_DIR="${MATCH_SELECTION_DIR:-${ROOT_DIR}/results/jina-results/jina-v5/instance_selection/selection}"
BLOCKS="${BLOCKS:-G2 G3 G1 G4}"
EXPECTED_MACHINE="${EXPECTED_MACHINE:-e6463628b158}"
ALLOW_OTHER_MACHINE="${ALLOW_OTHER_MACHINE:-0}"
RETRY_FAILED="${RETRY_FAILED:-1}"
PLAN_DIR="${RESULTS_BASE}/plan-2026-12"
LOG_DIR="${PLAN_DIR}/logs"
STATUS_FILE="${PLAN_DIR}/status.tsv"
# Model config and selection seeds are set by each block; never inherit them from the caller
unset MODEL_CONFIG SEEDS INCLUDE_NO_IS ANCHOR_DATASETS DATASETS RATES SELECTIONS RESULTS_DIR STEPS PROBE_EPOCHS PROBE_SEEDS REFERENCE

declare -A BLOCK_SCRIPT=(
    [G1]="${SCRIPT_DIR}/run_plan_g1_roberta8.sh"
    [G2]="${SCRIPT_DIR}/run_plan_g2_biois_tfidf.sh"
    [G3]="${SCRIPT_DIR}/run_plan_g3_el2n.sh"
    [G4]="${SCRIPT_DIR}/run_plan_g4_e2sc19.sh"
    [M]="${IC_ROOT}/experiments/2026-12_mechanism-analysis/run_mechanism_analysis.sh"
)
# The 8 controlled datasets, and the 19 legacy datasets (checked when G4 is in BLOCKS)
CONTROLLED_DATASETS="yelp_reviews trec webkb mpqa sst1 reuters90 ohsumed 20ng"
LEGACY19_DATASETS="mpqa trec sst2 twitter vader_movie movie_review sst1 pang_movie subj yelp_reviews wos5736 reuters90 webkb wos11967 ohsumed 20ng acm dblp books"

if [[ -x "/app/venv/bin/python" ]]; then
    PYTHON_BIN="/app/venv/bin/python"
elif [[ -x "${ROOT_DIR}/venv/bin/python" ]]; then
    PYTHON_BIN="${ROOT_DIR}/venv/bin/python"
else
    PYTHON_BIN="python3"
fi

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
say() { echo "[$(stamp)] $*"; }

# ── Preflight ─────────────────────────────────────────────────────────────────
say "Plan 2026-12 — blocks: ${BLOCKS}"
errors=()

needs_gpu=0
needs_legacy19=0
for block in ${BLOCKS}; do
    script="${BLOCK_SCRIPT[${block}]:-}"
    if [[ -z "${script}" ]]; then
        errors+=("unknown block '${block}' (use G1 G2 G3 G4 M)")
    elif [[ ! -f "${script}" ]]; then
        errors+=("missing script for block '${block}': ${script}")
    fi
    if [[ "${block}" != "M" ]]; then
        needs_gpu=1
    fi
    if [[ "${block}" == "G4" ]]; then
        needs_legacy19=1
    fi
done

machine="$(hostname)"
if [[ "${needs_gpu}" == "1" && "${machine}" != "${EXPECTED_MACHINE}" ]]; then
    if [[ "${ALLOW_OTHER_MACHINE}" == "1" ]]; then
        say "WARNING: machine ${machine} != ${EXPECTED_MACHINE}; pairing with Block A/D runs is not on the same host"
    else
        errors+=("machine is ${machine}, expected ${EXPECTED_MACHINE} (ALLOW_OTHER_MACHINE=1 to override)")
    fi
fi

gpu_info="n/a (CPU-only blocks)"
if [[ "${needs_gpu}" == "1" ]]; then
    if ! gpu_info="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1)"; then
        errors+=("no GPU visible: ${gpu_info}")
    fi
fi

preflight_datasets="${CONTROLLED_DATASETS}"
if [[ "${needs_legacy19}" == "1" ]]; then
    preflight_datasets="${LEGACY19_DATASETS}"
fi
for dataset in ${preflight_datasets}; do
    [[ -f "${DATASETS_DIR}/${dataset}/texts.txt" ]] || errors+=("missing ${DATASETS_DIR}/${dataset}/texts.txt")
done

mkdir -p "${LOG_DIR}"
for block in ${BLOCKS}; do
    script="${BLOCK_SCRIPT[${block}]:-}"
    [[ -n "${script}" && -f "${script}" ]] || continue
    if ! DRY_RUN=1 bash "${script}" > "${LOG_DIR}/preflight_${block}.log" 2>&1; then
        errors+=("block ${block} preflight failed, see ${LOG_DIR}/preflight_${block}.log")
    fi
done

if [[ "${#errors[@]}" -gt 0 ]]; then
    say "PREFLIGHT FAILED:"
    printf '  - %s\n' "${errors[@]}"
    exit 1
fi
say "Preflight ok (machine ${machine}; GPU ${gpu_info}); block plans in ${LOG_DIR}/preflight_*.log"

if [[ -n "${DRY_RUN:-}" ]]; then
    for block in ${BLOCKS}; do
        echo "──── block ${block}: ${BLOCK_SCRIPT[${block}]}"
        cat "${LOG_DIR}/preflight_${block}.log"
    done
    exit 0
fi

# ── Provenance ────────────────────────────────────────────────────────────────
export GIT_COMMIT="${GIT_COMMIT:-$(git -C "${ROOT_DIR}" rev-parse HEAD 2>/dev/null || echo unknown)}"
{
    echo "started_at: $(stamp)"
    echo "machine: ${machine}"
    echo "gpu: ${gpu_info}"
    echo "git_commit: ${GIT_COMMIT}"
    echo "blocks: ${BLOCKS}"
    "${PYTHON_BIN}" -c "import sys, torch, transformers; print('python:', sys.version.split()[0]); print('torch:', torch.__version__, '| cuda:', torch.version.cuda); print('transformers:', transformers.__version__)" 2>&1
} > "${PLAN_DIR}/provenance_$(date +%Y%m%dT%H%M%S).txt"
[[ -f "${STATUS_FILE}" ]] || printf 'block\tattempt\tstarted\tfinished\texit\tlog\n' > "${STATUS_FILE}"

# ── Queue ─────────────────────────────────────────────────────────────────────
run_block() {
    local block="$1" attempt="$2"
    local log="${LOG_DIR}/block_${block}.log"
    local started
    started="$(stamp)"
    say "▶ block ${block} (attempt ${attempt}): ${BLOCK_SCRIPT[${block}]} — log ${log}"
    echo "===== $(stamp) attempt ${attempt} =====" >> "${log}"
    bash "${BLOCK_SCRIPT[${block}]}" >> "${log}" 2>&1
    local code=$?
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "${block}" "${attempt}" "${started}" "$(stamp)" "${code}" "${log}" >> "${STATUS_FILE}"
    if [[ "${code}" -eq 0 ]]; then
        say "✔ block ${block} done"
    else
        say "✘ block ${block} failed (exit ${code}); moving on, see ${log}"
    fi
    return "${code}"
}

failed=()
for block in ${BLOCKS}; do
    run_block "${block}" 1 || failed+=("${block}")
done

if [[ "${#failed[@]}" -gt 0 && "${RETRY_FAILED}" == "1" ]]; then
    say "Retrying failed blocks once: ${failed[*]}"
    still_failed=()
    for block in "${failed[@]}"; do
        run_block "${block}" 2 || still_failed+=("${block}")
    done
    failed=(${still_failed[@]+"${still_failed[@]}"})
fi

if [[ "${#failed[@]}" -gt 0 ]]; then
    say "Plan finished with failed blocks: ${failed[*]} (status in ${STATUS_FILE})"
    exit 1
fi
say "Plan finished: all blocks done (status in ${STATUS_FILE})"
