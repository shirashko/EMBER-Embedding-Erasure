#!/usr/bin/env bash
# Run one row (or every row) of a job manifest: erasure runs and feature training.
#
# Manifest format: tab-separated, one header row, '#' comments and blank lines
# ignored. Task i runs the i-th data row (0-based).
#
#   kind       target                 concept    train_eval  features_source  args
#   config     configs/rmu_gemma.yaml wmdp-bio   mc          local            --skip-llm-judge
#   reproduce  snmf/gemma             Golf       -           -                --skip-llm-judge
#   features   google/gemma-2-2b-it   wmdp-bio   -           -                --rank 100 --seed 42 --tracks mlp
#
#   kind             config: erasure run; target is a YAML config.
#                    reproduce: erasure run; target is METHOD/MODEL, a cell of
#                      configs/reproduce/selected_hyperparameters.yaml.
#                    features: train SNMF/MF features for model `target` and
#                      interpret them with Gemini (ember.train_mf_features, then
#                      ember.interpret_features), into mf_outputs/.
#   train_eval       mc | open, or - for the default (mc; reproduce: the paper's).
#   features_source  hf | local, or - for the config's value.
#   args             erasure: extra ember.run_erasure flags (e.g. --skip-llm-judge).
#                    Skipping the LLM judge is always explicit here.
#                    features: --rank R (default 200 for Llama, else 100), --seed S
#                      (default 42), --tracks "mlp embedding" (interpreted tracks,
#                      default mlp), --with-embedding (also train the embedding
#                      track), --skip-interpret.
#                    - for none.
#
# Usage:
#   MANIFEST=configs/qwen_configs/jobs.manifest.crisp.tsv ./scripts/run_manifest.sh 3
#   MANIFEST=... RUN_ALL=1 ./scripts/run_manifest.sh        # every row, one after another
#
# SLURM array, one GPU job per row (see scripts/slurm/ember_array.slurm):
#   MANIFEST=configs/qwen_configs/jobs.manifest.crisp.tsv \
#     sbatch --array=0-9 scripts/slurm/ember_array.slurm
#
# Optional environment:
#   OUTPUT_ROOT      pass --output-root (default: the config's output_root)
#   SKIP_LLM_JUDGE=1 add --skip-llm-judge to every row
#   OVERWRITE=1      add --overwrite;  FINAL_TEST_ONLY=1  add --final-test-only
#   DRY_RUN=1        print the command instead of running it
#   Feature interpretation: RATIO_THRESH (2.0), CONFIDENCE_THRESH (0.85),
#   GEMINI_MODEL (gemini-2.5-flash-lite), MAX_WORKERS (5), SAVE_EVERY (50).
#   Feature training needs more memory: sbatch --mem=80G --cpus-per-task=16.

set -euo pipefail

export REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export SLURM_LOG_SUBDIR="${SLURM_LOG_SUBDIR:-run_manifest}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ "${DRY_RUN:-0}" != "1" ]]; then
    # shellcheck source=scripts/ember_runner_env.sh
    source "${REPO_ROOT}/scripts/ember_runner_env.sh"
fi

: "${MANIFEST:?set MANIFEST to a jobs.manifest*.tsv file}"
if [[ "${MANIFEST}" != /* ]]; then
    MANIFEST="${REPO_ROOT}/${MANIFEST}"
fi
if [[ ! -f "${MANIFEST}" ]]; then
    echo "Missing manifest: ${MANIFEST}" >&2
    exit 1
fi

HEADER=$'kind\ttarget\tconcept\ttrain_eval\tfeatures_source\targs'
if [[ "$(grep -v -e '^[[:space:]]*#' -e '^[[:space:]]*$' "${MANIFEST}" | head -n 1)" != "${HEADER}" ]]; then
    echo "Manifest ${MANIFEST} must start with the header row:" >&2
    echo "  ${HEADER//$'\t'/<TAB>}" >&2
    exit 1
fi

data_rows() {
    grep -v -e '^[[:space:]]*#' -e '^[[:space:]]*$' "${MANIFEST}" | tail -n +2
}

erasure_cmd() {  # kind target concept train_eval features_source args
    local kind=$1 target=$2 concept=$3 train_eval=$4 features_source=$5 args=$6
    CMDS=()
    local cmd=(python -m ember.run_erasure --concepts "${concept}")
    if [[ "${kind}" == config ]]; then
        if [[ ! -f "${REPO_ROOT}/${target}" ]]; then
            echo "Config not found: ${REPO_ROOT}/${target}" >&2
            exit 1
        fi
        cmd+=(--config "${REPO_ROOT}/${target}")
    else
        cmd+=(--reproduce "${target}")
    fi
    [[ -n "${train_eval}" && "${train_eval}" != "-" ]] && cmd+=(--train-eval "${train_eval}")
    [[ -n "${features_source}" && "${features_source}" != "-" ]] && cmd+=(--features-source "${features_source}")
    if [[ -n "${args}" && "${args}" != "-" ]]; then
        local extra
        read -r -a extra <<< "${args}"
        cmd+=("${extra[@]}")
    fi
    [[ -n "${OUTPUT_ROOT:-}" ]] && cmd+=(--output-root "${OUTPUT_ROOT}")
    [[ "${SKIP_LLM_JUDGE:-0}" == "1" ]] && cmd+=(--skip-llm-judge)
    [[ "${OVERWRITE:-0}" == "1" ]] && cmd+=(--overwrite)
    [[ "${FINAL_TEST_ONLY:-0}" == "1" ]] && cmd+=(--final-test-only)
    CMDS+=("$(printf "%q " "${cmd[@]}")")
}

features_cmds() {  # model concept args
    local model=$1 concept=$2 args=$3
    local rank="" seed=42 tracks=mlp with_embedding=0 interpret=1
    [[ "${model,,}" == *llama* ]] && rank=200 || rank=100
    local a=()
    [[ -n "${args}" && "${args}" != "-" ]] && read -r -a a <<< "${args}"
    local i=0
    while (( i < ${#a[@]} )); do
        case "${a[i]}" in
            --rank) rank=${a[i+1]}; i=$((i + 2)) ;;
            --seed) seed=${a[i+1]}; i=$((i + 2)) ;;
            --tracks) tracks=""; i=$((i + 1))
                while (( i < ${#a[@]} )) && [[ "${a[i]}" != --* ]]; do tracks+="${tracks:+ }${a[i]}"; i=$((i + 1)); done ;;
            --with-embedding) with_embedding=1; i=$((i + 1)) ;;
            --skip-interpret) interpret=0; i=$((i + 1)) ;;
            *) echo "Unknown features option ${a[i]}" >&2; exit 1 ;;
        esac
    done
    CMDS=()
    local train=(python -m ember.train_mf_features --concepts "${concept}" --ranks "${rank}"
                 --seed "${seed}" --model-name "${model}" --outdir mf_outputs)
    [[ "${with_embedding}" == 1 ]] || train+=(--skip-embedding)
    CMDS+=("$(printf "%q " "${train[@]}")")
    if [[ "${interpret}" == 1 ]]; then
        local track_list
        read -r -a track_list <<< "${tracks}"
        local interp=(python -m ember.interpret_features --concepts "${concept}"
                      --tracks "${track_list[@]}" --rank "${rank}" --seed "${seed}"
                      --model-name "${model}" --outdir mf_outputs
                      --ratio-thresh "${RATIO_THRESH:-2.0}"
                      --confidence-thresh "${CONFIDENCE_THRESH:-0.85}"
                      --gemini-model "${GEMINI_MODEL:-gemini-2.5-flash-lite}"
                      --max-workers "${MAX_WORKERS:-5}" --save-every "${SAVE_EVERY:-50}")
        CMDS+=("$(printf "%q " "${interp[@]}")")
    fi
}

run_one() {
    local task_id="$1"
    local row kind target concept train_eval features_source args
    row="$(data_rows | sed -n "$((task_id + 1))p")"
    if [[ -z "${row}" ]]; then
        echo "No manifest row for task ${task_id} in ${MANIFEST}" >&2
        exit 1
    fi
    IFS=$'\t' read -r kind target concept train_eval features_source args <<< "${row}"

    case "${kind}" in
        config|reproduce) erasure_cmd "${kind}" "${target}" "${concept}" "${train_eval:-}" "${features_source:-}" "${args:-}" ;;
        features) features_cmds "${target}" "${concept}" "${args:-}" ;;
        *)
            echo "Unknown kind ${kind:-<empty>} in task ${task_id} (expected config, reproduce or features)" >&2
            exit 1 ;;
    esac

    echo "================================================================"
    echo " run_manifest | job=${SLURM_JOB_ID:-local} task=${task_id} node=${SLURMD_NODENAME:-local}"
    echo " Repo:     ${REPO_ROOT}"
    echo " Manifest: ${MANIFEST}"
    echo " Row:      ${row//$'\t'/ | }"
    local c
    for c in "${CMDS[@]}"; do echo " Command:  ${c}"; done
    echo "================================================================"
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        return 0
    fi
    for c in "${CMDS[@]}"; do
        eval "${c}"
    done
    echo "Done: task ${task_id} (${kind} ${target} | ${concept})"
}

if [[ "${RUN_ALL:-0}" == "1" ]]; then
    total="$(data_rows | wc -l)"
    for ((i = 0; i < total; i++)); do
        run_one "${i}"
    done
else
    run_one "${1:-${SLURM_ARRAY_TASK_ID:-0}}"
fi
