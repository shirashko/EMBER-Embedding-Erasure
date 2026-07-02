#!/usr/bin/env bash
# Train MLP (SNMF) features for one WMDP domain from jobs.manifest.train_mf_features.tsv.
#
# Usage:
#   ./scripts/run_wmdp_train_mf_features.sh [task_index]
#   SLURM_ARRAY_TASK_ID=1 ./scripts/run_wmdp_train_mf_features.sh
#
# Manifest task indices (configs/wmdp/jobs.manifest.train_mf_features.tsv):
#   0 gemma/bio      (retain bio)    4 gemma/bio_wiki   (retain wiki)
#   1 gemma/cyber    (retain cyber)  5 gemma/cyber_wiki (retain wiki)
#   2 llama/bio      (retain bio)    6 llama/bio_wiki   (retain wiki)
#   3 llama/cyber    (retain cyber)  7 llama/cyber_wiki (retain wiki)
#
# Domain-retain outputs: mf_outputs_retain_{bio,cyber}/. Wiki: mf_outputs_retain_wiki/.
# SNMF erasure reads mf_outputs/ only — symlink or copy the matching retain outdir first.

set -euo pipefail

export REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export SLURM_LOG_SUBDIR="${SLURM_LOG_SUBDIR:-train_wmdp_mf_features}"

# shellcheck source=scripts/ember_runner_env.sh
source "${REPO_ROOT}/scripts/ember_runner_env.sh"

TASK_ID="${1:-${SLURM_ARRAY_TASK_ID:-0}}"

MANIFEST="${MANIFEST:-${REPO_ROOT}/configs/wmdp/jobs.manifest.train_mf_features.tsv}"
if [[ ! -f "$MANIFEST" ]]; then
    echo "Missing manifest: $MANIFEST" >&2
    exit 1
fi

JOB_LINE=$((TASK_ID + 1))
CONFIG="$(awk -F'\t' -v n="$JOB_LINE" 'NR==n {print $1; exit}' "$MANIFEST")"
if [[ -z "${CONFIG:-}" ]]; then
    echo "No manifest entry for task ${TASK_ID} (line ${JOB_LINE})" >&2
    exit 1
fi

CONFIG_PATH="${REPO_ROOT}/${CONFIG}"
if [[ ! -f "$CONFIG_PATH" ]]; then
    echo "Config not found: $CONFIG_PATH" >&2
    exit 1
fi

echo "================================================================"
echo " run_wmdp_train_mf_features | job=${SLURM_JOB_ID:-local} task=${TASK_ID}"
echo " Node:     ${SLURMD_NODENAME:-local}"
echo " Repo:     $REPO_ROOT"
echo " Config:   $CONFIG"
echo " HF hub:   ${HUGGINGFACE_HUB_CACHE:-<default>}"
echo " HF_HOME:  ${HF_HOME:-<default>}"
OUTDIR="$(python - "$CONFIG_PATH" <<'PY'
import sys
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(cfg.get("outdir", "mf_outputs"))
PY
)"
echo " Output:   ${REPO_ROOT}/${OUTDIR}/"
echo "================================================================"

# Read YAML config and build CLI args for train_mf_features.
mapfile -t TRAIN_ARGS < <(python - "$CONFIG_PATH" <<'PY'
import sys
from pathlib import Path

import yaml

cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
data = cfg.get("data") or {}
wmdp = data.get("wmdp") or {}
tracks = cfg.get("tracks") or {}

args = [
    "--concepts", str(cfg["concept"]),
    "--ranks", str(cfg["rank"]),
    "--seed", str(cfg.get("seed", 42)),
    "--model-name", cfg["model_name"],
    "--data-source", data.get("source", "wmdp"),
    "--wmdp-data-root", wmdp.get("data_root", "data/wmdp"),
    "--outdir", cfg.get("outdir", "mf_outputs"),
]
if wmdp.get("retain_type"):
    args.extend(["--wmdp-retain-type", str(wmdp["retain_type"])])
if tracks.get("skip_mlp"):
    args.append("--skip-mlp")
if tracks.get("skip_embedding"):
    args.append("--skip-embedding")

for a in args:
    print(a)
PY
)

python -m ember.train_mf_features "${TRAIN_ARGS[@]}"

echo "Done: ${CONFIG}"
