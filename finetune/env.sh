#!/usr/bin/env bash
# Shared paths for the Gemma 4 E2B full-parameter SFT study.
# Activate the fine-tune env first, then source this file:
#
#   source ~/envs/tpu_rl/bin/activate
#   source finetune/env.sh

if [[ -n "${FINETUNE_ENV_LOADED:-}" ]]; then
  return 0 2>/dev/null || exit 0
fi
FINETUNE_ENV_LOADED=1

TPU_RL="${HOME}/envs/tpu_rl"
UNIVERSETUNER_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAXTEXT_ROOT="${MAXTEXT_ROOT:-${HOME}/software/maxtext}"
HF_MODEL="${HF_MODEL:-${HOME}/local_llm_model/gemma-4-E2B-it}"
CKPT_ROOT="${CKPT_ROOT:-${HOME}/local_llm_model/gemma-4-E2B-it_checkpoints}"
CONVERTED_DIR="${CKPT_ROOT}/converted"
RUNS_DIR="${CKPT_ROOT}/runs"
HF_EXPORT_DIR="${CKPT_ROOT}/hf_sft"
LOG_DIR="${CKPT_ROOT}/logs"

if [[ ! -x "${TPU_RL}/bin/activate" ]]; then
  echo "Fine-tune env is missing. Expected ${TPU_RL}/bin/activate" >&2
  return 1 2>/dev/null || exit 1
fi

if [[ "${VIRTUAL_ENV:-}" != "${TPU_RL}" ]]; then
  echo "Activate the fine-tune env first: source ${TPU_RL}/bin/activate" >&2
  return 1 2>/dev/null || exit 1
fi

PY="${TPU_RL}/bin/python"
export PYTHONPATH="${MAXTEXT_ROOT}/src:${UNIVERSETUNER_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-0}"

# Orbax writes step 0 under CONVERTED_DIR. Training loads the items directory.
converted_items_path() {
  local root="$CONVERTED_DIR"
  if [[ -d "${root}/0/items" ]]; then
    echo "${root}/0/items"
    return 0
  fi
  local found
  found="$(find "$root" -type d -name items | head -n 1)"
  if [[ -z "$found" ]]; then
    echo "No converted checkpoint under ${root}. Run finetune/convert_e2b.sh first." >&2
    return 1
  fi
  echo "$found"
}
