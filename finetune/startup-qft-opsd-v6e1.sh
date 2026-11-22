#!/usr/bin/env bash
set -euo pipefail

export HOME="${HOME:-/root}"
export USER="${USER:-root}"
export DEBIAN_FRONTEND=noninteractive
export GIT_TERMINAL_PROMPT=0
export PATH="${HOME}/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin:${PATH:-}"

export QFT_DATA_ROOT="${QFT_DATA_ROOT:-/mnt/data}"
export QFT_VENV="${QFT_VENV:-/opt/envs/tpu_rl}"
export QFT_ARCHIVE="${QFT_ARCHIVE:-gs://tpu_2026_local_llm/finetune_detail/qft}"
export QFT_BASE_CHECKPOINT="${QFT_BASE_CHECKPOINT:-gs://tpu_2026_local_llm/models/Qwen3.5-4B-Base-maxtext/0/items}"

REPO_URL="${REPO_URL:-https://github.com/licongxu/universetuner.git}"
REPO_BRANCH="${REPO_BRANCH:-finetune_qft}"
REPO_DIR="${REPO_DIR:-/opt/universetuner}"
GH_SECRET_NAME="${GH_SECRET_NAME:-github-universetuner-ro}"
OPSD_SCRIPT_URI="${OPSD_SCRIPT_URI:-${QFT_ARCHIVE}/_scripts/opsd_v6e1.py}"

RUN_NAME="${RUN_NAME:-opsd-easy-v6e1-ema-jsd-001}"
STEPS="${STEPS:-30}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GENERATIONS="${GENERATIONS:-1}"
ROLLOUT_CONCURRENCY="${ROLLOUT_CONCURRENCY:-8}"
ROLLOUT_HBM="${ROLLOUT_HBM:-0.88}"
MAX_PROMPT="${MAX_PROMPT:-1536}"
MAX_TEACHER_PROMPT="${MAX_TEACHER_PROMPT:-6144}"
MAX_COMPLETION="${MAX_COMPLETION:-16384}"
TEACHER_MODE="${TEACHER_MODE:-fixed}"
TEACHER_PROMPT="${TEACHER_PROMPT:-anti_leak}"
DISTILL_FILTER="${DISTILL_FILTER:-wrong_only}"
EMA_DECAY="${EMA_DECAY:-0.98}"
OBJECTIVE="${OBJECTIVE:-student_topk_rkl}"
TOP_K="${TOP_K:-64}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
SAVE_EVERY="${SAVE_EVERY:-5}"
EVAL_EVERY="${EVAL_EVERY:-10}"
VAL_SUBSET="${VAL_SUBSET:-32}"
RUN_HOURS="${RUN_HOURS:-6}"
RESUME_FROM="${RESUME_FROM:-}"

echo "=== [1/5] 安装系统依赖（含 bubblewrap） ==="
apt-get -o DPkg::Lock::Timeout=600 update -qq
apt-get -o DPkg::Lock::Timeout=600 install -y -qq \
  git curl build-essential libnuma1 libibverbs1 util-linux bubblewrap

echo "=== [2/5] 拉取 universetuner 与 opsd_v6e1.py ==="
if [ ! -d "${REPO_DIR}/.git" ]; then
  GH_TOKEN="$(gcloud secrets versions access latest --secret="${GH_SECRET_NAME}")"
  AUTH_HEADER="AUTHORIZATION: basic $(printf 'x-access-token:%s' "${GH_TOKEN}" | base64 -w0)"
  unset GH_TOKEN
  git -c "http.https://github.com/.extraheader=${AUTH_HEADER}" \
    clone --branch "${REPO_BRANCH}" "${REPO_URL}" "${REPO_DIR}"
  unset AUTH_HEADER
fi
mkdir -p "${REPO_DIR}/scripts"
gcloud storage cp "${OPSD_SCRIPT_URI}" "${REPO_DIR}/scripts/opsd_v6e1.py"
chmod +x "${REPO_DIR}/scripts/opsd_v6e1.py"

echo "=== [3/5] 安装锁定的 QFT Python 3.12 环境 ==="
mkdir -p "${QFT_DATA_ROOT}" "$(dirname "${QFT_VENV}")"
"${REPO_DIR}/finetune/install-qft"
# shellcheck disable=SC1091
source "${QFT_VENV}/bin/activate"
JAX_PLATFORMS=tpu python -c 'import jax; print("TPU devices:", jax.devices())'

echo "=== [4/5] 准备模型、数据与 MaxText profile ==="
"${REPO_DIR}/finetune/qft" stage --archive "${QFT_ARCHIVE}"
revision=491994165745c25eafa2caa3982e409690f946c3
source_dir="${QFT_DATA_ROOT}/qft-runtime/maxtext-${revision}"
if [ ! -d "${source_dir}/src/maxtext" ]; then
  mkdir -p "$(dirname "${source_dir}")"
  tmp_dir="$(mktemp -d "${source_dir}.XXXXXX")"
  git -C "${tmp_dir}" init --quiet
  git -C "${tmp_dir}" fetch --quiet --depth=1 https://github.com/AI-Hypercomputer/maxtext.git "${revision}"
  git -C "${tmp_dir}" checkout --quiet --detach FETCH_HEAD
  mv "${tmp_dir}" "${source_dir}"
fi
"${REPO_DIR}/finetune/qft" prepare-data
"${REPO_DIR}/finetune/qft" prepare-model --profile-only --maxtext-source "${source_dir}"

UPTIME_SEC="$(cut -d. -f1 /proc/uptime)"
export QFT_DEADLINE_EPOCH=$(( $(date +%s) - UPTIME_SEC + RUN_HOURS * 3600 - 300 ))

echo "=== [5/5] 启动单卡 32GB 长序列 OPSD 训练 (${RUN_NAME}) ==="
OPSD_ARGS=(
  --name "${RUN_NAME}"
  --archive "${QFT_ARCHIVE}"
  --steps "${STEPS}"
  --batch-size "${BATCH_SIZE}"
  --generations "${GENERATIONS}"
  --rollout-concurrency "${ROLLOUT_CONCURRENCY}"
  --rollout-hbm "${ROLLOUT_HBM}"
  --max-prompt "${MAX_PROMPT}"
  --max-teacher-prompt "${MAX_TEACHER_PROMPT}"
  --max-completion "${MAX_COMPLETION}"
  --teacher-mode "${TEACHER_MODE}"
  --teacher-prompt "${TEACHER_PROMPT}"
  --distill-filter "${DISTILL_FILTER}"
  --ema-decay "${EMA_DECAY}"
  --objective "${OBJECTIVE}"
  --top-k "${TOP_K}"
  --learning-rate "${LEARNING_RATE}"
  --save-every "${SAVE_EVERY}"
  --eval-every "${EVAL_EVERY}"
  --val-subset "${VAL_SUBSET}"
  --eval-at-start
)
if [ -n "${RESUME_FROM}" ]; then
  OPSD_ARGS+=(--resume-from "${RESUME_FROM}")
fi

echo "-> exec python ${REPO_DIR}/scripts/opsd_v6e1.py ${OPSD_ARGS[*]}"
exec python "${REPO_DIR}/scripts/opsd_v6e1.py" "${OPSD_ARGS[@]}"
