#!/usr/bin/env bash
set -euo pipefail

# ================= QFT OPSD v6e-1 Flex Start 启动配置 =================
ZONE="${ZONE:-europe-west4-a}"
RUN_NAME="${RUN_NAME:-opsd-easy-v6e1-ema-jsd-001}"
QR_NAME="${QR_NAME:-${RUN_NAME}-qr}"
NODE_ID="${NODE_ID:-${RUN_NAME}-node}"
ACCELERATOR_TYPE="${ACCELERATOR_TYPE:-v6e-1}"
RUNTIME_VERSION="${RUNTIME_VERSION:-v2-alpha-tpuv6e}"
RUN_HOURS="${RUN_HOURS:-6}"
DURATION="${DURATION:-${RUN_HOURS}h}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-35288729665-compute@developer.gserviceaccount.com}"
SCOPES="${SCOPES:-https://www.googleapis.com/auth/cloud-platform}"

QFT_ARCHIVE="${QFT_ARCHIVE:-gs://tpu_2026_local_llm/finetune_detail/qft}"
OPSD_SCRIPT_URI="${OPSD_SCRIPT_URI:-${QFT_ARCHIVE}/_scripts/opsd_v6e1.py}"
STEPS="${STEPS:-30}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GENERATIONS="${GENERATIONS:-1}"
ROLLOUT_CONCURRENCY="${ROLLOUT_CONCURRENCY:-8}"
ROLLOUT_HBM="${ROLLOUT_HBM:-0.88}"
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
RESUME_FROM="${RESUME_FROM:-}"

SPOT="${SPOT:-0}"
DRY_RUN=0
while (( $# > 0 )); do
  case "$1" in
    --spot) SPOT=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --zone) ZONE="$2"; shift 2 ;;
    --name) RUN_NAME="$2"; QR_NAME="${RUN_NAME}-qr"; NODE_ID="${RUN_NAME}-node"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --hours) RUN_HOURS="$2"; DURATION="${RUN_HOURS}h"; shift 2 ;;
    --save-every) SAVE_EVERY="$2"; shift 2 ;;
    --resume-from) RESUME_FROM="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STARTUP_TEMPLATE="${SCRIPT_DIR}/startup-qft-opsd-v6e1.sh"

# Always upload latest opsd_v6e1.py to GCS before submitting
OPSD_LOCAL_PY="${SCRIPT_DIR}/opsd_v6e1.py"
if [ ! -f "${OPSD_LOCAL_PY}" ] && [ -f "${SCRIPT_DIR}/../scripts/opsd_v6e1.py" ]; then
  OPSD_LOCAL_PY="${SCRIPT_DIR}/../scripts/opsd_v6e1.py"
fi
if [ "${DRY_RUN}" -eq 0 ]; then
  gcloud storage cp "${OPSD_LOCAL_PY}" "${OPSD_SCRIPT_URI}"
fi

GENERATED_STARTUP="$(mktemp "${TMPDIR:-/tmp}/startup-qft-opsd-v6e1.XXXXXX")"
trap 'rm -f "${GENERATED_STARTUP}"' EXIT

{
  echo "#!/usr/bin/env bash"
  echo "export QFT_ARCHIVE=$(printf '%q' "${QFT_ARCHIVE}")"
  echo "export OPSD_SCRIPT_URI=$(printf '%q' "${OPSD_SCRIPT_URI}")"
  echo "export RUN_NAME=$(printf '%q' "${RUN_NAME}")"
  echo "export STEPS=$(printf '%q' "${STEPS}")"
  echo "export BATCH_SIZE=$(printf '%q' "${BATCH_SIZE}")"
  echo "export GENERATIONS=$(printf '%q' "${GENERATIONS}")"
  echo "export ROLLOUT_CONCURRENCY=$(printf '%q' "${ROLLOUT_CONCURRENCY}")"
  echo "export ROLLOUT_HBM=$(printf '%q' "${ROLLOUT_HBM}")"
  echo "export MAX_COMPLETION=$(printf '%q' "${MAX_COMPLETION}")"
  echo "export TEACHER_MODE=$(printf '%q' "${TEACHER_MODE}")"
  echo "export TEACHER_PROMPT=$(printf '%q' "${TEACHER_PROMPT}")"
  echo "export DISTILL_FILTER=$(printf '%q' "${DISTILL_FILTER}")"
  echo "export EMA_DECAY=$(printf '%q' "${EMA_DECAY}")"
  echo "export OBJECTIVE=$(printf '%q' "${OBJECTIVE}")"
  echo "export TOP_K=$(printf '%q' "${TOP_K}")"
  echo "export LEARNING_RATE=$(printf '%q' "${LEARNING_RATE}")"
  echo "export SAVE_EVERY=$(printf '%q' "${SAVE_EVERY}")"
  echo "export EVAL_EVERY=$(printf '%q' "${EVAL_EVERY}")"
  echo "export VAL_SUBSET=$(printf '%q' "${VAL_SUBSET}")"
  echo "export RUN_HOURS=$(printf '%q' "${RUN_HOURS}")"
  echo "export RESUME_FROM=$(printf '%q' "${RESUME_FROM}")"
  tail -n +2 "${STARTUP_TEMPLATE}"
} > "${GENERATED_STARTUP}"
chmod 600 "${GENERATED_STARTUP}"

INTERNAL_IP=0
if [[ "${ZONE}" == europe-west4-* ]]; then
  INTERNAL_IP=1
fi

if [ "${SPOT}" -eq 1 ]; then
  CMD=(
    gcloud compute tpus tpu-vm create "${NODE_ID}"
    --zone="${ZONE}"
    --accelerator-type="${ACCELERATOR_TYPE}"
    --version="${RUNTIME_VERSION}"
    --spot
    --service-account="${SERVICE_ACCOUNT}"
    --scopes="${SCOPES}"
    --metadata-from-file="startup-script=${GENERATED_STARTUP}"
  )
else
  CMD=(
    gcloud alpha compute tpus queued-resources create "${QR_NAME}"
    --zone="${ZONE}"
    --node-id="${NODE_ID}"
    --accelerator-type="${ACCELERATOR_TYPE}"
    --runtime-version="${RUNTIME_VERSION}"
    --provisioning-model=flex-start
    --max-run-duration="${DURATION}"
    --service-account="${SERVICE_ACCOUNT}"
    --scopes="${SCOPES}"
    --metadata-from-file="startup-script=${GENERATED_STARTUP}"
  )
fi
if [ "${INTERNAL_IP}" -eq 1 ]; then
  CMD+=(--internal-ips)
fi

if [ "${DRY_RUN}" -eq 1 ]; then
  printf '  %q' "${CMD[@]}"
  echo
  exit 0
fi

"${CMD[@]}"

cat << EOF

已提交 QFT OPSD v6e-1 任务：
  Zone       : ${ZONE}
  QR / Node  : ${QR_NAME} / ${NODE_ID}
  Duration   : ${DURATION} (Flex Start=${SPOT})
  GCS Output : ${QFT_ARCHIVE}/${RUN_NAME}/

查看状态与进度：
  gcloud alpha compute tpus queued-resources describe ${QR_NAME} --zone=${ZONE} --format="value(state.state)"
  gcloud storage cat ${QFT_ARCHIVE}/${RUN_NAME}/progress.json
  gcloud storage cat ${QFT_ARCHIVE}/${RUN_NAME}/speed_benchmark.json
  gcloud storage cat ${QFT_ARCHIVE}/${RUN_NAME}/metrics.csv | tail -n 30
  gcloud storage ls ${QFT_ARCHIVE}/${RUN_NAME}/checkpoints/
EOF
