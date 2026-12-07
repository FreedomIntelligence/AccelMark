#!/usr/bin/env bash
# AccelMark — One-command A800-80GB end-to-end validation & data-collection script.
#
# Uses one unified vLLM>=0.8.5 runner environment (nvidia_vllm_vlm_75a7e4e5) that
# covers both 2026 text models (Qwen3 / Gemma-3) and multimodal Suite I (Qwen3-VL),
# plus optional OpenAI endpoint smoke test & hyperparameter sweep preset.
#
# Usage:
#   bash scripts/run_a800_pack.sh [options]
#
# Options:
#   --profile <a800-core|a800-full>  Core: Suite F(qwen3_06b) + Suite A(qwen3_8b + multiturn) + Suite I(VLM)
#                                    Full: Core + Suite D(qwen3_32b + multiturn) [default: a800-core]
#   --mirror                         Use Tsinghua PyPI mirror & HF_ENDPOINT=https://hf-mirror.com
#   --cache-dir <dir>                Put HF_HOME on a large data disk (e.g. /root/autodl-tmp/hf_cache)
#   --with-endpoint-smoke            Start local vllm serve on :8100 and smoke-test `--runner endpoint`
#   --with-sweep                     Run `tools/sweep_recipe.py --profile sla` on Suite A (qwen3_8b)
#   --skip-setup                     Reuse active Python environment without running setup_env.sh
#   --skip-prefetch                  Skip scripts/prefetch_models.py step
#   --dry-run                        Print exact commands without installing or running GPU jobs

set -euo pipefail

PROFILE="a800-core"
USE_MIRROR=0
CACHE_DIR=""
WITH_ENDPOINT_SMOKE=0
WITH_SWEEP=0
SKIP_SETUP=0
SKIP_PREFETCH=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)             PROFILE="$2"; shift 2 ;;
    --mirror)              USE_MIRROR=1; shift ;;
    --cache-dir)           CACHE_DIR="$2"; shift 2 ;;
    --with-endpoint-smoke) WITH_ENDPOINT_SMOKE=1; shift ;;
    --with-sweep)          WITH_SWEEP=1; shift ;;
    --skip-setup)          SKIP_SETUP=1; shift ;;
    --skip-prefetch)       SKIP_PREFETCH=1; shift ;;
    --dry-run)             DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

case "${PROFILE}" in
  a800-core|a800-full) ;;
  *)
    echo "Error: invalid --profile '${PROFILE}' (expected a800-core or a800-full)" >&2
    exit 1
    ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

RUNNER_ID="nvidia_vllm_vlm_75a7e4e5"
VENV_DIR="${REPO_ROOT}/.venv-${RUNNER_ID}"
PY_BIN="python3"
ENDPOINT_PID=""

cleanup() {
  if [[ -n "${ENDPOINT_PID}" ]]; then
    kill "${ENDPOINT_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

run_or_echo() {
  echo "+ $*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "$@"
  fi
}

if [[ "${USE_MIRROR}" -eq 1 ]]; then
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  echo "[INFO] HF_ENDPOINT=${HF_ENDPOINT}"
fi

if [[ -n "${CACHE_DIR}" ]]; then
  mkdir -p "${CACHE_DIR}"
  export HF_HOME="${CACHE_DIR}"
  export HF_HUB_CACHE="${CACHE_DIR}/hub"
  echo "[INFO] HF_HOME=${HF_HOME}"
fi

if [[ "${SKIP_SETUP}" -eq 0 ]]; then
  setup_args=("${REPO_ROOT}/scripts/setup_env.sh" "${RUNNER_ID}" --serve)
  if [[ "${USE_MIRROR}" -eq 1 ]]; then
    setup_args+=(--mirror)
  fi
  run_or_echo bash "${setup_args[@]}"
  if [[ "${DRY_RUN}" -eq 0 && -x "${VENV_DIR}/bin/pip" ]]; then
    pip_extra=()
    if [[ "${USE_MIRROR}" -eq 1 ]]; then
      pip_extra+=(-i https://pypi.tuna.tsinghua.edu.cn/simple)
    fi
    run_or_echo "${VENV_DIR}/bin/pip" install "${pip_extra[@]}" hf_transfer httpx
  fi
fi

if [[ "${SKIP_SETUP}" -eq 0 && ( -x "${VENV_DIR}/bin/python" || "${DRY_RUN}" -eq 1 ) ]]; then
  PY_BIN="${VENV_DIR}/bin/python"
fi

if [[ "${SKIP_PREFETCH}" -eq 0 ]]; then
  prefetch_args=("${REPO_ROOT}/scripts/prefetch_models.py" --profile "${PROFILE}")
  if [[ "${USE_MIRROR}" -eq 1 ]]; then
    prefetch_args+=(--mirror)
  fi
  if [[ -n "${CACHE_DIR}" ]]; then
    prefetch_args+=(--cache-dir "${CACHE_DIR}")
  fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    prefetch_args+=(--dry-run)
    echo "+ ${PY_BIN} ${prefetch_args[*]}"
    python3 "${prefetch_args[@]}"
  else
    run_or_echo "${PY_BIN}" "${prefetch_args[@]}"
  fi
fi

if [[ ! -f "${REPO_ROOT}/configs/submitter.yaml" ]]; then
  run_or_echo "${PY_BIN}" run.py --init --name "${USER:-accelmark_tester}"
fi

echo ""
echo "==> [1/3] Suite F (Qwen3-0.6B, starter consumer/edge track)"
run_or_echo "${PY_BIN}" run.py --runner "${RUNNER_ID}" --suite suite_F --model-track qwen3_06b --scenario default

echo ""
echo "==> [2/3] Suite A (Qwen3-8B, default + agent multiturn prefix-caching)"
run_or_echo "${PY_BIN}" run.py --runner "${RUNNER_ID}" --suite suite_A --model-track qwen3_8b --scenario default
run_or_echo "${PY_BIN}" run.py --runner "${RUNNER_ID}" --suite suite_A --model-track qwen3_8b --scenario multiturn

echo ""
echo "==> [3/3] Suite I (Qwen3-VL-8B-Instruct multimodal VLM)"
run_or_echo "${PY_BIN}" run.py --runner "${RUNNER_ID}" --suite suite_I --scenario default

if [[ "${PROFILE}" == "a800-full" ]]; then
  echo ""
  echo "==> [Extra] Suite D (Qwen3-32B, 28K long-context + agent multiturn)"
  run_or_echo "${PY_BIN}" run.py --runner "${RUNNER_ID}" --suite suite_D --model-track qwen3_32b --scenario default
  run_or_echo "${PY_BIN}" run.py --runner "${RUNNER_ID}" --suite suite_D --model-track qwen3_32b --scenario multiturn
fi

if [[ "${WITH_ENDPOINT_SMOKE}" -eq 1 ]]; then
  echo ""
  echo "==> [Optional] External OpenAI Endpoint smoke test (vllm serve :8100 + --runner endpoint)"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "+ ${PY_BIN} -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-0.6B --host 127.0.0.1 --port 8100 --dtype bfloat16 --gpu-memory-utilization 0.45 &"
    echo "+ ${PY_BIN} run.py --runner endpoint --endpoint http://127.0.0.1:8100/v1 --served-model Qwen/Qwen3-0.6B --framework-label \"vLLM Server\" --deployment-topology external_endpoint --suite suite_F --model-track qwen3_06b --scenario offline"
  else
    "${PY_BIN}" -m vllm.entrypoints.openai.api_server \
      --model Qwen/Qwen3-0.6B --host 127.0.0.1 --port 8100 \
      --dtype bfloat16 --gpu-memory-utilization 0.45 \
      > /tmp/accelmark_vllm_endpoint.log 2>&1 &
    ENDPOINT_PID=$!

    "${PY_BIN}" -c '
import time, urllib.request
url = "http://127.0.0.1:8100/v1/models"
for _ in range(90):
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            if r.status == 200:
                print("vLLM endpoint ready on :8100")
                raise SystemExit(0)
    except Exception:
        time.sleep(2)
raise SystemExit("Timeout waiting for vLLM endpoint on :8100 (see /tmp/accelmark_vllm_endpoint.log)")
'
    "${PY_BIN}" run.py --runner endpoint \
      --endpoint http://127.0.0.1:8100/v1 \
      --served-model Qwen/Qwen3-0.6B \
      --framework-label "vLLM Server" \
      --deployment-topology external_endpoint \
      --suite suite_F --model-track qwen3_06b --scenario offline
    kill "${ENDPOINT_PID}" >/dev/null 2>&1 || true
    ENDPOINT_PID=""
  fi
fi

if [[ "${WITH_SWEEP}" -eq 1 ]]; then
  echo ""
  echo "==> [Optional] Hyperparameter Sweep (--profile sla)"
  run_or_echo "${PY_BIN}" tools/sweep_recipe.py \
    --runner "${RUNNER_ID}" --suite suite_A --model-track qwen3_8b \
    --profile sla --save-report results/a800_sweep_sla.json
fi

echo ""
echo "==> A800 validation pack complete (${PROFILE})."
echo "    Inspect and validate all generated results with:"
echo "    ${PY_BIN} run.py --submit"
