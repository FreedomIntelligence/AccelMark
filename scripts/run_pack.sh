#!/usr/bin/env bash
# AccelMark — One-command benchmark pack runner for 2026 text & multimodal suites.
#
# Usage:
#   bash scripts/run_pack.sh --profile <starter|2026-core|vlm|all> [options]
#
# Options:
#   --profile <name>   Workload pack:
#                        starter   : suite_F --model-track qwen3_06b (~10 min)
#                        2026-core : suite_A (qwen3_8b), suite_D (qwen3_32b), suite_G (qwen3_30b_a3b)
#                        vlm       : suite_I (Qwen3-VL-8B multimodal)
#                        all       : starter + 2026-core + vlm
#   --runner <spec>    Runner ID, alias (vllm, sglang, ascend, rocm, hygon, mlx...), or auto (default: auto)
#   --mirror           Use Tsinghua PyPI mirror & hf-mirror.com
#   --tp <N>           Pass --tensor-parallel-size N to runs
#   --skip-setup       Reuse active Python environment without calling setup_env.sh
#   --dry-run          Print resolved commands without installing or running models

set -euo pipefail

PROFILE="2026-core"
RUNNER_SPEC="auto"
USE_MIRROR=0
TP_SIZE=""
SKIP_SETUP=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)    PROFILE="$2"; shift 2 ;;
    --runner)     RUNNER_SPEC="$2"; shift 2 ;;
    --mirror)     USE_MIRROR=1; shift ;;
    --tp)         TP_SIZE="$2"; shift 2 ;;
    --skip-setup) SKIP_SETUP=1; shift ;;
    --dry-run)    DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

case "${PROFILE}" in
  starter)
    SUITES=("suite_F:qwen3_06b")
    ;;
  2026-core)
    SUITES=("suite_A:qwen3_8b" "suite_D:qwen3_32b" "suite_G:qwen3_30b_a3b")
    ;;
  vlm)
    SUITES=("suite_I:")
    ;;
  all)
    SUITES=("suite_F:qwen3_06b" "suite_A:qwen3_8b" "suite_D:qwen3_32b" "suite_G:qwen3_30b_a3b" "suite_I:")
    ;;
  *)
    echo "Error: unknown --profile '${PROFILE}' (expected starter, 2026-core, vlm, or all)" >&2
    exit 1
    ;;
esac

if [[ "${USE_MIRROR}" -eq 1 ]]; then
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  echo "[INFO] HF_ENDPOINT=${HF_ENDPOINT}"
fi

resolve_runner() {
  local suite_id="$1"
  python3 -c '
import sys
sys.path.insert(0, ".")
from run import resolve_runner_id
rid, note = resolve_runner_id(sys.argv[1], suite_id=sys.argv[2])
if not rid:
    msg = note or "unknown runner"
    print(f"ERROR:{msg}", file=sys.stderr)
    sys.exit(1)
print(rid)
' "${RUNNER_SPEC}" "${suite_id}"
}

SETUP_DONE=""
run_or_echo() {
  echo "+ $*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "$@"
  fi
}

if [[ ! -f "${REPO_ROOT}/configs/submitter.yaml" ]]; then
  if [[ -n "${USER:-}" ]]; then
    run_or_echo python3 run.py --init --name "${USER}"
  else
    run_or_echo python3 run.py --init
  fi
fi

for item in "${SUITES[@]}"; do
  suite_id="${item%%:*}"
  track_id="${item#*:}"

  runner_id="$(resolve_runner "${suite_id}")"
  venv_dir="${REPO_ROOT}/.venv-${runner_id}"
  py_bin="python3"

  if [[ "${SKIP_SETUP}" -eq 0 ]]; then
    if [[ ":${SETUP_DONE}:" != *":${runner_id}:"* ]]; then
      setup_args=("${REPO_ROOT}/scripts/setup_env.sh" "${runner_id}")
      if [[ "${USE_MIRROR}" -eq 1 ]]; then
        setup_args+=(--mirror)
      fi
      run_or_echo bash "${setup_args[@]}"
      SETUP_DONE="${SETUP_DONE}:${runner_id}"
    fi
    if [[ -x "${venv_dir}/bin/python" ]]; then
      py_bin="${venv_dir}/bin/python"
    elif [[ "${DRY_RUN}" -eq 1 ]]; then
      py_bin="${venv_dir}/bin/python"
    fi
  fi

  cmd=("${py_bin}" run.py --runner "${runner_id}" --suite "${suite_id}" --scenario default)
  if [[ -n "${track_id}" ]]; then
    cmd+=(--model-track "${track_id}")
  fi
  if [[ -n "${TP_SIZE}" ]]; then
    cmd+=(--tensor-parallel-size "${TP_SIZE}")
  fi

  echo ""
  echo "==> Running ${suite_id}${track_id:+ (--model-track ${track_id})} with ${runner_id}"
  run_or_echo "${cmd[@]}"
done

echo ""
echo "==> Pack complete (${PROFILE}). Next step to validate & prepare PR/ZIP:"
echo "    python3 run.py --submit"
