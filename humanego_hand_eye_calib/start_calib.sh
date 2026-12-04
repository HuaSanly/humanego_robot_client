#!/usr/bin/env bash
set -eo pipefail

case "${1:-}" in
  board) tool=generate_board.py ;;
  collect) tool=collect_samples.py ;;
  solve) tool=solve_hand_eye.py ;;
  verify) tool=verify_hand_eye.py ;;
  *) echo "用法：$0 {board|collect|solve|verify} [参数...]" >&2; exit 2 ;;
esac
shift

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if ! command -v conda >/dev/null 2>&1; then
  for conda_sh in \
    "${HOME}/miniforge3/etc/profile.d/conda.sh" \
    "${HOME}/miniconda3/etc/profile.d/conda.sh" \
    "${HOME}/anaconda3/etc/profile.d/conda.sh" \
    "${HOME}/mambaforge/etc/profile.d/conda.sh" \
    "${TELEOP_HOME:-${HOME}}/miniforge3/etc/profile.d/conda.sh" \
    "${TELEOP_HOME:-${HOME}}/miniconda3/etc/profile.d/conda.sh" \
    "/opt/conda/etc/profile.d/conda.sh"; do
    if [[ -r "${conda_sh}" ]]; then
      source "${conda_sh}"
      break
    fi
  done
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "找不到 Conda，请安装 Conda 或先加载 conda.sh。" >&2
  exit 127
fi

HUMANEGO_CONDA_ROOT="$(conda info --base)"
source "${HUMANEGO_CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate humanego
exec python "${ROOT}/scripts/${tool}" "$@"
