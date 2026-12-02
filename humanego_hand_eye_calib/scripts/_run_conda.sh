# Sourced by the four calibration tools; ROS processes use the system Python.
set -eo pipefail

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
  echo "Conda was not found. Set up Conda or source its conda.sh before retrying." >&2
  exit 127
fi

HUMANEGO_CONDA_ROOT="$(conda info --base)"
source "${HUMANEGO_CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate humanego
exec python "$@"
