#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 [pitch-deg] [--yaw-deg yaw-deg] [--config path]"
}

pitch=()
yaw=()
config=()
if [[ -v HEAD_TARGET_DEG ]]; then
  pitch=("--head-pitch-deg=${HEAD_TARGET_DEG}")
fi
if [[ -v HEAD_YAW_DEG ]]; then
  yaw=("--head-yaw-deg=${HEAD_YAW_DEG}")
fi
has_pitch=false
while (( $# )); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --yaw-deg|--config)
      if (( $# < 2 )) || [[ "$2" == --* ]]; then
        echo "$1 requires a value" >&2
        exit 2
      fi
      if [[ "$1" == --yaw-deg ]]; then
        yaw=("--head-yaw-deg=$2")
      else
        config=("--config=$2")
      fi
      shift ;;
    --yaw-deg=*) yaw=("--head-yaw-deg=${1#*=}") ;;
    --config=*) config=("$1") ;;
    --*) usage >&2; exit 2 ;;
    *)
      if [[ "${has_pitch}" == true ]]; then
        usage >&2
        exit 2
      fi
      pitch=("--head-pitch-deg=$1")
      has_pitch=true ;;
  esac
  shift
done

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${script_dir}/../humanego_client/start_client.sh" --init-head "${pitch[@]}" "${yaw[@]}" "${config[@]}"
