#!/usr/bin/env bash
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" != bridge ]]; then
  exec "${REPO_ROOT}/humanego_hand_eye_calib/start_calib.sh" "$@"
fi
shift
WS_ROOT="$(dirname "${REPO_ROOT}")"
if [[ "${WS_ROOT##*/}" == src ]]; then
  WS_ROOT="$(dirname "${WS_ROOT}")"
fi
source /opt/ros/noetic/setup.bash
source "${WS_ROOT}/devel/setup.bash"
launch=(roslaunch humanego_hand_eye_calib hand_eye_calib.launch)
case "${1:-}" in
  teleop) shift; LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 exec "${launch[@]}" teleop:=true "$@" ;;
  stereo) shift; exec "${launch[@]}" include_stereo:=true "$@" ;;
  *) exec "${launch[@]}" "$@" ;;
esac
