#!/usr/bin/env bash
set -eo pipefail

WS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "${WS_ROOT##*/}" == src ]]; then
  WS_ROOT="$(dirname "${WS_ROOT}")"
fi
source /opt/ros/noetic/setup.bash
source "${WS_ROOT}/devel/setup.bash"
exec roslaunch humanego_ros_adapter adapter.launch "$@"
