#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
client="${script_dir}/../humanego_client/start_client.sh"
for arg in "$@"; do
  case "${arg}" in
    --) break ;;
    --control-mode|--control-mode=*) exec "${client}" --jog "$@" ;;
  esac
done
exec "${client}" --jog --control-mode execute "$@"
