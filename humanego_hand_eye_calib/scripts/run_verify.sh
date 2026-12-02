#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_run_conda.sh" "${SCRIPT_DIR}/verify_hand_eye.py" "$@"
