#!/usr/bin/env bash
# Launch matched Pure DAPO baseline on Qwen3-8B (100% identical data & DAPO settings, MCPO disabled).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MCPO_ENABLE="False"
export OUTPUT_DIR="${OUTPUT_DIR:-runs/pure_dapo_qwen3_8b}"

exec bash "${SCRIPT_DIR}/train_mcpo_dapo_8b.sh" "$@"
