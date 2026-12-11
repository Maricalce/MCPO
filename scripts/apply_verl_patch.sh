#!/usr/bin/env bash
# Apply the MCPO drop-in patch onto an upstream VERL checkout.
# Usage: bash scripts/apply_verl_patch.sh /path/to/verl

set -euo pipefail

VERL_DIR="${1:?Usage: bash scripts/apply_verl_patch.sh /path/to/verl}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PATCH_ROOT="${REPO_ROOT}/verl_patch"

if [[ ! -d "${VERL_DIR}/verl" ]]; then
    echo "Error: '${VERL_DIR}' does not look like a VERL repository (missing verl/ directory)." >&2
    exit 1
fi

echo "[MCPO] Copying drop-in files from ${PATCH_ROOT}/verl -> ${VERL_DIR}/verl"
cp -rv "${PATCH_ROOT}/verl/"* "${VERL_DIR}/verl/"

echo "[MCPO] Verifying Python syntax on patched files..."
python3 -m py_compile \
    "${VERL_DIR}/verl/trainer/ppo/gradient_mcpo.py" \
    "${VERL_DIR}/verl/workers/actor/dp_actor.py" \
    "${VERL_DIR}/verl/workers/config/actor.py" \
    "${VERL_DIR}/verl/trainer/ppo/ray_trainer.py" \
    "${VERL_DIR}/verl/trainer/main_ppo.py" \
    "${VERL_DIR}/verl/utils/reward_score/reasoning_format.py"

echo "[MCPO] Patch applied and verified successfully."
