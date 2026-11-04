#!/bin/bash
# Installs Python dependencies when running in a Claude Code cloud session.
# Does nothing on your local machine.
set -euo pipefail

if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

cd "${CLAUDE_PROJECT_DIR:-$(pwd)}"

# CPU-only PyTorch is enough for the synthetic/tiny-encoder tests (no GPU in cloud sessions).
# Prefer the small CPU wheel; fall back to PyPI if download.pytorch.org is not reachable
# under the environment's network policy (PyPI's Linux wheel is larger but works on CPU).
if ! python3 -c "import torch" >/dev/null 2>&1; then
  python3 -m pip install --quiet "torch>=2.3,<3" --index-url https://download.pytorch.org/whl/cpu \
    || python3 -m pip install --quiet "torch>=2.3,<3"
fi

python3 -m pip install --quiet -r requirements.txt ipython

echo "CORA-BN cloud environment ready."
