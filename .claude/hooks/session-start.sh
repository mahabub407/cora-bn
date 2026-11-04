#!/bin/bash
# Installs Python dependencies when running in a Claude Code cloud session.
# Does nothing on your local machine.
set -euo pipefail

if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

cd "${CLAUDE_PROJECT_DIR:-$(pwd)}"

TORCH_SPEC="torch>=2.3,<3"
TORCH_CPU_INDEX="https://download.pytorch.org/whl/cpu"

# PyTorch on CPU is enough for the synthetic/tiny-encoder tests (no GPU in cloud sessions).
# 1. Try the small CPU-only wheel from download.pytorch.org.
# 2. If that fails (in some sessions the egress proxy answers 403 for that host while
#    pypi.org works), fall back to PyPI: the CUDA-enabled wheel plus nvidia-* packages.
#    That is ~5 GB installed and took ~14 min in one cloud session (hence the 1800 s
#    hook timeout in .claude/settings.json), but it runs fine on CPU-only machines.
#    --no-cache-dir avoids keeping a second multi-GB copy of those wheels in ~/.cache/pip.
if python3 -c "import torch" >/dev/null 2>&1; then
  torch_source="already installed"
elif python3 -m pip install --quiet "$TORCH_SPEC" --index-url "$TORCH_CPU_INDEX"; then
  torch_source="CPU-only wheel from download.pytorch.org"
else
  echo "PyTorch install from $TORCH_CPU_INDEX failed (see pip output);" \
    "falling back to PyPI: CUDA-enabled wheel + nvidia-* packages, a few GB."
  if python3 -m pip install --quiet --no-cache-dir "$TORCH_SPEC"; then
    torch_source="PyPI fallback: CUDA-enabled build, runs on CPU"
  else
    # Keep going: requirements.txt is still installed, and accelerate's torch
    # dependency gives PyPI one more try. The check at the end decides.
    torch_source="PyPI, as a requirements.txt dependency"
    echo "WARNING: PyTorch install failed from both $TORCH_CPU_INDEX and PyPI;" \
      "installing requirements.txt anyway." >&2
  fi
fi

# Always install the remaining dependencies, whichever PyTorch source worked.
python3 -m pip install --quiet -r requirements.txt ipython

if ! versions="$(python3 -c 'import torch, transformers; print(torch.__version__, transformers.__version__)')"; then
  echo "ERROR: torch/transformers are not importable after setup; see the pip errors above." >&2
  exit 1
fi
read -r torch_version transformers_version <<<"$versions"
echo "CORA-BN cloud environment ready: torch $torch_version ($torch_source)," \
  "transformers $transformers_version."
