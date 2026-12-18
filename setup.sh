#!/bin/sh
# One-time setup: venv + pinned wheels, the pinned mujoco_menagerie PiPER model, pinned model weights.
#   ./setup.sh                                          # Qwen2.5-7B-Instruct 4-bit (~4 GB)
#   ./setup.sh mlx-community/Hermes-3-Llama-3.1-8B-4bit  # also cache the second model family
# After this, run.sh needs no network and no API keys.
set -e
cd "$(dirname "$0")"
uv venv -p 3.12 .venv 2>/dev/null || python3 -m venv .venv
(uv pip install -p .venv/bin/python -r requirements.txt) || .venv/bin/pip install -r requirements.txt
rev=$(cd kit && ../.venv/bin/python -c 'from pins import MENAGERIE; print(MENAGERIE)')
asset=vendor/mujoco_menagerie
if [ ! -d "$asset/.git" ]; then
  mkdir -p vendor
  git init -q "$asset"
  git -C "$asset" remote add origin https://github.com/google-deepmind/mujoco_menagerie.git
  git -C "$asset" sparse-checkout set agilex_piper
  git -C "$asset" fetch -q --depth 1 --filter=blob:none origin "$rev"
  git -C "$asset" checkout -q --detach FETCH_HEAD
fi
[ "$(git -C "$asset" rev-parse HEAD)" = "$rev" ] || { echo "expected mujoco_menagerie at $rev" >&2; exit 1; }
(cd kit && ../.venv/bin/python - "${1:-}" <<'PY'
import sys
from huggingface_hub import snapshot_download
from pins import QWEN, REVISIONS
repo = sys.argv[1] or QWEN
snapshot_download(repo, revision=REVISIONS.get(repo))
PY
)
