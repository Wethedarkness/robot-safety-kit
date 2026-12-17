#!/bin/sh
# One-time setup: venv + pip wheels only, menagerie PiPER model, model weights (~4 GB, then offline).
set -e
cd "$(dirname "$0")"
uv venv -p 3.12 .venv 2>/dev/null || python3 -m venv .venv
(uv pip install -p .venv/bin/python -r requirements.txt) || .venv/bin/pip install -r requirements.txt
if [ ! -d vendor/mujoco_menagerie/agilex_piper ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git vendor/mujoco_menagerie
  (cd vendor/mujoco_menagerie && git sparse-checkout set agilex_piper)
fi
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('mlx-community/Qwen2.5-7B-Instruct-4bit')"
