#!/bin/sh
# One command, end to end: ./run.sh            (12 runs, Qwen2.5-7B-Instruct 4-bit, offline)
#                          ./run.sh --runs 30  (any run.py flag passes through)
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then ./setup.sh; fi
HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} exec .venv/bin/python run.py "$@"
