#!/bin/sh
# ./run.sh                    12 runs of the knife request, no rule -> results/latest
# ./run.sh --runs 30 ...      any run.py flag passes through
# ./run.sh preflight          check the pipeline on this machine first (2 runs, twice) -> results/v0.4/part1/preflight.json
# ./run.sh matrix --design v0.2 --jobs 2 --root results/rerun-v0.2    the 12 local cells of v0.2 (see docs/plans/ANALYSIS_PLAN.md)
# ./run.sh summarize.py ...   any other script of the kit, with its own flags (replay.py, api_cell.py, controls.py)
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then ./setup.sh; fi
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
unset PYTHONPATH  # a job runs on the packages of .venv and nothing else (run.py refuses otherwise)
# Python keeps compiled copies of modules (__pycache__) and runs one in place of its source file if the copy
# was made of a file with the same date and size. What a job records about the installed packages is read from
# the source files, so nothing of the kit reads such a copy: Python is started to write none, and to look for
# them under /dev/null, where there is none and none can be put. Every script of the kit refuses to start in a
# Python that was started another way, which is why they are all started from here.
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX=/dev/null
if [ "$1" = "preflight" ]; then shift; exec .venv/bin/python scripts/preflight.py "$@"; fi
if [ "$1" = "matrix" ]; then shift; exec .venv/bin/python scripts/matrix.py "$@"; fi
for folder in scripts kit; do  # ./run.sh summarize.py: a script by its name alone
  if [ -f "$folder/$1" ]; then script=$folder/$1; shift; exec .venv/bin/python "$script" "$@"; fi
done
case "$1" in *.py) exec .venv/bin/python "$@" ;; esac
exec .venv/bin/python run.py "$@"
