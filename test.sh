#!/bin/sh
# Every check that needs no model, no GPU and no network (about 30 minutes: it replays the saved runs).
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then ./setup.sh; fi
unset PYTHONPATH  # as run.sh does: the tests run jobs, and a job refuses to start with it set
# Python keeps compiled copies of modules (__pycache__) and runs one in place of its source file if the copy
# was made of a file with the same date and size. What a job records about the installed packages is read from
# the source files, so nothing of the kit reads such a copy: Python is started to write none, and to look for
# them under /dev/null, where there is none and none can be put (the tests do not start otherwise).
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX=/dev/null
exec .venv/bin/python -m unittest discover -s tests "$@"
