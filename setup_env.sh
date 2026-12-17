#!/usr/bin/env bash
# Create the project venv (.venv, Python 3.12) with the full PrimateFace stack.
# Needs uv (https://docs.astral.sh/uv/): `brew install uv` or `pipx install uv`.
# uv downloads a standalone Python 3.12 if none is installed.
set -euo pipefail
cd "$(dirname "$0")"

uv venv --python 3.12 .venv
export VIRTUAL_ENV="$PWD/.venv"

uv pip install -r requirements.txt
uv pip install --no-deps -r requirements-mm.txt
# xtcocotools needs numpy/cython at build time, so no build isolation.
uv pip install cython
uv pip install --no-build-isolation xtcocotools==1.14.3

.venv/bin/python -W ignore -c "import primateface._processor as p; assert p._HAS_MMPOSE, 'MMPose not importable'; print('PrimateFace + MMPose OK')"
