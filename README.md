# Great-ape blink detection

Semester project (BFH, DSCI, HS26). Detects blinks in videos of orangutans and
chimpanzees by classifying each frame as eye open/closed with a fine-tuned
pretrained CNN, then turning runs of closed frames into blink timestamps that
can be compared with manual BORIS annotations.

Research data (videos, BORIS exports) is **not** part of this repository.

## Setup

Needs [uv](https://docs.astral.sh/uv/) (`brew install uv`). The script creates
`.venv` with Python 3.12 and the PrimateFace face/landmark stack, which needs a
few special install flags (see the comments in `setup_env.sh`).

```bash
./setup_env.sh
.venv/bin/python -m pytest
```

Point the pipeline at the data (outside the repo):

```bash
export BLINK_VIDEO_DIR=/path/to/videos
export BLINK_ANNOTATION_FILE=/path/to/boris_export.xlsx
export BLINK_BORIS_PROJECT=/path/to/project.boris

# events per video + which video file belongs to which observation
python -m src.data.boris_summary
```

## Layout

```
src/shared/      config (paths, settings) and Pydantic data models
src/data/        BORIS loading, frame extraction, cropping, dataset building
src/model/       pretrained backbones, training, inference
src/evaluation/  frame metrics, frames -> blink events, comparison with BORIS
tests/           pytest
notebooks/       thin drivers over src/ only
experiments/     log.csv: one row per training run
report/          LaTeX report (latexmk)
docs/context/    project context (course material stays local, not in git)
data/, outputs/  generated, gitignored
```

See `PLAN.md` for the plan and `CLAUDE.md` for conventions.
