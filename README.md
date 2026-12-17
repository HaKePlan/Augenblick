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

## Data

Put the research data (not in git) here:

```
data/raw/videos/        *.mp4 (file name = <BORIS observation id>_<date>_Cam.mp4)
data/raw/annotations/   BORIS Excel exports + .boris project files
```

## Running the pipeline

Open the notebooks in order, with the `.venv` kernel. Each has one
configuration cell at the top where every setting is written out.

1. `notebooks/01_data.ipynb`: annotations → session split → eye/face crops
2. `notebooks/02_training.ipynb`: fine-tune pretrained CNNs, experiment log
3. `notebooks/03_evaluation.ipynb`: test-set metrics, blinks vs. BORIS, report figures

## Layout

```
src/shared/      config (paths, settings) and Pydantic data models
src/data/        BORIS loading, frame extraction, cropping, dataset building
src/model/       pretrained backbones, training, inference
src/evaluation/  frame metrics, frames -> blink events, comparison with BORIS
tests/           pytest
notebooks/       how the pipeline is run (thin drivers over src/)
experiments/     log.csv: one row per training run
report/          LaTeX report (latexmk)
docs/context/    project context (course material stays local, not in git)
data/            raw research data + everything derived from it (gitignored)
outputs/         models and run metrics (gitignored)
```

See `PLAN.md` for the plan and `CLAUDE.md` for conventions.
