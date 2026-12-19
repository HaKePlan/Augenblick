# Augenblick

**Automated blink detection in great apes.** Augenblick reads videos of
chimpanzees and orangutans, decides for every frame whether the eye is open,
closed or not visible, and turns that into a list of **blink timestamps** per
video, comparable with manual [BORIS](https://www.boris.unito.it/) annotations.

*Augenblick* is German for "moment", literally "eye-glance". The tool answers
both halves of the question: is the eye closed, and *when*.

Semester project for the module DSCI – Data Science (MSc Business Informatics,
Bern University of Applied Sciences, HS26), built for blink research on
orangutans and chimpanzees.

> **Status:** work in progress. The pipeline runs end to end on a sample of
> the data; models trained on the full dataset and their results follow.

## How it works

```
video ──► PrimateFace ──► eye crop ──► fine-tuned CNN ──► p(open/closed/not visible)
          face + 68 landmarks                              per frame
                                                              │
blink timestamps ◄── short closed runs (≈ 100–300 ms) ◄───────┘
        │
        └──► compared with the BORIS annotations (precision, recall, timing error)
```

1. **Face and eyes:** [PrimateFace](https://github.com/KordingLab/PrimateFace)
   finds the face and its landmarks; the eye region is cut out of the frame.
   The landmarks alone do not follow lid closure, hence step 2.
2. **Frame classifier:** a pretrained network (via `timm`), fine-tuned on eye
   crops labelled from the BORIS annotations. Several backbones are compared.
3. **Events:** the per-frame "closed" signal is thresholded; short closed runs
   are blinks, longer ones eyes closed. Stretches where the eyes are not
   visible are excluded.
4. **Evaluation:** detected blinks are matched one-to-one with the annotated
   ones within a timing tolerance.

The data is split by **recording session**, never by frame: neighbouring
frames are near-duplicates and would leak into the test set.

## Setup

Needs [uv](https://docs.astral.sh/uv/) (`brew install uv`). The script creates
`.venv` with Python 3.12 and the PrimateFace stack, which needs a few special
install flags (see the comments in `setup_env.sh`). Python 3.14 does not work
(the MMPose dependencies don't build there).

```bash
./setup_env.sh
.venv/bin/python -m pytest
```

Developed on Apple Silicon (`device="mps"` in the configs); set `"cuda"` or
`"cpu"` in a notebook's configuration cell elsewhere.

## Data

The research data is **not** part of this repository and is not shared online.
Put it here (gitignored):

```
data/raw/videos/        *.mp4 (file name = <BORIS observation id>_<date>_Cam.mp4)
data/raw/annotations/   BORIS exports (.xlsx) + .boris project files, one pair per species
```

Every notebook can point to another location (e.g. an external drive) in its
configuration cell.

Ethogram used: `0.1` blink (the target), `0.2` eyes not visible (excluded),
`0.3` eyes closed, `0.4` stimulus on. Videos: 25 fps, 1920 × 1080.

## Running the pipeline

Open the notebooks in order, with the `.venv` kernel. Each has **one
configuration cell** at the top where every setting is written out; all logic
lives in `src/`. Steps are resumable: re-running skips finished work.

| Notebook | Does | Writes to |
|---|---|---|
| `01_data.ipynb` | BORIS annotations → session split → eye/face crops | `data/` |
| `02_training.ipynb` | fine-tunes pretrained networks, logs every run | `outputs/models/`, `experiments/log.csv` |
| `03_evaluation.ipynb` | frame-level metrics: confusion matrices, PR/ROC, calibration, errors | — |
| `04_blinks.ipynb` | classifier over whole videos → blink timestamps, compared with BORIS | `outputs/scores/`, `outputs/blinks/` |
| `05_report_figures.ipynb` | image-processing figures for the report | `report/figures/` |
| `06_demo.ipynb` | demo videos: annotated full video + slow-motion blink highlights | `outputs/demo/` |

**Main output:** one CSV per video in `outputs/blinks/<run>/` with
`video_id, subject, event_type, start_s, stop_s` (event type `blink` or
`eyes_closed`, times in seconds; for a blink, start = stop).

## Layout

```
src/shared/      config (paths, settings) and Pydantic data models
src/data/        BORIS loading, split, frame selection, cropping
src/model/       pretrained backbones, training, inference over videos
src/evaluation/  frame metrics, frames → blink events, comparison with BORIS, demo videos
tests/           pytest
notebooks/       how the pipeline is run (thin drivers over src/)
experiments/     log.csv: one row per training run (config + metrics)
report/          LaTeX report (build with latexmk inside report/)
docs/context/    project context and technical notes
data/            raw research data + everything derived from it (gitignored)
outputs/         models, scores, blinks, demo videos (gitignored)
```

`PLAN.md` holds the plan and progress; `CLAUDE.md` the project conventions.
