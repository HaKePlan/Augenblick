# PLAN: great-ape blink detection

No dates: stages in priority order. A **rough complete version** (stages 1–6) comes first; later work improves it rather than being required for it. Hard limit: Moodle upload 31.12.2026, 23:59.

Legend: ☐ open · ◐ in progress · ☑ done · ⏸ waiting on someone else

## Stage 0 – Setup (no data needed)

- ☑ Plan discussed; `CLAUDE.md` and `docs/context/` updated (species, data situation, decisions)
- ☑ Repo skeleton, `.gitignore`, venv, LaTeX report skeleton
- ☐ GitHub repo (private recommended: course material and research context)
- ☐ Install `ffmpeg`/`ffprobe` (`brew install ffmpeg`)
- ☑ BORIS loader against the documented format (`src/data/boris.py`; summary: `python -m src.data.boris_summary <xlsx>`). Adjust when the real file arrives
- ☑ Event evaluation (`src/evaluation/events.py`): one-to-one matching within ± tolerance (default 0.1 s, placeholder), recall, precision, F1, signed timing error; tested with synthetic data
- ☐ Search for existing pretrained primate/chimpanzee/orangutan face detectors (could solve the crop step)
- ⏸ Researchers' answer: acceptable timing tolerance and error rates, cost of missed vs. false blinks

## Stage 1 – Data in (needs sample videos)

First findings (17.12., see `docs/context/annotation-format.md`): 25 fps, 1080p; ethogram `0.2` = not visible (not closed!); only 4 of 10 videos annotated; export covers 432 observations. One blink checked by eye: lid closed from frame −1 to ≥ +3 around the marked frame.

- ☑ Code fixed to the real ethogram (`0.2` = `not_visible`, `0.3` = `eyes_closed`, 25 fps) and video ↔ observation matching via the `.boris` file (`src/data/boris_project.py`)
- ⏸ Ask researchers: annotations for the `Bagus_…`/`MajaNew_…` videos? The videos for the other 428 observations? Species of Bagus and Maja?

- ☐ Decide where videos live (Mac / home server); set `BLINK_VIDEO_DIR`, `BLINK_ANNOTATION_FILE`
- ☐ `ffprobe` every video: fps (expect 30, check for variable frame rate), resolution, duration, codec
- ☐ Load BORIS export; match `Observation id` ↔ video file names; report mismatches
- ☐ Statistics: blinks per video and species, eyes-closed durations, gaps between blinks
- ☐ Look at labelled blink frames: is the marked frame really closed? Systematic key-press delay (offset)? Bursts of many "blinks" within < 1 s?
- ☐ **Fix the test split now**: ~2 videos per species, by hash, never touched for tuning

## Stage 2 – Image dataset

- ☐ Frame extraction around labelled events + sampled "open" frames (rules in `docs/context/approach.md`)
- ☐ Face/eye crop: simplest thing that works (fixed crop → pretrained face detector → small trained detector)
- ☐ Show why HSV object extraction fails on this data (one figure, for the report)
- ☐ Contact sheets per class; skim and fix obvious label problems
- ☐ Decide on a third class `not_visible` (face turned away / occluded), based on what the sample looks like

## Stage 3 – Frame classifier (graded core)

- ☐ Baseline: one small pretrained network fine-tuned, open vs. closed
- ☐ Architecture comparison, one change at a time, ≥ 3 topologies, e.g.:
  - small: MobileNetV3-Small
  - medium: ResNet-18 / EfficientNet-B0
  - larger or different family: ConvNeXt-Tiny
  - plus one topology variant on the best one (e.g. frozen backbone + extra head layer vs. full fine-tune)
- ☐ Mean ± std over a few seeds if training is cheap enough
- ☐ Rudimentary learning curve (e.g. 25 % / 50 % / 100 % of training videos)
- ☐ Every run logged in `experiments/log.csv`

## Stage 4 – Video → blink timestamps (the real result)

- ☐ Run the classifier over every frame of the test videos → probability curve
- ☐ Smooth, threshold, find "closed" runs; short run = blink, long run = eyes closed; tune cutoffs on validation videos only
- ☐ Output a BORIS-like table (video, time, type)
- ☐ Event-level evaluation against BORIS on the test videos: blink recall, precision, timing error (ms), blink rate per video

## Stage 5 – Evaluation for the report

- ☐ Confusion matrices **train and test separately**, per-class precision/recall, PR curve
- ☐ Example images per class (variation within class) and typical errors
- ☐ Use-case section: annotation cost today, cost of missed vs. false blinks → minimum blink recall/precision/timing tolerance (⏸ needs the researchers' answer)

## Stage 6 – Report (LaTeX, English, ~15 pages)

Chapters mapped to the grading grid (`docs/context/grading.md`):

| Chapter | Covers |
|---|---|
| 1 Introduction / context | study, manual BORIS annotation, goal |
| 2 Use case | use-case orientation (2/21): quantified, justified |
| 3 Data and image processing | image processing shown (3/21): raw vs. crop, parameters, HSV failure |
| 4 Model and optimisation | modelling discussion (2/21): systematic architecture comparison, train vs. test separated |
| 5 Evaluation | completion (6/21) + confusion matrices (1/21) + use-case evaluation (5/21): frame and event level vs. derived minimum |
| 6 Discussion | discussion (2/21): sober assessment for real deployment, full-dataset outlook |

## Stage 7 – Extras (only if energy remains)

- ☐ Cross-species test: train on one species, test on the other
- ☐ Small temporal model over per-frame features (1D conv / GRU over ~10 frames) instead of the hand-tuned rule
- ☐ Confident-error review (top ~100 wrong predictions → label cleaning → retrain)
- ☐ Prepare the pipeline for the full dataset (batch run over a whole drive, resumable)

## Cut lines (drop in this order if time runs short)

1. Stage 7 extras
2. Seeds for mean ± std → single run + stated uncertainty sources
3. Learning curve
4. `not_visible` class → restrict evaluation to stretches with a visible face, and say so
5. Fourth architecture (keep exactly 3)
6. Event-level evaluation reduced to blink recall/precision only (no timing analysis)

Never cut: test split by video, confusion matrices train/test, ≥ 3 architectures, derived minimum performance, honest discussion.

## Compute

- Mac (Apple Silicon, `mps`): development, extraction on the sample, training on crops.
- Home server: storage and batch extraction for the full dataset (later).
- BFH MLMP: only if training gets slow, only crops, only with the researchers' OK. Book a GPU slot via the MLMP calendar early.

## Open points

- Researchers: tolerance/error costs; may crops go to BFH servers?
- Number of individuals per species in the sample
- GitHub: private or public?
