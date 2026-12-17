# BFH DSCI semester project: great-ape blink detection

Semester project (Semesterarbeit) for the module **DSCI – Data Science** (MSc Wirtschaftsinformatik, BFH, HS26, Monday class, lecturer Dr. Beat Tödtli).
Student: Severin Clauss.

**Deadline: Thursday 31 December 2026, 23:59** (report upload on Moodle).
The report counts for 50 % of the module grade. Target length is about 15 pages, **in English, written in LaTeX** (`report/`).

## The idea in one paragraph

Researchers of the University of Neuchâtel study blinking in **orangutans and chimpanzees** at Zoo Basel. They annotate videos by hand in BORIS (see `docs/context/annotation-format.md`). We train an image classifier that decides, per video frame, whether the ape's eye is **open or closed**. Running it over every frame gives a "closed" time series; short closed runs (about 100–300 ms) are blinks, longer ones are eyes closed. The output is a list of **blink timestamps** per video, compared against the human annotations.

**The working result matters more than the grade**, to both the student and the lecturer. The aim is a tool the researchers can actually use. Rough edges are fine: this is a semester project, not a thesis.

## Data situation (as of 17.12.2026)

- **First sample received** (`~/Downloads/transfer-01a27bb6`, 895 MB): 10 chimpanzee videos + `Blinks_Tests_Chimpanzees_DataExport.xlsx` + the `.boris` project. Only **4 videos** (3× Lazima, 1× Obaye) have annotations in the export; the 3 `Bagus_…` and 3 `MajaNew_…` videos do not. The export covers 432 observations (5 chimps, 573 blinks) whose videos we mostly don't have yet. Details: `docs/context/annotation-format.md`.
- **The real ethogram differs from the old assumption:** `0.1` = blink, **`0.2` = eyes NOT VISIBLE** (not "eyes closed"), `0.3` = eyes closed (unused), `0.4` = stimulus on. 25 fps, 1920×1080.
- Setup: the chimp drinks from a juice tube behind glass while watching a stimulus; face mostly frontal, both eyes ≈ 300 px wide at full resolution. The pale eyelid contrasts with the dark eye, so closed eyes are visible. Hard case: looking down vs. eyes closed.
- **Full dataset later:** handed over physically (drive), very large. It is **not sent over the internet**. Everything must therefore run where the data is (Mac or a server in the student's home network) and be scripted per video so it scales.
- Video file names should match the BORIS `Observation id`.
- Faces are usually frontal and centred, but small or turned-away faces occur.
- Videos are **fully annotated**: a frame without a blink annotation really has no visible blink.
- Only behaviour code **`0.1` (blink)** is the target. The researchers relate blink timing to social events (stimulus `0.4`), so **timing accuracy matters**. Code `0.2` (eyes not visible) labels frames where the classifier's answer is meaningless: use it for a `not_visible` class and to exclude those stretches.
- The student has asked the researchers what accuracy and timing tolerance they would accept. The use-case section (`docs/use-case.md`, then report chapter) waits for their answer.

## Decisions

- **Pretrained models, fine-tuned.** From scratch has practically no chance (lecturer). The architecture comparison uses pretrained backbones of different size/type; this also covers the "change the topology" grading requirement.
- **PyTorch** (+ `timm`/`torchvision`), Python **3.12** in a **venv** (`.venv/`), built by `./setup_env.sh` (uses `uv`). Not 3.14: the MMPose stack doesn't build there.
- **Face/eye crop with [PrimateFace](https://github.com/KordingLab/PrimateFace)** (RF-DETR face detector + 68 landmarks, runs locally). Tested 17.12.: finds 100 % of visible faces, eye landmarks sit correctly, but the landmarks do *not* follow lid closure → our own classifier is needed. Details in `PLAN.md` stage 2.
- **No day-by-day schedule.** Work follows the priority order in `PLAN.md`.
- The full A–H use-case check is skipped. Only the quantitative part is written: error costs → minimum blink recall/precision/timing tolerance.
- Kaggle is not used for the real data. BFH MLMP only for crops, and only if the researchers allow it.

## Where things are

- `PLAN.md`: stages, priorities, cut lines. Keep it up to date.
- `docs/course/`: original course files (PDF/HTML/DOCX). `docs/course-text/`: plain-text versions. **Read these instead of the PDFs.** Both are local only (gitignored: lecturer's copyright, public repo).
- `docs/context/approach.md`: technical approach (labels, sampling, pitfalls)
- `docs/context/grading.md`: grading grid and the lecturer's do's and don'ts
- `docs/context/infra.md`: compute options
- `docs/context/annotation-format.md`: the BORIS export format
- `docs/course/notebooks/`: the lecturer's Kaggle notebooks (local only, like the rest of `docs/course/`). Build on them where it fits:
  - `giraffenpuzzle-evaluation.ipynb`: **most reusable.** Confusion matrix, train vs. test, most-confused images, PR/ROC curves, calibration with Wilson intervals, feature maps. Matches the grading grid closely; reuse its evaluation logic and plots in `src/`.
  - `giraffenpuzzle-training.ipynb` (and the `-mit-und-ohne-baumstruktur` variant): Keras training. Use its `make_model()` as the "course baseline" architecture in the comparison. Do **not** reuse its random stratified split (we split by individual/video), and question its `RandomRotation(0.5)` augmentation for faces.
  - `giraffenpuzzle-objektextraktion.ipynb`: HSV threshold + morphology extraction. Only needed to show on 1–2 gorilla frames that it fails (grading requirement when skipping extraction). Its helper module comes from the Kaggle dataset `toedtlifhsg/object-extraction`, which is not downloaded.
- `report/`: LaTeX report (memoir layout taken over from the master thesis, `../bfh-math/vorstudie/latex`). Build with `latexmk` inside `report/`.
- `src/`: all pipeline code. `tests/`: pytest. `notebooks/`: thin drivers only.
- `experiments/log.csv`: one row per training run (config + metrics).

## Code conventions (taken over from the FALCON project, `../bfh-falcon`)

- **All logic lives under `src/`.** Notebooks and scripts are thin drivers; never put real logic in a notebook cell.
- **Dependency DAG:** `shared ← data ← model ← evaluation`. Lower layers never import from higher ones.
- **Absolute imports from the repo root** (`from src.shared import config`). Each package's `__init__.py` is its public API with an explicit `__all__`. Run scripts as modules: `python -m src.data.extract`. No `sys.path` hacks.
- **Pydantic v2 is mandatory.**
  - Config classes extend `pydantic_settings.BaseSettings` with `frozen=True`, overridable via `BLINK_*` environment variables. Use `model_copy(update={...})` for variants.
  - Any structured data crossing a function boundary is a frozen `pydantic.BaseModel` in `src/shared/schemas.py` (single source of truth). No bare `dict` for structured data.
  - `Annotated` + `Field(...)` for domain constraints. Serialise with `.model_dump_json(indent=2)`. Never `vars()` on a model.
- **Paths only from `src/shared/config.py`.** `ROOT` is anchored on a marker file (`pytest.ini`), overridable via `BLINK_ROOT`. Video and annotation locations come from env vars (`BLINK_VIDEO_DIR`, `BLINK_ANNOTATION_FILE`, `BLINK_BORIS_PROJECT`) because the data lives outside the repo.
- **Deterministic splits:** assignment by SHA-256 hash of the video id, not `random`. Training seeds are explicit and logged.
- **Overwrite protection:** generated datasets record checksums; re-running without `--force` skips or errors.
- Clear names and docstrings. Tests with `python -m pytest`.

## Working rules

- Prefer simple, explainable steps. The lecturer warns against overdoing it.
- **Split by video (or individual), never by random frames.** Neighbouring frames are near-duplicates → leakage. The test videos are fixed before looking at results and never used for tuning.
- Change **one thing at a time** in experiments and log every run.
- Never report the loss as a metric.
- **No data in git:** videos, frames, crops, BORIS exports, model weights all stay out.
