# Augenblick: BFH DSCI semester project on great-ape blink detection

**Project name: Augenblick** (chosen 18.12.): German for "moment", literally "eye-glance"; the existentialist *Augenblick* (Kierkegaard, Nietzsche, Heidegger). It fits both halves of the task: is the eye closed, and *when*.

Semester project (Semesterarbeit) for the module **DSCI – Data Science** (MSc Wirtschaftsinformatik, BFH, HS26, Monday class, lecturer Dr. Beat Tödtli).
Student: Severin Clauss.

**Deadline: Thursday 31 December 2026, 23:59** (report upload on Moodle).
The report counts for 50 % of the module grade. Target length is about 15 pages, **in English, written in LaTeX** (`report/`).

## The idea in one paragraph

Researchers of the University of Neuchâtel study blinking in **orangutans and chimpanzees** at Zoo Basel. They annotate videos by hand in BORIS (see `docs/context/annotation-format.md`). We train an image classifier that decides, per video frame, whether the ape's eye is **open or closed**. Running it over every frame gives a "closed" time series; short closed runs (about 100–300 ms) are blinks, longer ones are eyes closed. The output is a list of **blink timestamps** per video, compared against the human annotations.

**The working result matters more than the grade**, to both the student and the lecturer. The aim is a tool the researchers can actually use. Rough edges are fine: this is a semester project, not a thesis.

## Data situation (as of 22.12.2026)

- **Full data is here** (copied and checksum-verified 22.12.): 795 videos, 37.5 GB, flat in `data/raw/videos/`: 432 chimp, 193 orangutan and 170 **gorilla** (Makala, Mobali; 487 blinks, same codes, not yet supported in `src/`; decided: not used for training, kept as a final test on an unseen species). One chimp file (`Obuasi_MakalaH2-4_…(Ponima).mp4`) has a different file name than in its annotation; it shows Obuasi (confirmed) and is matched via `VIDEO_ALIASES` in `src/shared/config.py`. The source drive is read-only for us: never write to it. The bullets below describe the earlier sample.
- **First sample received** (now in `data/raw/`, 895 MB): 10 videos, the chimpanzee export + `.boris` project, and the orangutan export + `.boris` project. Chimps: 432 observations, 5 animals (Kume, Lazima, Obaye, Obuasi, Ponima), 573 blinks; 4 of the videos are annotated chimps. **Orangutans:** 193 observations, 2 animals (Bagus, Maja), 867 blinks, same ethogram; the 6 `Bagus_…`/`MajaNew_…` sample videos belong to them. The full set is expected around 21.12.; on arrival, follow the checklist at the end of `PLAN.md` (two small fixes first: recursive video search, video ↔ export check). Details: `docs/context/annotation-format.md`.
- **The real ethogram differs from the old assumption:** `0.1` = blink, **`0.2` = eyes NOT VISIBLE** (not "eyes closed"), `0.3` = eyes closed (unused), `0.4` = stimulus on. 25 fps, 1920×1080.
- Both species are loaded together: one `AnnotationSource` (export + `.boris` + species) per species in `01_data.ipynb`. Orangutans sit behind wire mesh + glass (bars across the eyes, stimulus reflections), so their crops are harder than the chimps'.
- Setup: the chimp drinks from a juice tube behind glass while watching a stimulus; face mostly frontal, both eyes ≈ 300 px wide at full resolution. The pale eyelid contrasts with the dark eye, so closed eyes are visible. Hard case: looking down vs. eyes closed.
- **Full dataset later:** handed over physically (drive), very large. It is **not sent over the internet**. Everything must therefore run where the data is (Mac or a server in the student's home network) and be scripted per video so it scales.
- Video file names should match the BORIS `Observation id`.
- Faces are usually frontal and centred, but small or turned-away faces occur.
- Videos are **fully annotated**: a frame without a blink annotation really has no visible blink.
- Only behaviour code **`0.1` (blink)** is the target. The researchers relate blink timing to social events (stimulus `0.4`), so **timing accuracy matters**. Code `0.2` (eyes not visible) labels frames where the classifier's answer is meaningless: use it for a `not_visible` class and to exclude those stretches.
- The student has asked the researchers what accuracy and timing tolerance they would accept. The use-case section (`docs/use-case.md`, then report chapter) waits for their answer.

## Decisions

- **Pretrained models, fine-tuned.** From scratch has practically no chance (lecturer). The architecture comparison uses pretrained backbones of different size/type; this also covers the "change the topology" grading requirement.
- **Notebooks are the main interface** (decided 17.12.): settings explicit in the notebook, no CLI in `src/`.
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
- `notebooks/`: **the way the pipeline is run** (`01_data`, `02_training`, `03_evaluation` frame level, `04_blinks` whole videos → blinks, `05_report_figures` → `report/figures/` (JPEG, in git); `06_demo` demo videos for the researchers, H.264 via the ffmpeg bundled in `imageio-ffmpeg`). Thin drivers over `src/`; each has one configuration cell where every setting is written out.
- `src/`: all pipeline code (no CLI). `tests/`: pytest.
- `data/raw/videos/`, `data/raw/annotations/`: the research videos, BORIS exports and `.boris` projects (gitignored). Everything derived (split, frame list, crops) also lives under `data/`.
- `experiments/log.csv`: one row per training run (config + metrics).

## Code conventions (taken over from the FALCON project, `../bfh-falcon`)

- **All logic lives under `src/`; the notebooks run it.** Notebooks are thin drivers: configuration, calls into `src/`, printing and plotting. Never put real logic in a notebook cell; if a notebook needs something non-trivial, add a function to `src/`.
- **No CLI in `src/`.** No `argparse`, no `if __name__ == "__main__"`. Each pipeline step is a plain function (`make_split`, `run_extraction`, `train`, …) that the notebooks call. If a script is needed later (long runs on a server), it is a single `run_pipeline.py` at the repo root that mirrors the notebooks; `src/` stays free of it.
- **Dependency DAG:** `shared ← data ← model ← evaluation`. Lower layers never import from higher ones.
- **Absolute imports from the repo root** (`from src.shared import config`). Each package's `__init__.py` is its public API with an explicit `__all__`. No `sys.path` hacks in `src/` (the notebooks' setup cell puts the repo root on the path).
- **Pydantic v2 is mandatory.**
  - Config classes (`LabelConfig`, `SplitConfig`, `FrameConfig`, `CropConfig`, `TrainConfig`, `EvalConfig`) are frozen `pydantic.BaseModel`s with documented defaults. **They are created explicitly in the notebook's configuration cell, with every field written out.** No environment variables. Use `model_copy(update={...})` for variants (e.g. one experiment = one changed field).
  - Any structured data crossing a function boundary is a frozen `pydantic.BaseModel` in `src/shared/schemas.py` (single source of truth). No bare `dict` for structured data.
  - `Annotated` + `Field(...)` for domain constraints. Serialise with `.model_dump_json(indent=2)`. Never `vars()` on a model.
- **Paths only from `src/shared/config.py`** (`VIDEO_DIR`, `ANNOTATION_DIR`, `CROPS_DIR`, `MODEL_DIR`, …). `ROOT` is anchored on a marker file (`pytest.ini`). Functions take paths as parameters with these as defaults, so a notebook can point elsewhere (e.g. an external drive) explicitly.
- **Deterministic splits and sampling:** order by salted SHA-256 hash (of the session, of the frame), not `random`. Training seeds are explicit and logged.
- **Overwrite protection and resumability:** the split and the frame manifest may only grow; changing existing entries needs `force=True`. Crop extraction is checkpointed per video and skips finished videos.
- Clear names and docstrings. Tests with `python -m pytest`.

## Working rules

- Prefer simple, explainable steps. The lecturer warns against overdoing it.
- **Split by video (or individual), never by random frames.** Neighbouring frames are near-duplicates → leakage. The test videos are fixed before looking at results and never used for tuning.
- Change **one thing at a time** in experiments and log every run.
- Never report the loss as a metric.
- **No data in git:** videos, frames, crops, BORIS exports, model weights, demo videos all stay out. Report figures made from video frames (`report/figures/`) are allowed.
- **Commit messages:** Conventional Commits (`feat(scope): …`, `fix: …`, `docs: …`), never a `Co-Authored-By` or other AI attribution line.
- **All pipeline code is built and smoke-tested** (`SMOKE = True` in every notebook, outputs under `outputs/smoke/`). Smoke numbers are meaningless.
