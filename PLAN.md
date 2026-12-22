# PLAN: Augenblick (great-ape blink detection)

No dates: stages in priority order. A **rough complete version** (stages 1–6) comes first; later work improves it rather than being required for it. Hard limit: Moodle upload 31.12.2026, 23:59.

Legend: ☐ open · ◐ in progress · ☑ done · ⏸ waiting on someone else

## Stage 0 – Setup (no data needed)

- ☑ Plan discussed; `CLAUDE.md` and `docs/context/` updated (species, data situation, decisions)
- ☑ Repo skeleton, `.gitignore`, venv, LaTeX report skeleton
- ☑ GitHub repo: public, remote `origin` = https://github.com/HaKePlan/Augenblick.git; README rewritten for it. Report figures with frames from the research videos may be in git (decided 18.12.); videos, crops, weights and demo videos never
- ☑ ffmpeg: not installed system-wide; the pip package `imageio-ffmpeg` bundles one (used by the demo re-encode, usable for the video check)
- ☑ BORIS loader against the documented format (`src/data/boris.py`; summary: `annotation_summary()`). Adjust when the real file arrives
- ☑ Event evaluation (`src/evaluation/events.py`): one-to-one matching within ± tolerance (default 0.1 s, placeholder), recall, precision, F1, signed timing error; tested with synthetic data
- ☑ Search for existing pretrained primate face detectors → PrimateFace (stage 2)
- ⏸ Researchers' answer: acceptable timing tolerance and error rates, cost of missed vs. false blinks

## Stage 1 – Data in (needs sample videos)

First findings (17.12., see `docs/context/annotation-format.md`): 25 fps, 1080p; ethogram `0.2` = not visible (not closed!); only 4 of 10 videos annotated; export covers 432 observations. One blink checked by eye: lid closed from frame −1 to ≥ +3 around the marked frame.

- ☑ Code fixed to the real ethogram (`0.2` = `not_visible`, `0.3` = `eyes_closed`, 25 fps) and video ↔ observation matching via the `.boris` file (`src/data/boris_project.py`)
- ☑ Orangutans added (17.12.): own export + `.boris` (193 observations, Bagus + Maja, 867 blinks). Both species load together via `load_annotations(SOURCES)`, each video carries its species; observation ids must be unique across sources
- ⏸ Ask researchers: the videos for the other observations

- ☑ Data lives in `data/raw/videos/` and `data/raw/annotations/` (gitignored); a notebook can point elsewhere explicitly
- ☐ **On arrival of the full data:** check every video against the export before extraction: fps (expect 25, check for variable frame rate), resolution, frame count vs. BORIS media duration (time → frame alignment). A function in `src/data/` + a cell in `01_data.ipynb`
- ☐ **On arrival of the full data:** `boris_project.find_videos` only looks at the top folder (`iterdir`); make it recursive (the drive probably has per-animal folders) and warn on duplicate file names
- ☑ Load BORIS export; match `Observation id` ↔ video file names; report mismatches
- ☐ Statistics: blinks per video and species, eyes-closed durations, gaps between blinks
- ☐ Look at labelled blink frames: is the marked frame really closed? Systematic key-press delay (offset)? Bursts of many "blinks" within < 1 s?
- ☑ **Test split fixed** (`make_split()` in `01_data.ipynb`, writes `data/splits.json`): by recording session (animal + date, 67 sessions), per animal balanced on blinks. Result: train 42 sessions / 368 blinks, val 15 / 107, test 10 / 98; every animal in every split. None of the 4 sample videos is in test. Re-running may only add; changes need `force=True`. **Extended with the orangutans** (chimp assignments unchanged): now 85 sessions, train 54 / 922 blinks, val 17 / 281, test 14 / 237. One orangutan sample video (`Bagus_MobaliH1-12`) is in **test**: its crops exist but must not be looked at
- ☐ Extra experiment later: hold out one whole animal

## Stage 2 – Image dataset

PrimateFace feasibility test (17.12., 357 frames from the 4 annotated videos; scripts and images in `/tmp/blink-inspect/`):
- Face detector (RF-DETR): face found in **100 %** of visible and blink frames (median score 0.84, face ≈ 226 px wide); also "finds" a face in 68 % of not-visible frames, but with lower score (0.48).
- 68 landmarks: eye outlines sit correctly on the eyes in visible frames → **eye crop from landmarks works**. In not-visible frames the crops are garbage → train a `not_visible` class on them.
- Eye aspect ratio from landmarks does **not** follow the blink (0.31 → 0.29 at the blink frame): the landmark model doesn't model lid closure. No training-free baseline → our own classifier is needed (good argument for the report).
- Speed: 5 frames/s on the Mac GPU (detector + landmarks) → whole-video inference over all frames takes hours; fine for training data; for full videos solved by running it on every 5th frame only (stage 4).
- Environment: works on Python 3.12 with `mmcv-lite<2.2`, `mmdet`/`mmpose` without deps, `setuptools<81`; not on 3.14 (`xtcocotools` won't build). Now the project venv (`./setup_env.sh`).


- ☑ Frame extraction + crops (`run_extraction()` in `01_data.ipynb`): frame list (`src/data/frames.py`: closed = blink ±1, transition = ±2/±3 for inspection only, open ≥ 0.5 s from blinks, not_visible from `0.2` periods; ≈ 9,100 frames planned for the full export) → PrimateFace → eye crop (384×128, both eyes) + face crop (256²) per frame, resumable per video. Sample run: 96 frames from 4 videos in 18 s; face found on all open/closed/transition frames, on 12 of 22 not-visible frames
- ☑ Orangutan sample (6 videos, 382 frames): face found on 195 of 208 open/closed frames. Eye boxes sit right on clear frames, and open vs. closed is visible by eye (Bagus f150 vs. f257). But the setting is harder than for the chimps: **wire mesh in front of the face** (bars cross the eyes), reflections on the glass (the green stimulus screen sometimes covers the face, e.g. MajaNew_TestMobali18, where 12 of 30 closed frames have no face), darker faces (Maja). Bad crops come with low `eye_confidence`: ≥ 0.5 keeps 158 of 195 orangutan crops (chimps: 46 of 46) → use `min_eye_confidence` ≈ 0.5 in training and compare against 0
- ◐ Compare per species in evaluation (orangutans expected worse): code done (`metrics_by_species()`), run on the final model open; possibly one experiment trained on chimps only
- ⏸ Some `not_visible` frames show a normal face with open eyes (e.g. Lazima_TestMobali10 f43). Ask researchers what exactly `0.2` means (head turned? gaze away from screen? eyes not judgeable?)
- ☑ Face/eye crop: PrimateFace (test above); eye region = eye landmarks + margin; built into extraction and inference
- ☑ Show why HSV object extraction fails (`05_report_figures.ipynb`, `src/data/hsv_extraction.py`, same steps and parameters as the lecturer's notebook): chimp: "dark" (V<70) mostly picks the dark door frame; the animal comes out as one body blob, no eyes. Orangutan: after blanking the black side bars (fc=0.13), the wire mesh cuts the animal into 7–18 regions; the largest is never the face, and saturation picks the green stimulus reflection. Figures `report/figures/hsv_*.jpg`; pipeline figures (frame → face → eye crop) `pipeline_*.jpg`
- ◐ Contact sheets per class: report figures done (`contact_eyes.jpg`, `contact_faces.jpg`, train crops); still to do on the full data: skim and fix obvious label problems
- ☑ Third class `not_visible` (from `0.2` periods): decided and built (3-class head)

## Stage 3 – Frame classifier (graded core)

- ☑ Training code ready (`train()` in `02_training.ipynb`, `src/model/`): timm backbone with ImageNet weights + new 3-class head (open / closed / not_visible), eye or face crops, augmentation (flip, small affine, brightness/contrast), inverse-frequency class weights, best epoch by **val macro-F1**, run outputs in `outputs/` + one row in `experiments/log.csv`. Smoke test on the 4 sample videos runs on `mps` (numbers meaningless with 19 training images)
- ☐ Baseline: one small pretrained network fine-tuned on the full data (`mobilenetv3_small_100`, eye crops)
- ☐ Architecture comparison, one change at a time, ≥ 3 topologies (same crops, split, augmentation, evaluation; only the network/mode changes):

  | Run | Network | Pretraining | Mode | `img_size` (h × w) |
  |---|---|---|---|---|
  | 1 | MobileNetV3-Small (`mobilenetv3_small_100`) | ImageNet | full fine-tune (baseline) | 96 × 288 |
  | 2 | ResNet-18 | ImageNet | full fine-tune | 96 × 288 |
  | 3 | EfficientNet-B0 | ImageNet | full fine-tune | 96 × 288 |
  | 4 | MobileNetV3-Small | ImageNet | **frozen** backbone, only the head trains | 96 × 288 |
  | 5 | DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`) | self-supervised, 142 M unlabelled images | **frozen** backbone, only the head trains | 126 × 378 |

  - Why DINOv2 (decided 18.12.): different family (Vision Transformer vs. CNN) and pretraining (self-supervised); frozen features are known to work with few labels (≈ 1,200 training blinks). Expectation only: the validation numbers decide.
  - Learning rate per mode (decided 18.12.): fine-tuned runs (1–3) use the best value of the baseline sweep (1e-4 / 3e-4 / 1e-3); frozen runs (4, 5) use the best value of their own sweep on run 4 (3e-4 / 1e-3 / 3e-3), because a head trained alone usually needs a higher rate. Otherwise the frozen runs would inherit a rate tuned for fine-tuning and look worse than they are. `02_training.ipynb` §4 and §5.
  - Run 4 is the control: it separates "frozen vs. fine-tuned" (1 vs. 4) from "DINOv2 vs. ImageNet CNN" (4 vs. 5). Run 5 changes three things against the baseline; say so in the report.
  - DINOv2 input: 14-px patches → `img_size` must be a multiple of 14; 126 × 378 ≈ the stored 128 × 384 crop (96 × 288 would give only 7 × 21 patches for a thin lid edge). Crops and frame selection stay unchanged; only the resize differs.
  - ☑ Code (18.12.): `build_model()` passes `img_size` to timm for ViTs (checks the 14-px multiple); frozen ViT trains only `head.*` (tested); the five runs are in `02_training.ipynb` §5. Smoke run of all five works on `mps`, DINOv2 weights downloaded once (88 MB).
  - If DINOv2 wins: time it per frame in `04_blinks` (ViT-S is slower than MobileNet; PrimateFace is probably still the bottleneck).
  - ConvNeXt-Tiny dropped from the default set (DINOv2 replaces it as "larger / different family"); add it back only if time remains.
  - Report: one paragraph on self-supervised pretraining, ViT vs. CNN, frozen vs. fine-tune.
- ☐ Mean ± std over a few seeds if training is cheap enough
- ☐ Rudimentary learning curve (e.g. 25 % / 50 % / 100 % of training videos)
- ☐ Every run logged in `experiments/log.csv`

## Stage 4 – Video → blink timestamps (the real result)

All in `04_blinks.ipynb` (one split at a time, `val` until the end).

- ☑ Classifier over every frame (`run_inference()`, `src/model/infer.py`): PrimateFace on every 5th frame (`InferConfig.stride`), box reused in between; crops cut exactly as in training (incl. JPEG round trip). Per-frame p(open/closed/not_visible) cached in `outputs/scores/<run>/<video>.json`, resumable
- ☑ Probabilities → events (`detect_events()`, `src/evaluation/blinks.py`, `BlinkConfig`): usable frames (face, not classified not_visible) → optional smoothing → threshold → closed runs (small gaps merged) → 1–8 frames = blink, longer = eyes closed. A blink needs a usable open frame on both sides (otherwise it may be the cut-off end of a longer closure). In the evaluation, blinks inside annotated "not visible" periods count neither way (`outside_not_visible()`)
- ☑ CSV per video (video, subject, type, start, stop) in `outputs/blinks/<run>/`; timeline plot per video
- ☑ Event-level evaluation against BORIS (`evaluation_summary()`): precision, recall, F1, timing error per video and in total
- ☐ With a real model: check on one video that the reused boxes (stride 5) still fit; tune `BlinkConfig` on val (threshold, smoothing, timestamp start vs. middle)
- ☐ Results per species; blink rate per video
- ☐ Test split once, at the end

### Stage 4b – Demo video for the researchers (decided 18.12.)

Goal: the researchers don't follow the architecture or the code. A video where they *see* the lid close, the p(closed) curve jump and the detected blink line up with their own BORIS mark makes the tool understandable and trustworthy ("proof" instead of black magic). Also usable as a figure source and for the final presentation.

Layout per output frame (drawn with **OpenCV**, not matplotlib: per-frame matplotlib takes hours):
- **Left, large:** original video frame (downscaled, e.g. 1280×720) with face box (blue) and eye box (yellow); time `t = 12.48 s` and frame number.
- **Right, top:** the eye crop enlarged (≈ ×3), titled "what the model sees".
- **Right, below:** three horizontal bars p(open), p(closed), p(not_visible) for the current frame.
- **Bottom strip:** p(closed) over a window of ±4 s that scrolls with the video; vertical "now" cursor in the middle; threshold as dashed line; grey background = no usable face; orange background = BORIS "not visible" (`0.2`). Two tick rows under the curve: **BORIS blinks** and **model blinks**.
- **Event label**, shown for ≈ 0.5 s around each blink: green "BLINK – found" (matched), orange "BLINK – missed" (BORIS only), red "false alarm" (model only). Matching = the same one-to-one matching as the event evaluation (`evaluate_events()`, same tolerance).
- Small legend/caption in plain words (no ML jargon): what the curve, the ticks and the colours mean.

Two outputs per video:
1. **Full video**, real speed, overlay on every frame: shows it runs on a whole recording, not on picked frames.
2. **Highlight reel**, ¼ speed (configurable): ≈ 1 s around each of N found blinks (e.g. 10) plus **all** misses and false alarms, each clip with a title card ("found 3/10", "missed 1/4", …). Blinks last 100–300 ms and are hard to see at real speed. Errors are shown deliberately: honest about where it fails (mesh, looking down, reflections) builds trust.

Implementation (follows the code conventions):
- ☑ `DemoConfig` (frozen, in `src/shared/config.py`): `window_s=4.0`, `slowmo_factor=0.25`, `n_found_clips=10`, `clip_pad_s=0.5`, `label_s=0.5`, `title_s=1.5`, `out_width=1920`. Built 18.12. without `crop_zoom` (the eye crop is shown at a fixed 600 × 200, ≈ ×3 of how it appears in the frame) and without `codec` (fixed, see below). `DEMO_DIR = ROOT / "outputs" / "demo"` (gitignored).
- ☑ `infer.py` / `VideoScores`: also store the **face box and eye box** per frame (or per detection frame + stride). Today only probabilities are saved, so the demo can't draw boxes. Needs a re-run of inference on the scored videos (sample only now, cheap).
- ☑ `src/evaluation/demo.py`: `render_demo(video_path, scores, annotations, detected, blink_config, eval_config, demo_config, out_path)` and `render_highlights(...)`. Reads the cached scores; does **not** run PrimateFace or the classifier again; only re-reads the video for the images. Resumable: skip existing output unless `force=True`.
- ☑ `notebooks/06_demo.ipynb`: configuration cell (model run, video ids, `DemoConfig`), calls the two functions, shows one still frame inline as a preview.
- ☑ H.264 output so QuickTime/Keynote/PowerPoint play it: OpenCV writes a temporary file (`avc1`, `mp4v` as fallback), then the ffmpeg bundled in the pip package `imageio-ffmpeg` re-encodes it (libx264, `DemoConfig.crf=23`). Needed because OpenCV's encoder ignores quality settings: ≈ 200 MB per minute of 1080p (first smoke run: 2 GB for 5 videos). No Homebrew needed; works on the home server too.
- ☑ Tests: layout helpers (time → x position in the strip, label colour from match status) and one tiny synthetic video end to end.

Rules for what is shown to the researchers:
- Only with a model trained on the full data; with smoke models the demo is only for building/checking the tool.
- **Never a training video** (the model has seen those frames → looks better than the truth). Validation video before the final evaluation; test video only after the test split has been evaluated once.
- The researchers' own data, shown to them: no data-protection issue. Do not put the videos anywhere online.

## Stage 5 – Evaluation for the report

All in `03_evaluation.ipynb` (`predict_crops()` in `src/model/predict.py`, `src/evaluation/frame_eval.py`), built along the lecturer's evaluation notebook; tested on the smoke models (meaningless numbers).

- ☑ Code: confusion matrices train / val (/ test) side by side, precision/recall/F1 per class, per species, most confident errors as an image gallery, one-vs-rest PR + ROC curves, calibration with Wilson intervals, mean p(closed) by frame offset from the blink (half-closed frames ±2/±3 never trained)
- ☐ Run on the final model; test split once (`EVALUATE_TEST = True`)
- ☐ Example images per class (variation within class) for the report (`contact_sheet()` exists)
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
- ☐ Single `run_pipeline.py` at the repo root for long unattended runs on the home server (all steps are already resumable)

## Cut lines (drop in this order if time runs short)

1. Stage 7 extras
2. Demo video (4b): keep only the highlight reel, drop the full-length version
3. Seeds for mean ± std → single run + stated uncertainty sources
4. Learning curve
5. `not_visible` class → restrict evaluation to stretches with a visible face, and say so
6. Architecture runs beyond 3: drop run 3 (EfficientNet-B0) first, then run 4 (frozen MobileNet); keep 1, 2, 5
7. Event-level evaluation reduced to blink recall/precision only (no timing analysis)

Never cut: test split by video, confusion matrices train/test, ≥ 3 architectures, derived minimum performance, honest discussion.

## Compute

- Mac (Apple Silicon, `mps`): development, extraction on the sample, training on crops.
- Home server: storage and batch extraction for the full dataset (later).
- BFH MLMP: only if training gets slow, only crops, only with the researchers' OK. Book a GPU slot via the MLMP calendar early.

## Open points

- Researchers: tolerance/error costs; meaning of `0.2`; may crops go to BFH servers?

## On arrival of the full data (checklist)

State 19.12.: all code is built and smoke-tested on the sample; nothing else is waiting on code.

1. ☑ Copied 22.12. to `data/raw/` (all 795 videos flat in `videos/`, 37.5 GB; SHA-256 of every file checked against the drive). `VIDEOS = VIDEO_DIR` stays as it is
   - Chimps 432 videos / 573 blinks, orangutans 193 / 867, **gorillas 170 / 487 (new; Makala, Mobali)**; chimp and orangutan annotations are unchanged from the sample
   - ☑ `Obuasi_MakalaH2-4_27.01.21_Cam(Ponima).mp4` shows **Obuasi** (confirmed 22.12.), so it belongs to observation `Obuasi_MakalaH2-4`. Its file name differs from the one in the `.boris` project, so it is mapped by `VIDEO_ALIASES` in `src/shared/config.py`; all 625 chimp and orangutan videos now match
   - ☑ Gorillas (decided 22.12.): not used for training; final test on an unseen species. ☐ Still needs `gorilla` in `AnnotationSource.species` / `Species`
2. ☑ Video check done as a one-off, read-only script on 22.12. (not in `src/`): all 795 videos open, all 25.0 fps and 1920×1080 by container metadata, durations equal the `.boris` media lengths, all time offsets 0; 458,431 frames ≈ 5.1 h. 794 of 795 matched an observation directly; the Obuasi file above needed the alias. Recursive `find_videos` is not needed (the folder is flat)
3. Extend the split (only grows) and run extraction (resumable); skim the contact sheets, fix obvious label problems
4. ☑ `SMOKE = False` in all notebooks
5. `02_training`: baseline and frozen LR sweeps (best values are picked automatically); the five architecture runs; pick the model on val
6. `03_evaluation` on val; `04_blinks` on val: check stride-5 boxes, tune `BlinkConfig`
7. `06_demo` on one or two val videos for the researchers
8. Test split once (`EVALUATE_TEST = True`, `04_blinks` with `SPLIT = "test"`), then write the results into the report
