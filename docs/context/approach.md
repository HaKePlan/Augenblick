# Technical approach (agreed so far)

> **Note (15.12.2026):** written when the data were thought to be gorillas. The species are **orangutans and chimpanzees**; examples like `Adira_…` are from the old gorilla screenshot. The approach itself still holds. Model: fine-tuned **pretrained** CNN in PyTorch (not from scratch).

This was worked out in a chat before the project folder existed. Treat it as the starting point, not as fixed. Challenge it if the data says otherwise.

## Core idea: eye-state classifier + temporal rule

A single frame cannot show a blink: a frame from mid-blink looks exactly like a frame of an eye that is simply closed. Blink vs. eyes-closed differs only in **duration**. So the problem is split in two:

1. **Image classifier, per frame:** eye `open` vs. `closed`. Possibly a third class `not_visible` (face turned away, occluded, blurry).
2. **Temporal post-processing:** run the classifier over every frame → probability curve → smooth → threshold → find runs of "closed" frames:
   - short run (roughly 2–8 frames at 30 fps, about 100–300 ms) → **blink**
   - longer run → **eyes closed**
   - the cutoff is tuned on annotated data
3. **Output** a table in BORIS-like format (start, stop, type), which can be compared directly against the human annotations at event level. This is a good evaluation chapter.

Why not a video model (3D CNN, clip classifier): heavier, needs more data, harder to label, and for exact timestamps you'd still need a sliding window plus stitching. Optional extension if time allows: a small temporal model (1D conv / LSTM over per-frame CNN features of about 10 neighbouring frames) that learns the blink shape instead of a hand-tuned rule.

## Building the image dataset from the annotations

Timestamps are absolute seconds from video start. Frame index = `round(t * fps)`. The values (9.667, 12.067, 13.333 …) suggest 30 fps; verify per video.

**Closed frames**
- Blinks are POINT events (start = stop, duration NA) → one timestamp = one frame. A real blink spans roughly 3–9 frames, but the annotation doesn't say which neighbours are closed.
  - Take the marked frame. Probably also ±1 frame. Check a sample visually before trusting ±1.
  - Do not use frames further away (half-open / opening).
- Eyes-closed periods are STATE events with start and stop → every frame in between is closed.
  - Long events (up to about 800 frames) would dominate → take **every ~5th frame, capped at ~20–30 per event**.
  - Skip the first and last ~2 frames of each event (eye still closing/opening).

**Open frames**
- Not purely random: a random frame might hit an unannotated half-blink or a frame where the face isn't visible.
- Take frames from the gaps between eye events, with a **buffer of about 0.5 s (15 frames)** around every event.
- Prefer frames **0.5–3 s away from an eye event**: if the annotator could see a blink there, the face was most likely visible nearby. This cheaply avoids most "face not visible" frames.
- Sample sparsely (a few per gap / one every 15–30 frames). Neighbouring frames are near-identical.
- Balance classes: at most about 2:1 open:closed.

**Output layout** (matches the course's folder-per-class "Baumstruktur"):
```
dataset/
  closed/  Adira_2023.10.23_V1_C1_f00290.jpg ...
  open/    Adira_2023.10.23_V1_C1_f00150.jpg ...
```
Video name and frame number go in the filename so splits by individual/video are possible and every image can be traced back.

**Quality check (not re-watching videos)**
- Generate contact sheets (e.g. 50 thumbnails per page) per class and skim a few pages.
- Optional later: train a first model, then look only at the top ~100 most confident errors. These are usually bad labels or bad frames; clean and retrain.

## Face / eye crop

Eyes are a tiny part of a full frame. Cropping helps a lot. Options from simple to complex: fixed rough crop per video → an off-the-shelf animal/primate face detector → a small detector trained on a few hand-labelled boxes. In the course, this step replaces the HSV "Objektextraktion". The report must show and explain why HSV extraction doesn't work for this data (grading criterion), e.g. one example with failed thresholds.

## Observations from the BORIS export

- The `Behavior` column also contains unrelated behaviours ("Solitary Positive Behaviour" etc.). Keep only rows where the behaviour is `Eyes`.
- Behaviour codes: `0,1` = blink (POINT), `0,2` = eyes closed (STATE). Decimal commas (European Excel locale): parse carefully in pandas.
- **Suspicious:** Adira rows 21–31 contain 11 "blinks" within 0.7 s (one every 2 frames, 37.133 → 37.8 s). It's either fluttering, or the annotator marked every closed frame. Check these in the video before treating them as separate blinks.
- One sheet per individual in the Excel file.

## Splits and evaluation

- Split by **video**, stratified by species (e.g. ~2 test videos per species), or by individual once the full dataset allows it. Never random frames.
- Put the test set aside early; don't touch it while tuning.
- Class imbalance: open frames vastly outnumber closed.
- Frame level: confusion matrix (train and test separately), precision/recall per class, PR curve.
- Event level (blinks): detected vs. annotated blinks with a time tolerance → blink precision/recall.
