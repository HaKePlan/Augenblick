# BORIS annotation export format

## Real data (first sample, received 16.12.2026)

Files: `Blinks_Tests_Chimpanzees_DataExport.xlsx` + the BORIS project `Blinks_Tests_Chimpanzees.boris` (JSON).

**Ethogram (from the `.boris` file). It differs from the old gorilla assumption!**

| Code | Type | Category | Meaning | Count in export |
|---|---|---|---|---|
| `0.0` | POINT | Eyes | "Blinks" (defined, unused) | 0 |
| `0.1` | POINT | Eyes | **Blink** (target) | 573 |
| `0.2` | STATE | Eyes | **Eyes not visible** | 1353 |
| `0.3` | STATE | Eyes | Eyes closed (defined, unused) | 0 |
| `0.4` | STATE | Stimuli | Stimulus on | 432 (one per observation) |

- **No eyes-closed periods are annotated.** "Closed" training frames can only come from blinks. `0.2` gives a free label for a `not_visible` class.
- Every clip starts and ends with ~0.8 s of `0.2` (clip edges).
- 5 sheets `Blinks_<Name>`, one per chimpanzee: Kume, Lazima, Obaye, Obuasi, Ponima. 432 observations, 139.5 min, 25 fps everywhere.
- Columns: `Observation id, Description, Total duration, Media duration (s), FPS (frame/s), Subject, Observation duration by subject by observation, Behavior, Behavioral category, Behavior type, Start (s), Stop (s), Duration (s), Comment start, Comment stop`. Numbers are real numeric cells.
- `Description` sometimes holds notes, e.g. "Camera bad positioned" (10 observations): candidates for exclusion.
- **Video ↔ observation mapping:** the `.boris` file lists the media path per observation (`observations[id].file["1"]`, Windows paths). Match by file basename, e.g. `Obaye_MakalaH1-9_01.02.21_Cam.mp4` → `Obaye_MakalaH1-9`. File names carry an extra date and `_Cam`.
- Observations come in two conditions (folders `<Name>_Ape` / `<Name>_Human`), presumably the stimulus type.
- Videos: 1920×1080, 25 fps, H.264 MP4, 10–110 s.

## Old notes (gorilla screenshot, before real data)

Columns (F/G confirmed from the screenshot: numeric cells, right-aligned; `NA` is text), from a screenshot of the Adira sheet (`boris-export-screenshot.jpg` in this folder) (Spanish Excel UI, decimal comma). Headers are partly truncated in the screenshot; verify the exact names when loading:

| Col | Header (approx.) | Example | Meaning |
|---|---|---|---|
| A | Observation id | `Adira_2023.10.23_V1_C1` | video / observation; presumably matches the video file name |
| B | Description | (empty) | |
| C | Total duration | `484,032` | video length in s |
| D | Media duration | `484` | |
| E | Subject | `Adira` | individual |
| F | Behavior (BORIS: `Behavior`) | `0,1` / `0,2` / `4,5` … | **0,1 = blink, 0,2 = eyes closed**; 4,x / 4,9 = other behaviours |
| G | Behavioral category | `Eyes`, `Solitary Positive Behav…` | keep only `Eyes` |
| H | Modifiers | | |
| I | Behavior type | `POINT` / `STATE` | blink = POINT, closed = STATE |
| J | Start (s) | `9,667` | absolute seconds from video start |
| K | Stop (s) | `9,667` | same as start for POINT |
| L | Duration (s) | `NA` / `8,534` | NA for POINT |
| M, N | Comment start / stop | | |

Example rows (Adira_2023.10.23_V1_C1):
```
0,2 Eyes STATE  7,333   7,6     0,267
0,1 Eyes POINT  9,667   9,667   NA
0,2 Eyes STATE 13,733  22,267   8,534
0,1 Eyes POINT 37,133  37,133   NA   ┐
0,1 Eyes POINT 37,2    37,2     NA   │ 11 POINT "blinks" within 0.7 s:
...                                  │ check in video (fluttering vs.
0,1 Eyes POINT 37,8    37,8     NA   ┘ per-frame marking?)
0,2 Eyes STATE 40,133  67      26,867
```

Timestamps fall on multiples of 1/30 s → 30 fps likely. Frame = round(t × fps).
