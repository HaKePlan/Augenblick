# BORIS annotation export format

> **Note (15.12.2026):** everything below was derived from a screenshot of an earlier **gorilla** export (sheets per gorilla, e.g. Adira). The real project data are **orangutans and chimpanzees**; sheet names, file name and possibly codes will differ. Verify against the real Excel file as soon as it arrives. Only code `0.1` (blink) is the target; `0.2` (eyes closed) is used as a helper.

File: `Blinks_Gorillas_DataExport_Behaviour_ALL.xlsx` (location: ask the student).
One sheet per gorilla: `Adira_DataExport_Behaviour`, `Joas_…`, `Makala_…`, `Mobali_…`, `Qaziba_…`, `Tonge_…`.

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
