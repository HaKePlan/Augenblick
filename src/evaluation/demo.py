"""
Demo videos for the researchers: see the lid close, the model's curve jump and
the detected blink line up with the BORIS mark (PLAN.md, stage 4b).

Notebook usage (06_demo.ipynb):
    render_demo(video_path, scores, annotations, detected, BLINKS, EVAL, DEMO, out_path)
    render_highlights(video_path, scores, annotations, detected, BLINKS, EVAL, DEMO, out_path)

Layout of every output frame (drawn with OpenCV; 1920×1080, scaled to out_width):
- left: the video frame with the face box (blue) and eye box (yellow), time and frame number
- right: the eye crop "what the model sees", bars for p(open / closed / not visible),
  and an event label for ≈ label_s around each blink: found (green), missed
  (orange), false alarm (red), not scored (grey)
- bottom: p(closed) over ± window_s, scrolling, with a "now" cursor, the
  threshold, grey = no face or model says "not visible", orange = BORIS "not visible", and two tick
  rows: BORIS blinks and model blinks

Events are classified exactly like the event evaluation (one-to-one matching
within EvalConfig.tolerance_s; blinks inside annotated "not visible" periods
are not scored). Nothing is re-computed: the cached VideoScores (with boxes)
and the detected events are only drawn.

Output: OpenCV writes a temporary file ("avc1", or "mp4v" where H.264 isn't
available), which is then re-encoded with the ffmpeg bundled in imageio-ffmpeg
(libx264, DemoConfig.crf): OpenCV's encoder ignores quality settings and gives
≈ 200 MB per minute, the re-encode ≈ 5–10 MB. Without ffmpeg the large file is kept.
"""

import subprocess
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from src.data.crops import cut
from src.data.extract import read_frame
from src.evaluation.blinks import closed_runs, outside_not_visible, smoothed_closed, usable_frames
from src.evaluation.events import match_times
from src.shared import (
    BlinkConfig,
    BorisAnnotations,
    DemoConfig,
    DemoEvent,
    EvalConfig,
    EyeEvent,
    VideoScores,
)

# ── Layout (pixels in the 1920×1080 canvas) ───────────────────────────────────

W, H = 1920, 1080
FRAME_W, FRAME_H = 1280, 720            # video frame, top left
PANEL_X = FRAME_W + 30                  # right panel
CROP_W, CROP_H = 600, 200               # eye crop display (3:1 like the training crops)
STRIP_Y, STRIP_H = 720, 360             # bottom strip
CURVE_TOP, CURVE_BOTTOM = 34, 228       # p(closed) area inside the strip
BORIS_ROW = (246, 276)                  # tick rows inside the strip
MODEL_ROW = (288, 318)

FONT = cv2.FONT_HERSHEY_SIMPLEX
BG = (18, 18, 18)                       # colours are BGR
TEXT = (235, 235, 235)
DIM = (140, 140, 140)
FACE_COLOUR = (255, 140, 30)
EYE_COLOUR = (0, 220, 255)
CURVE_COLOUR = (255, 200, 60)
NO_FACE_BG = (55, 55, 55)
NOT_VISIBLE_BG = (0, 95, 170)
EYES_CLOSED_COLOUR = (200, 120, 40)
STATUS_COLOUR = {"found": (80, 200, 80), "missed": (0, 165, 255), "false_alarm": (70, 70, 235),
                 "not_scored": (130, 130, 130)}
STATUS_TEXT = {"found": "BLINK - found", "missed": "BLINK - missed", "false_alarm": "false alarm",
               "not_scored": "not scored (eyes marked not visible)"}
LEGEND = ("curve: how sure the model is that the eyes are closed  |  dashed: threshold  |  "
          "grey: no face, or model says 'not visible'  |  orange: marked 'eyes not visible' in BORIS")


# ── Events ────────────────────────────────────────────────────────────────────


def classify_events(
    video_id: str, annotations: BorisAnnotations, detected: Sequence[EyeEvent], eval_config: EvalConfig
) -> list[DemoEvent]:
    """BORIS and model blinks of one video as found / missed / false alarm / not scored."""
    boris = [e for e in annotations.events if e.video_id == video_id and e.event_type == "blink"]
    model = [e for e in detected if e.video_id == video_id and e.event_type == "blink"]
    boris_scored = outside_not_visible(boris, annotations)
    model_scored = outside_not_visible(model, annotations)
    pairs = match_times([e.start_s for e in boris_scored], [e.start_s for e in model_scored],
                        eval_config.tolerance_s)
    partner_of_boris = {p.annotated_s: p.detected_s for p in pairs}
    partner_of_model = {p.detected_s: p.annotated_s for p in pairs}

    events = []
    for e in boris:
        if e not in boris_scored:
            events.append(DemoEvent(time_s=e.start_s, source="boris", status="not_scored"))
        elif e.start_s in partner_of_boris:
            events.append(DemoEvent(time_s=e.start_s, source="boris", status="found",
                                    partner_s=partner_of_boris[e.start_s]))
        else:
            events.append(DemoEvent(time_s=e.start_s, source="boris", status="missed"))
    for e in model:
        if e not in model_scored:
            events.append(DemoEvent(time_s=e.start_s, source="model", status="not_scored"))
        elif e.start_s in partner_of_model:
            events.append(DemoEvent(time_s=e.start_s, source="model", status="found",
                                    partner_s=partner_of_model[e.start_s]))
        else:
            events.append(DemoEvent(time_s=e.start_s, source="model", status="false_alarm"))
    return sorted(events, key=lambda e: (e.time_s, e.source))


# ── Drawing helpers ───────────────────────────────────────────────────────────


def _text(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.7,
          colour: tuple[int, int, int] = TEXT, thickness: int = 1, box: bool = False) -> None:
    if box:
        (w, h), base = cv2.getTextSize(text, FONT, scale, thickness)
        x, y = org
        cv2.rectangle(img, (x - 6, y - h - 6), (x + w + 6, y + base + 4), (0, 0, 0), -1)
    cv2.putText(img, text, org, FONT, scale, colour, thickness, cv2.LINE_AA)


def _rect(img: np.ndarray, box: Sequence[float], scale: tuple[float, float], colour, thickness: int = 2) -> None:
    sx, sy = scale
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)), colour, thickness)


class _Strip:
    """The p(closed) strip of the whole video, drawn once; window(t) cuts out ± window_s."""

    def __init__(self, scores: VideoScores, annotations: BorisAnnotations, detected: Sequence[EyeEvent],
                 events: Sequence[DemoEvent], blink_config: BlinkConfig, demo_config: DemoConfig) -> None:
        self.pps = W / (2 * demo_config.window_s)          # pixels per second
        duration = scores.n_frames / scores.fps
        canvas = np.full((STRIP_H, int(duration * self.pps) + W + 2, 3), BG, np.uint8)
        fps = scores.fps

        def y(p: float) -> int:
            return int(round(CURVE_BOTTOM - p * (CURVE_BOTTOM - CURVE_TOP)))

        # backgrounds: no usable face (grey), BORIS "not visible" (orange, blended)
        for first, last in closed_runs(~usable_frames(scores), 0):
            cv2.rectangle(canvas, (self.x(first / fps), CURVE_TOP), (self.x((last + 1) / fps), CURVE_BOTTOM),
                          NO_FACE_BG, -1)
        overlay = canvas.copy()
        for e in annotations.events:
            if e.video_id == scores.video_id and e.event_type == "not_visible":
                cv2.rectangle(overlay, (self.x(e.start_s), CURVE_TOP), (self.x(e.stop_s), CURVE_BOTTOM),
                              NOT_VISIBLE_BG, -1)
        canvas = cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0)

        # time axis: a tick and a label every second
        for s in range(int(duration) + 1):
            cv2.line(canvas, (self.x(s), CURVE_BOTTOM), (self.x(s), CURVE_BOTTOM + 6), DIM, 1)
            _text(canvas, f"{s} s", (self.x(s) + 3, CURVE_TOP - 10), 0.45, DIM)
        # threshold (dashed) and frame of the curve area
        for x in range(0, canvas.shape[1], 16):
            cv2.line(canvas, (x, y(blink_config.closed_threshold)), (x + 8, y(blink_config.closed_threshold)), DIM, 1)
        cv2.line(canvas, (0, CURVE_BOTTOM), (canvas.shape[1], CURVE_BOTTOM), DIM, 1)

        # p(closed), smoothed as in the blink detection; gaps where no usable face
        p = smoothed_closed(scores, blink_config)
        for first, last in closed_runs(~np.isnan(p), 0):
            points = np.array([[self.x(f / fps), y(p[f])] for f in range(first, last + 1)], np.int32)
            cv2.polylines(canvas, [points], False, CURVE_COLOUR, 2, cv2.LINE_AA)

        # tick rows; model "eyes closed" runs as spans in the model row
        for e in detected:
            if e.video_id == scores.video_id and e.event_type == "eyes_closed":
                cv2.rectangle(canvas, (self.x(e.start_s), MODEL_ROW[0] + 8), (self.x(e.stop_s), MODEL_ROW[1] - 8),
                              EYES_CLOSED_COLOUR, -1)
        for e in events:
            row = BORIS_ROW if e.source == "boris" else MODEL_ROW
            cv2.line(canvas, (self.x(e.time_s), row[0]), (self.x(e.time_s), row[1]), STATUS_COLOUR[e.status], 4)
        self.canvas = canvas

    def x(self, t: float) -> int:
        """Canvas column of time t; t = 0 sits in the middle of the first window."""
        return int(round(W / 2 + t * self.pps))

    def window(self, t: float) -> np.ndarray:
        start = min(max(self.x(t) - W // 2, 0), self.canvas.shape[1] - W)
        return self.canvas[:, start:start + W]


def _bars(img: np.ndarray, scores: VideoScores, index: int) -> None:
    _text(img, "model's estimate for this frame", (PANEL_X, 330), 0.7, DIM)
    rows = (("open", scores.p_open), ("closed", scores.p_closed), ("not visible", scores.p_not_visible))
    for i, (name, column) in enumerate(rows):
        y = 375 + i * 48
        value = column[index]
        _text(img, name, (PANEL_X, y + 22), 0.75)
        x0, width = PANEL_X + 170, 330
        cv2.rectangle(img, (x0, y), (x0 + width, y + 30), (60, 60, 60), -1)
        if value is None:
            _text(img, "-", (x0 + width + 15, y + 22), 0.75, DIM)
            continue
        colour = STATUS_COLOUR["found"] if name == "closed" and value >= 0.5 else CURVE_COLOUR
        cv2.rectangle(img, (x0, y), (x0 + int(width * value), y + 30), colour, -1)
        _text(img, f"{value:4.0%}", (x0 + width + 15, y + 22), 0.75)


def _event_label(img: np.ndarray, events: Sequence[DemoEvent], t: float, demo_config: DemoConfig) -> None:
    active = [e for e in events if abs(e.time_s - t) <= demo_config.label_s / 2]
    if not active:
        return
    e = sorted(active, key=lambda e: e.source)[0]          # BORIS first ("boris" < "model")
    _text(img, STATUS_TEXT[e.status], (PANEL_X, 590), 1.3, STATUS_COLOUR[e.status], 3)
    if e.status == "found":
        boris, model = (e.time_s, e.partner_s) if e.source == "boris" else (e.partner_s, e.time_s)
        detail = f"BORIS {boris:.2f} s, model {model:.2f} s ({(model - boris) * 1000:+.0f} ms)"
    elif e.status == "missed":
        detail = f"BORIS {e.time_s:.2f} s, model: nothing"
    elif e.status == "false_alarm":
        detail = f"model {e.time_s:.2f} s, BORIS: nothing"
    else:
        detail = f"{e.source} {e.time_s:.2f} s, inside a 'not visible' period"
    _text(img, detail, (PANEL_X, 635), 0.7)


def compose_frame(image: np.ndarray, index: int, scores: VideoScores, strip: _Strip,
                  events: Sequence[DemoEvent], demo_config: DemoConfig, note: str = "") -> np.ndarray:
    """One 1920×1080 BGR demo frame for video frame `index`."""
    t = index / scores.fps
    out = np.full((H, W, 3), BG, np.uint8)
    scale = (FRAME_W / image.shape[1], FRAME_H / image.shape[0])
    out[:FRAME_H, :FRAME_W] = cv2.resize(image, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
    face = scores.face_box[index] if scores.has_boxes else None
    eye = scores.eye_box[index] if scores.has_boxes else None
    if face is not None:
        _rect(out, face, scale, FACE_COLOUR)
    if eye is not None:
        _rect(out, eye, scale, EYE_COLOUR)
    _text(out, f"t = {t:6.2f} s   frame {index}", (20, 40), 0.9, box=True)
    if note:
        _text(out, note, (20, FRAME_H - 20), 0.8, EYE_COLOUR, 2, box=True)

    _text(out, "what the model sees (eye crop)", (PANEL_X, 45), 0.7, DIM)
    crop = None
    if eye is not None:
        try:
            crop = cut(image, eye, (CROP_W, CROP_H))
        except ValueError:   # degenerate box (collapsed landmarks), possible with face-crop models
            crop = None
    if crop is not None:
        out[60:60 + CROP_H, PANEL_X:PANEL_X + CROP_W] = crop
    else:
        cv2.rectangle(out, (PANEL_X, 60), (PANEL_X + CROP_W, 60 + CROP_H), (45, 45, 45), -1)
        _text(out, "no face found", (PANEL_X + 200, 60 + CROP_H // 2 + 8), 0.8, DIM)
    _bars(out, scores, index)
    _event_label(out, events, t, demo_config)

    strip = strip.window(t).copy()
    cv2.line(strip, (W // 2, CURVE_TOP - 4), (W // 2, MODEL_ROW[1]), TEXT, 2)
    _text(strip, "BORIS", (10, BORIS_ROW[1] - 6), 0.65, box=True)
    _text(strip, "model", (10, MODEL_ROW[1] - 6), 0.65, box=True)
    _text(strip, "p(closed)", (10, CURVE_TOP + 16), 0.55, DIM, box=True)
    _text(strip, LEGEND, (10, STRIP_H - 12), 0.55, DIM)
    out[STRIP_Y:] = strip
    return out


def _card(lines: Sequence[tuple[str, tuple[int, int, int]]]) -> np.ndarray:
    """Title card: lines of (text, colour), first line large."""
    out = np.full((H, W, 3), BG, np.uint8)
    y = 380
    for i, (text, colour) in enumerate(lines):
        scale, thickness = (1.6, 3) if i == 0 else (1.0, 2)
        (w, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
        _text(out, text, ((W - w) // 2, y), scale, colour, thickness)
        y += 90 if i == 0 else 55
    return out


# ── Output ────────────────────────────────────────────────────────────────────


def _ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


class _Writer:
    """OpenCV writes a temp file ("avc1", else "mp4v"); close() re-encodes it with ffmpeg."""

    def __init__(self, path: Path, fps: float, width: int, crf: int = 23) -> None:
        self.path = path
        self.crf = crf
        self.tmp = path.with_name(path.stem + ".part.mp4")
        self.size = (width, int(round(width * H / W / 2)) * 2)
        path.parent.mkdir(parents=True, exist_ok=True)
        for codec in ("avc1", "mp4v"):
            self.writer = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*codec), fps, self.size)
            if self.writer.isOpened():
                self.codec = codec
                break
        else:
            raise RuntimeError("no usable video codec (tried avc1, mp4v)")
        self.frames = 0

    def write(self, frame: np.ndarray, times: int = 1) -> None:
        if frame.shape[1] != self.size[0]:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        for _ in range(times):
            self.writer.write(frame)
            self.frames += 1

    def close(self) -> Path:
        self.writer.release()
        ffmpeg = _ffmpeg()
        if ffmpeg is None:
            print("ffmpeg not found (pip install imageio-ffmpeg): keeping the large OpenCV file")
            self.tmp.replace(self.path)
            return self.path
        command = [ffmpeg, "-y", "-loglevel", "error", "-i", str(self.tmp), "-c:v", "libx264",
                   "-crf", str(self.crf), "-preset", "medium", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(self.path)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.tmp.unlink()
        if result.returncode != 0:
            self.path.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg failed for {self.path.name}: {result.stderr.strip()[-300:]}")
        return self.path

    def abort(self) -> None:
        """Drop the temp file without creating the output (so the next run tries again)."""
        self.writer.release()
        self.tmp.unlink(missing_ok=True)


def _skip(out_path: Path, force: bool) -> bool:
    if out_path.exists() and not force:
        print(f"exists, skipped (force=True to redo): {out_path}")
        return True
    return False


def _check(scores: VideoScores) -> None:
    if not scores.has_boxes:
        raise ValueError(f"{scores.video_id}: score file has no boxes; re-run run_inference() first")


def _open_video(video_path: Path) -> cv2.VideoCapture:
    """Capture that is known to open; raises instead of rendering an empty video (e.g. drive not mounted)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise FileNotFoundError(f"cannot open video {video_path}")
    return cap


def _finish(writer: _Writer, video_frames: int, video_path: Path) -> Path:
    """Close the writer, or drop the output if no video frame could be read."""
    if video_frames == 0:
        writer.abort()
        raise RuntimeError(f"no frame could be read from {video_path}; nothing written")
    return writer.close()


def render_demo(
    video_path: Path, scores: VideoScores, annotations: BorisAnnotations, detected: Sequence[EyeEvent],
    blink_config: BlinkConfig, eval_config: EvalConfig, demo_config: DemoConfig, out_path: Path,
    force: bool = False,
) -> Path:
    """The whole video at real speed with the overlay on every frame."""
    if _skip(out_path, force):
        return out_path
    _check(scores)
    events = classify_events(scores.video_id, annotations, detected, eval_config)
    strip = _Strip(scores, annotations, detected, events, blink_config, demo_config)
    cap = _open_video(video_path)
    writer = _Writer(out_path, scores.fps, demo_config.out_width, demo_config.crf)
    index = 0
    try:
        while index < scores.n_frames:
            ok, image = cap.read()
            if not ok:
                break
            writer.write(compose_frame(image, index, scores, strip, events, demo_config))
            index += 1
    except BaseException:
        writer.abort()
        raise
    finally:
        cap.release()
    path = _finish(writer, index, video_path)
    print(f"{out_path.name}: {writer.frames} frames, {path.stat().st_size / 1e6:.1f} MB")
    return path


def highlight_clips(events: Sequence[DemoEvent], scores: VideoScores, demo_config: DemoConfig
                    ) -> list[tuple[int, int, list[DemoEvent]]]:
    """(first frame, last frame, events) per reel clip: n_found_clips found blinks
    (evenly spread), all misses, all false alarms; overlapping clips merged."""
    found = [e for e in events if e.source == "boris" and e.status == "found"]
    if found and demo_config.n_found_clips:
        picks = np.unique(np.linspace(0, len(found) - 1, min(demo_config.n_found_clips, len(found))).round())
        found = [found[int(i)] for i in picks]
    else:
        found = []
    errors = [e for e in events if e.status in ("missed", "false_alarm")]
    shown = sorted(found + errors, key=lambda e: e.time_s)
    pad = int(round(demo_config.clip_pad_s * scores.fps))
    clips: list[tuple[int, int, list[DemoEvent]]] = []
    for e in shown:
        frame = int(round(e.time_s * scores.fps))
        first, last = max(0, frame - pad), min(scores.n_frames - 1, frame + pad)
        if clips and first <= clips[-1][1]:
            clips[-1] = (clips[-1][0], max(last, clips[-1][1]), clips[-1][2] + [e])
        else:
            clips.append((first, last, [e]))
    return clips


def render_highlights(
    video_path: Path, scores: VideoScores, annotations: BorisAnnotations, detected: Sequence[EyeEvent],
    blink_config: BlinkConfig, eval_config: EvalConfig, demo_config: DemoConfig, out_path: Path,
    force: bool = False,
) -> Path | None:
    """Slow-motion reel: ≈ 1 s around chosen found blinks plus all misses and false alarms."""
    if _skip(out_path, force):
        return out_path
    _check(scores)
    events = classify_events(scores.video_id, annotations, detected, eval_config)
    clips = highlight_clips(events, scores, demo_config)
    if not clips:
        print(f"{scores.video_id}: no blinks to show")
        return None
    strip = _Strip(scores, annotations, detected, events, blink_config, demo_config)
    totals = {s: sum(e.status == s and (e.source == "boris" or s == "false_alarm") for e in events)
              for s in ("found", "missed", "false_alarm")}
    n_found_shown = sum(e.status == "found" for _, _, es in clips for e in es)
    repeat = max(1, round(1 / demo_config.slowmo_factor))
    card_frames = int(round(demo_config.title_s * scores.fps))
    speed = f"1/{repeat} speed" if repeat > 1 else "real speed"

    cap = _open_video(video_path)
    writer = _Writer(out_path, scores.fps, demo_config.out_width, demo_config.crf)
    writer.write(_card([
        ("Blink detection - highlights", TEXT),
        (f"{scores.video_id}   (model {scores.run_id})", DIM),
        (f"BORIS blinks: {totals['found']} found, {totals['missed']} missed;  "
         f"false alarms: {totals['false_alarm']}", TEXT),
        (f"shown at {speed}: {n_found_shown} of the found blinks, all misses and all false alarms", DIM),
    ]), card_frames * 2)
    shown = {"found": 0, "missed": 0, "false_alarm": 0}
    total_shown = {"found": n_found_shown, "missed": totals["missed"], "false_alarm": totals["false_alarm"]}

    video_frames = 0
    try:
        index, clip_no = 0, 0
        for first, last, clip_events in clips:
            clip_no += 1
            lines = [(f"clip {clip_no} of {len(clips)}", TEXT)]
            for e in clip_events:
                shown[e.status] += 1
                lines.append((f"{STATUS_TEXT[e.status]} at {e.time_s:.2f} s   "
                              f"({shown[e.status]} of {total_shown[e.status]})", STATUS_COLOUR[e.status]))
            writer.write(_card(lines), card_frames)
            while index < first and cap.grab():
                index += 1
            while index <= last:
                ok, image = cap.read()
                if not ok:
                    break
                writer.write(compose_frame(image, index, scores, strip, events, demo_config, note=speed), repeat)
                index += 1
                video_frames += 1
    except BaseException:
        writer.abort()
        raise
    finally:
        cap.release()
    path = _finish(writer, video_frames, video_path)
    print(f"{out_path.name}: {len(clips)} clips, {writer.frames} frames, {path.stat().st_size / 1e6:.1f} MB")
    return path


def demo_still(
    video_path: Path, scores: VideoScores, annotations: BorisAnnotations, detected: Sequence[EyeEvent],
    blink_config: BlinkConfig, eval_config: EvalConfig, demo_config: DemoConfig, frame: int | None = None,
) -> np.ndarray:
    """One demo frame as RGB (preview in the notebook); default: the first found blink, else mid-video."""
    _check(scores)
    events = classify_events(scores.video_id, annotations, detected, eval_config)
    if frame is None:
        found = [e for e in events if e.status == "found"]
        frame = int(round(found[0].time_s * scores.fps)) if found else scores.n_frames // 2
    strip = _Strip(scores, annotations, detected, events, blink_config, demo_config)
    image = read_frame(video_path, frame)
    return cv2.cvtColor(compose_frame(image, frame, scores, strip, events, demo_config), cv2.COLOR_BGR2RGB)
