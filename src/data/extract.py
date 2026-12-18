"""
Pipeline steps 2–3: frame list → face detection → eye and face crops.

Notebook usage: ``records = run_extraction(annotations, video_paths, split_table)``,
then ``print(crop_summary(records))``.

1. Builds the frame list (src/data/frames.py) for every video that has a
   split assignment and a file on disk, and writes data/frames/manifest.json.
   An existing manifest that differs is only replaced with force_manifest=True.
2. For each video, reads the needed frames *sequentially* (seeking in H.264
   can land a frame off, which is the difference between closed and
   half-open), runs the face analyzer, and saves
       data/crops/eyes/<split>/<label>/<video>_f<frame>.jpg
       data/crops/faces/<split>/<label>/<video>_f<frame>.jpg
   plus one record file per video: data/crops/records/<video>.jsonl.
3. Checkpoint: a video whose record file already covers exactly its current
   samples is skipped, so an interrupted run continues where it stopped.

The face analyzer is injected (FaceAnalyzer protocol), so everything except
the PrimateFace wrapper can be tested without the model.
"""

from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from src.data.crops import EYE_LANDMARKS, cut, eye_box, face_box
from src.data.frames import build_manifest
from src.shared import (
    CROPS_DIR,
    FRAMES_DIR,
    CropConfig,
    CropRecord,
    Detection,
    FrameManifest,
    FrameSample,
    BorisAnnotations,
    FrameConfig,
    LabelConfig,
    SplitTable,
)

# ── Face analysis (injected) ──────────────────────────────────────────────────


class FaceAnalyzer(Protocol):
    def __call__(self, image: np.ndarray) -> list[Detection]:
        """Faces in a BGR image, best first."""
        ...


class PrimateFaceAnalyzer:
    """PrimateFace RF-DETR detector + 68-point landmarks."""

    def __init__(self, config: CropConfig) -> None:
        import torch
        import primateface

        device = config.device
        if device == "mps" and not torch.backends.mps.is_available():
            device = "cpu"
        self._pf = primateface.PrimateFace(device=device, det_threshold=config.det_threshold)

    def __call__(self, image: np.ndarray) -> list[Detection]:
        detections = []
        for face in self._pf.analyze(image):
            eyes = np.asarray(face.keypoints[EYE_LANDMARKS])
            detections.append(
                Detection(
                    score=float(face.score),
                    box=tuple(float(v) for v in face.bbox[:4]),
                    eye_points=tuple((float(x), float(y)) for x, y in eyes[:, :2]),
                    eye_confidence=float(eyes[:, 2].mean()),
                )
            )
        return sorted(detections, key=lambda d: d.score, reverse=True)


# ── Video reading ─────────────────────────────────────────────────────────────


def read_frames(path: Path, wanted: Iterable[int]) -> Iterator[tuple[int, np.ndarray | None]]:
    """Yield (frame index, BGR image or None if unreadable) for the wanted frames.

    Reads sequentially from the start; frames that aren't wanted are only
    grabbed (decoded minimally), not converted.
    """
    targets = sorted(set(wanted))
    cap = cv2.VideoCapture(str(path))
    try:
        index = 0
        for target in targets:
            ok = True
            while index < target and ok:
                ok = cap.grab()
                index += 1
            image = None
            if ok:
                ok, image = cap.read()
                index += 1
            yield target, image if ok else None
    finally:
        cap.release()


def read_frame(path: Path, frame: int) -> np.ndarray:
    """One BGR frame, read sequentially (frame-accurate); raises if unreadable."""
    _, image = next(read_frames(path, [frame]))
    if image is None:
        raise ValueError(f"cannot read frame {frame} of {path}")
    return image


def video_fps(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    try:
        return float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()


# ── Per-video processing with checkpoint ──────────────────────────────────────


def _crop_name(sample: FrameSample) -> str:
    return f"{sample.split}/{sample.label}/{sample.video_id}_f{sample.frame:05d}.jpg"


def records_path(crops_dir: Path, video_id: str) -> Path:
    return crops_dir / "records" / f"{video_id}.jsonl"


def load_records(crops_dir: Path, video_id: str) -> list[CropRecord]:
    path = records_path(crops_dir, video_id)
    if not path.exists():
        return []
    return [CropRecord.model_validate_json(line) for line in path.read_text().splitlines() if line]


def is_done(crops_dir: Path, samples: Sequence[FrameSample]) -> bool:
    """True if the video's records cover exactly these samples (same frames and labels)."""
    records = load_records(crops_dir, samples[0].video_id)
    return {(r.frame, r.label, r.split) for r in records} == {(s.frame, s.label, s.split) for s in samples}


def process_video(
    path: Path,
    samples: Sequence[FrameSample],
    analyzer: FaceAnalyzer,
    crops_dir: Path,
    config: CropConfig,
) -> list[CropRecord]:
    """Detect, crop and save all samples of one video; write its record file last."""
    by_frame = {s.frame: s for s in samples}
    records: list[CropRecord] = []
    for frame, image in read_frames(path, by_frame):
        sample = by_frame[frame]
        base = dict(video_id=sample.video_id, frame=frame, split=sample.split, label=sample.label)
        if image is None:
            records.append(CropRecord(**base, status="read_error"))
            continue
        detections = analyzer(image)
        if not detections:
            records.append(CropRecord(**base, status="no_face"))
            continue
        best = detections[0]
        e_box = eye_box(best.eye_points, config)
        f_box = face_box(best.box, config)
        name = _crop_name(sample)
        try:
            crops = {"eyes": cut(image, e_box, config.eye_size),
                     "faces": cut(image, f_box, (config.face_size, config.face_size))}
        except ValueError:   # degenerate box (collapsed landmarks): treat as no face
            records.append(CropRecord(**base, status="no_face"))
            continue
        for kind, crop in crops.items():
            out = crops_dir / kind / name
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        records.append(
            CropRecord(
                **base,
                status="ok",
                face_score=round(best.score, 4),
                face_box=tuple(round(v, 1) for v in best.box),
                eye_box=tuple(round(v, 1) for v in e_box),
                eye_confidence=round(best.eye_confidence, 4),
                eye_path=f"eyes/{name}",
                face_path=f"faces/{name}",
            )
        )

    # Record file last, written atomically: it marks the video as done.
    target = records_path(crops_dir, samples[0].video_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text("".join(r.model_dump_json() + "\n" for r in records))
    tmp.replace(target)
    return records


# ── Manifest with overwrite protection ────────────────────────────────────────


def write_manifest(manifest: FrameManifest, path: Path, force: bool = False) -> str:
    if path.exists():
        old = FrameManifest.model_validate_json(path.read_text())
        if old == manifest:
            return "unchanged"
        old_keys = {(s.video_id, s.frame, s.label) for s in old.samples}
        new_keys = {(s.video_id, s.frame, s.label) for s in manifest.samples}
        if not old_keys <= new_keys and not force:
            raise RuntimeError(
                "frame manifest would change existing samples (settings changed?). "
                "Use force_manifest=True to replace it; affected videos are re-cropped."
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=1))
    return "written"


# ── Whole step ────────────────────────────────────────────────────────────────


def run_extraction(
    annotations: BorisAnnotations,
    video_paths: dict[str, Path],
    split_table: SplitTable,
    frame_config: FrameConfig | None = None,
    crop_config: CropConfig | None = None,
    label_config: LabelConfig | None = None,
    crops_dir: Path = CROPS_DIR,
    manifest_path: Path = FRAMES_DIR / "manifest.json",
    force_manifest: bool = False,
    limit: int | None = None,
    analyzer: FaceAnalyzer | None = None,
) -> list[CropRecord]:
    """Frame list + crops for every annotated video on disk; returns all crop records.

    video_paths: observation id → video file (e.g. from match_videos()).
    limit: process at most this many not-yet-done videos (for quick tests).
    analyzer: defaults to PrimateFace; tests inject a fake.
    """
    crop_config = crop_config or CropConfig()
    label_config = label_config or LabelConfig()
    on_disk = [v for v in annotations.videos if v.video_id in video_paths]
    manifest = build_manifest(on_disk, annotations.events, split_table,
                              label_config.expected_fps, frame_config)
    status = write_manifest(manifest, manifest_path, force_manifest)
    print(f"manifest: {status} ({len(manifest.samples)} frames from {len(on_disk)} videos)")

    samples_of: dict[str, list[FrameSample]] = {}
    for s in manifest.samples:
        samples_of.setdefault(s.video_id, []).append(s)
    todo = [v for v in sorted(samples_of) if not is_done(crops_dir, samples_of[v])]
    if limit is not None:
        todo = todo[:limit]
    print(f"videos: {len(samples_of)}, already done: {len(samples_of) - len(todo)}, to do now: {len(todo)}")

    fps_expected = {v.video_id: v.fps for v in on_disk}
    if todo and analyzer is None:
        analyzer = PrimateFaceAnalyzer(crop_config)
    for i, video_id in enumerate(todo, 1):
        path = Path(video_paths[video_id])
        fps = video_fps(path)
        if fps_expected[video_id] and abs(fps - fps_expected[video_id]) > 0.01:
            print(f"  SKIP {video_id}: file has {fps} fps, annotation says {fps_expected[video_id]}")
            continue
        records = process_video(path, samples_of[video_id], analyzer, crops_dir, crop_config)
        print(f"  [{i}/{len(todo)}] {video_id}: {dict(Counter(r.status for r in records))}")

    return [r for v in samples_of for r in load_records(crops_dir, v)]


def crop_summary(records: Iterable[CropRecord]) -> str:
    """ok / no_face / read_error counts per split and label."""
    table = Counter((r.split, r.label, r.status) for r in records)
    lines = ["crops (ok / no_face / read_error) per split and label:"]
    for split in ("train", "val", "test"):
        cells = []
        for label in ("closed", "open", "not_visible", "transition"):
            ok, nf, err = (table[(split, label, s)] for s in ("ok", "no_face", "read_error"))
            if ok + nf + err:
                cells.append(f"{label} {ok}/{nf}/{err}")
        if cells:
            lines.append(f"  {split:5s}  " + "  ".join(cells))
    return "\n".join(lines)
