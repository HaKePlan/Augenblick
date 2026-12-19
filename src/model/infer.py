"""
Pipeline step 6a: run a trained classifier over every frame of whole videos.

Notebook usage:
    scores = run_inference(video_paths, run_id, CROPS, INFER)

Per video:
1. Read all frames in order. On every `stride`-th frame, PrimateFace finds
   the face and eye landmarks; the frames in between reuse that detection
   (faces at the juice tube barely move within a fifth of a second).
2. Cut the eye (or face) crop exactly as for training: same CropConfig
   geometry, same size, and a JPEG round trip, because the training crops
   were stored as JPEG.
3. The classifier gives p(open), p(closed), p(not_visible) for every frame
   with a face; frames without a usable face get None.

Result: outputs/scores/<run_id>/<video_id>.json (VideoScores), written
atomically. A video whose file exists with the same stride, eye-confidence
and crop settings is skipped, so an interrupted run continues where it stopped.
Turning scores into blinks is cheap and lives in src/evaluation/blinks.py.
"""

import time
from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from src.data.crops import cut, eye_box, face_box
from src.data.extract import FaceAnalyzer, PrimateFaceAnalyzer, video_fps
from src.model.dataset import build_transform, input_size
from src.model.train import build_model, pick_device
from src.shared import (
    CLASSES,
    MODEL_DIR,
    SCORES_DIR,
    CropConfig,
    Detection,
    InferConfig,
    TrainConfig,
    VideoScores,
)

JPEG_QUALITY = 95  # as in src/data/extract.py


def load_model(run_id: str, model_dir: Path = MODEL_DIR, device: str = "cpu") -> tuple[nn.Module, TrainConfig]:
    """Trained model (eval mode, on device) and the TrainConfig it was trained with."""
    checkpoint = torch.load(model_dir / run_id / "model.pt", map_location="cpu")
    if tuple(checkpoint["classes"]) != CLASSES:
        raise ValueError(f"model classes {checkpoint['classes']} != {CLASSES}")
    config = TrainConfig.model_validate(checkpoint["config"])
    model = build_model(config.arch, pretrained=False, freeze_backbone=False, img_size=input_size(config))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(pick_device(device)).eval(), config


def model_crop(image: np.ndarray, detection: Detection, crop_kind: str, crop_config: CropConfig) -> np.ndarray:
    """RGB crop as the training pipeline would have stored and re-read it."""
    if crop_kind == "eyes":
        crop = cut(image, eye_box(detection.eye_points, crop_config), crop_config.eye_size)
    else:
        side = crop_config.face_size
        crop = cut(image, face_box(detection.box, crop_config), (side, side))
    ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def score_video(
    path: Path,
    video_id: str,
    run_id: str,
    model: nn.Module,
    train_config: TrainConfig,
    crop_config: CropConfig,
    infer_config: InferConfig,
    analyzer: FaceAnalyzer,
) -> VideoScores:
    """Class probabilities for every frame of one video."""
    device = next(model.parameters()).device
    transform = build_transform(input_size(train_config), train=False)
    face_score: list[float | None] = []
    probs: list[list[float] | None] = []
    face_boxes: list[tuple[float, float, float, float] | None] = []
    eye_boxes: list[tuple[float, float, float, float] | None] = []
    batch: list[tuple[int, torch.Tensor]] = []

    @torch.no_grad()
    def flush() -> None:
        if not batch:
            return
        images = torch.stack([tensor for _, tensor in batch]).to(device)
        out = torch.softmax(model(images), dim=1).cpu().tolist()
        for (index, _), p in zip(batch, out):
            probs[index] = [round(v, 4) for v in p]
        batch.clear()

    current: Detection | None = None
    cap = cv2.VideoCapture(str(path))
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    try:
        index = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if index % infer_config.stride == 0:
                detections = analyzer(image)
                best = detections[0] if detections else None
                usable = best is not None and best.eye_confidence >= infer_config.min_eye_confidence
                current = best if usable else None
            probs.append(None)
            crop = None
            if current is not None:
                try:
                    crop = model_crop(image, current, train_config.crop_kind, crop_config)
                except ValueError:   # degenerate box (collapsed landmarks): treat as no face
                    crop = None
            if crop is None:
                face_score.append(None)
                face_boxes.append(None)
                eye_boxes.append(None)
            else:
                face_score.append(round(current.score, 4))
                face_boxes.append(tuple(round(v, 1) for v in current.box))
                eye_boxes.append(tuple(round(v, 1) for v in eye_box(current.eye_points, crop_config)))
                batch.append((index, transform(crop)))
                if len(batch) >= infer_config.batch_size:
                    flush()
            index += 1
        flush()
    finally:
        cap.release()

    if expected is not None and abs(index - expected) > 1:
        print(f"WARNING {video_id}: read {index} frames, but the file reports {expected} "
              "(damaged video?). The missing frames count as without face.")
        for _ in range(expected - index):   # keep the time axis complete
            face_score.append(None)
            probs.append(None)
            face_boxes.append(None)
            eye_boxes.append(None)
    column = {name: tuple(p[i] if p else None for p in probs) for i, name in enumerate(CLASSES)}
    return VideoScores(
        video_id=video_id,
        run_id=run_id,
        fps=video_fps(path) or 25.0,
        stride=infer_config.stride,
        min_eye_confidence=infer_config.min_eye_confidence,
        crop_config=crop_config,
        expected_frames=expected,
        face_score=tuple(face_score),
        face_box=tuple(face_boxes),
        eye_box=tuple(eye_boxes),
        p_open=column["open"],
        p_closed=column["closed"],
        p_not_visible=column["not_visible"],
    )


# ── Many videos, with checkpoint ──────────────────────────────────────────────


def same_crops(a: CropConfig, b: CropConfig) -> bool:
    """Same crop geometry; the device (mps/cuda/cpu) doesn't change the crops."""
    return a.model_copy(update={"device": b.device}) == b


def scores_path(scores_dir: Path, run_id: str, video_id: str) -> Path:
    return scores_dir / run_id / f"{video_id}.json"


def load_scores(run_id: str, video_id: str, scores_dir: Path = SCORES_DIR) -> VideoScores | None:
    path = scores_path(scores_dir, run_id, video_id)
    return VideoScores.model_validate_json(path.read_text()) if path.exists() else None


def run_inference(
    video_paths: Mapping[str, Path],
    run_id: str,
    crop_config: CropConfig,
    infer_config: InferConfig,
    model_dir: Path = MODEL_DIR,
    scores_dir: Path = SCORES_DIR,
    analyzer: FaceAnalyzer | None = None,
) -> dict[str, VideoScores]:
    """Score every video (video_id → file); reuse finished ones with the same settings."""
    results: dict[str, VideoScores] = {}
    todo = []
    for video_id in sorted(video_paths):
        old = load_scores(run_id, video_id, scores_dir)
        if (old and old.stride == infer_config.stride
                and old.min_eye_confidence == infer_config.min_eye_confidence
                and same_crops(old.crop_config, crop_config)
                and old.has_boxes):     # older score files lack the boxes the demo needs
            results[video_id] = old
        else:
            todo.append(video_id)
    print(f"videos: {len(video_paths)}, already scored: {len(results)}, to do now: {len(todo)}")
    if not todo:
        return results

    model, train_config = load_model(run_id, model_dir, infer_config.device)
    if analyzer is None:
        analyzer = PrimateFaceAnalyzer(crop_config.model_copy(update={"device": infer_config.device}))
    for n, video_id in enumerate(todo, 1):
        start = time.time()
        scores = score_video(Path(video_paths[video_id]), video_id, run_id, model, train_config,
                             crop_config, infer_config, analyzer)
        target = scores_path(scores_dir, run_id, video_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(scores.model_dump_json())
        tmp.replace(target)
        results[video_id] = scores
        with_face = sum(s is not None for s in scores.face_score)
        print(f"  [{n}/{len(todo)}] {video_id}: {scores.n_frames} frames, face on {with_face} "
              f"({time.time() - start:.0f} s)")
    return results
