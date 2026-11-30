"""Face detection and face cropping.

The detector (MediaPipe BlazeFace, off-the-shelf, allowed by the assignment) only
FINDS faces. Whether a face is real or fake is decided later by our own model.

`crop_face()` is the ONLY function that turns a camera frame into model input. Data
collection, dataset building, evaluation and the live demo all call it, so faces are
prepared identically at every stage (no train/serve skew).
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from . import config


@dataclass(frozen=True)
class Face:
    """A detected face: tight box in pixel coordinates of the frame + detector confidence."""
    x: int
    y: int
    w: int
    h: int
    score: float

    @property
    def size(self) -> int:
        """Longer side of the box, in pixels."""
        return max(self.w, self.h)

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2


def ensure_detector_model(kind: str = config.DETECTOR) -> Path:
    """Return the path of the detector model, downloading it on first use (~0.2-1 MB)."""
    filename, url = config.DETECTOR_MODELS[kind]
    path = config.DETECTOR_DIR / filename
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe face detector ({kind}-range) from {url}")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return path


class FaceDetector:
    """MediaPipe BlazeFace on the CPU (fast enough: a few ms per frame; leaves the GPU free)."""

    def __init__(self, kind: str = config.DETECTOR, min_confidence: float = config.DET_MIN_CONFIDENCE):
        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_detector_model(kind)),
                                     delegate=BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=min_confidence,
        )
        self.kind = kind
        self._detector = vision.FaceDetector.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray) -> list[Face]:
        """All faces in the frame, largest first."""
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        result = self._detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        faces = []
        for det in result.detections:
            bb = det.bounding_box
            if bb.width <= 0 or bb.height <= 0:
                continue
            score = det.categories[0].score if det.categories else 0.0
            faces.append(Face(int(bb.origin_x), int(bb.origin_y), int(bb.width), int(bb.height), float(score or 0.0)))
        faces.sort(key=lambda f: f.size, reverse=True)
        return faces

    def largest(self, frame_bgr: np.ndarray, min_size: int = config.MIN_FACE_PX) -> Face | None:
        """The largest (= closest to the camera) face, or None if there is none big enough."""
        faces = self.detect(frame_bgr)
        return faces[0] if faces and faces[0].size >= min_size else None

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> "FaceDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def crop_box(face: Face, frame_shape: tuple[int, ...], scale: float = config.CROP_SCALE) -> tuple[int, int, int]:
    """Square region (x0, y0, side) around the face: side = scale x longer side of the face box.

    Near the frame border the square is SHIFTED to stay inside the frame instead of being
    padded. Padding would add artificial black borders, and the model could learn them as
    a cue ("black border = fake") that has nothing to do with liveness.
    """
    frame_h, frame_w = frame_shape[:2]
    cx, cy = face.center
    side = int(min(scale * face.size, frame_w, frame_h))
    side = max(side, 1)
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x0 = min(max(x0, 0), frame_w - side)
    y0 = min(max(y0, 0), frame_h - side)
    return x0, y0, side


def crop_face(frame_bgr: np.ndarray, face: Face, scale: float = config.CROP_SCALE,
              out_size: int | None = config.IMG_SIZE) -> np.ndarray:
    """Cut the square face region and resize it to the model's input size (BGR, uint8)."""
    x0, y0, side = crop_box(face, frame_bgr.shape, scale)
    crop = frame_bgr[y0:y0 + side, x0:x0 + side]
    if out_size and crop.shape[0] != out_size:
        # INTER_AREA is the correct filter for shrinking (averages pixels, no aliasing);
        # INTER_LINEAR for enlarging small faces.
        interp = cv2.INTER_AREA if crop.shape[0] > out_size else cv2.INTER_LINEAR
        crop = cv2.resize(crop, (out_size, out_size), interpolation=interp)
    return np.ascontiguousarray(crop)
