"""Live REAL / FAKE demo from the phone camera.

    python -m liveness.demo --source http://172.20.10.1:4747/video     # iPhone hotspot + DroidCam
    python -m liveness.demo --source http://192.168.1.131:4747/video   # same Wi-Fi
    python -m liveness.demo --source clip.mov --headless               # check a recorded video

How one trial works (no key presses, no blinking or head turns are asked for):
  1. A face appears: the largest face is cropped exactly as in training (face.crop_face) and
     scored by our model, frame by frame. The screen shows CHECKING with a progress bar.
  2. After DECISION_WINDOW_S seconds (and at least MIN_FRAMES scored frames) ONE answer is
     shown: REAL if the median frame score >= the threshold stored in the model file, else
     FAKE. For the demo model, crossval.py chose it on held-out own-camera frames.
     The median = "most frames look real", so a few blurred or badly lit frames cannot
     flip the answer.
  3. The answer then stays fixed while the face stays: no flicker between REAL and FAKE
     (the first answer is the one that counts in the test).
  4. The next trial starts by itself when the face is gone for ABSENT_RESET_S seconds, or when
     the face box jumps (a different face/object was put in front of the camera).
Every decision is logged to outputs/demo_log.csv (time, answer, scores, seconds to decide);
no images are saved.
Keys: q or Esc = quit.
"""
from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from . import config
from . import overlay as ov
from .cli import add_camera_args, open_source
from .data import batch_from_bgr
from .face import Face, FaceDetector, crop_face
from .model import autocast, load_checkpoint
from .train import LIVENESS_MODEL, resolve_device

DECISION_WINDOW_S = 1.0   # seconds of frames looked at before answering (well inside the 3 s limit)
MIN_FRAMES = 6            # ... and at least this many scored frames
ABSENT_RESET_S = 0.7      # face gone this long -> the next trial starts
JUMP_CENTER = 0.6         # face centre moved more than 0.6 x face size between frames -> new trial
JUMP_SIZE = 1.6           # face size changed by more than 1.6x between frames -> new trial
WINDOW = "Liveness demo: REAL / FAKE (q = quit)"
LOG_COLUMNS = ["time", "trial", "answer", "median_score", "mean_score", "frames", "seconds_to_decide",
               "threshold", "model"]


@dataclass
class Trial:
    """State of one face in front of the camera."""
    number: int
    started: float
    scores: list[float] = field(default_factory=list)
    answer: str | None = None          # None while checking, then "REAL" or "FAKE"
    decided_after: float = 0.0
    median: float = float("nan")
    last_face: Face | None = None
    last_seen: float = 0.0


def jumped(prev: Face | None, cur: Face) -> bool:
    """True when the face box moved or resized too much between two frames to be the same face."""
    if prev is None:
        return False
    (px, py), (cx, cy) = prev.center, cur.center
    moved = np.hypot(cx - px, cy - py) > JUMP_CENTER * max(prev.size, 1)
    ratio = max(cur.size, 1) / max(prev.size, 1)
    return bool(moved or ratio > JUMP_SIZE or ratio < 1 / JUMP_SIZE)


class Scorer:
    """Face crop -> probability that it is a REAL face, with the trained model."""

    def __init__(self, model_path: Path, device: torch.device):
        self.model, ckpt = load_checkpoint(model_path, device)
        self.device = device
        self.threshold = float(ckpt.get("threshold", 0.5))
        self.name = f"{ckpt.get('arch', '?')} {ckpt.get('run', '')}".strip()
        if "threshold_rule" not in ckpt:
            print("WARNING: no threshold from evaluate.py in the model file: using 0.5. "
                  "Run  python -m liveness.evaluate  first.")

    @torch.inference_mode()
    def __call__(self, crop_bgr: np.ndarray) -> float:
        x = batch_from_bgr([crop_bgr]).to(self.device)
        with autocast(self.device):
            logit = self.model(x)
        return float(torch.sigmoid(logit.float())[0])


def draw(view: np.ndarray, trial: Trial | None, face: Face | None, status: str, hud: list[str],
         threshold: float, now: float) -> None:
    h, w = view.shape[:2]
    if face is not None:
        color = ov.GRAY if trial is None or trial.answer is None else (ov.GREEN if trial.answer == "REAL" else ov.RED)
        ov.rect(view, face.x, face.y, face.w, face.h, color, 3)
    banner_h = max(60, h // 9)
    if trial is not None and trial.answer is not None:
        color = ov.GREEN if trial.answer == "REAL" else ov.RED
        cv2.rectangle(view, (0, h - banner_h), (w, h), color, -1)
        scale = banner_h / 40
        (tw, th), _ = cv2.getTextSize(trial.answer, ov.FONT, scale, 3)
        cv2.putText(view, trial.answer, ((w - tw) // 2, h - (banner_h - th) // 2), ov.FONT, scale, ov.WHITE, 3,
                    cv2.LINE_AA)
        ov.text(view, f"decided in {trial.decided_after:.1f} s | median score {trial.median:.2f} "
                      f"(threshold {threshold:.2f}) | {len(trial.scores)} frames", (12, h - banner_h - 12), 0.55)
    elif trial is not None:
        progress = min(1.0, (now - trial.started) / DECISION_WINDOW_S)
        cv2.rectangle(view, (0, h - banner_h), (w, h), (60, 60, 60), -1)
        cv2.rectangle(view, (0, h - banner_h), (int(w * progress), h), ov.YELLOW, -1)
        ov.text(view, "CHECKING...", (12, h - banner_h // 2 + 8), banner_h / 60, ov.BLACK, 2, bg=None)
    else:
        ov.text(view, status, (12, h - 20), 0.7)
    ov.lines(view, hud)


def log_decision(path: Path, trial: Trial, threshold: float, model: str) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(LOG_COLUMNS)
        wr.writerow([datetime.now().isoformat(timespec="seconds"), trial.number, trial.answer,
                     round(trial.median, 4), round(float(np.mean(trial.scores)), 4), len(trial.scores),
                     round(trial.decided_after, 2), round(threshold, 3), model])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_camera_args(ap)
    ap.add_argument("--model", type=Path, default=config.MODELS_DIR / LIVENESS_MODEL)
    ap.add_argument("--device", default="auto", help="auto (GPU if available), cuda or cpu")
    ap.add_argument("--threshold", type=float, help="override the threshold stored in the model file")
    ap.add_argument("--log", type=Path, default=config.OUTPUTS_DIR / "demo_log.csv")
    ap.add_argument("--headless", action="store_true", help="no window: print the decisions (for testing on a file)")
    args = ap.parse_args()
    if args.source is None:
        ap.error("--source is required, e.g. --source http://172.20.10.1:4747/video")

    device = resolve_device(args.device)
    scorer = Scorer(args.model, device)
    threshold = args.threshold if args.threshold is not None else scorer.threshold
    src = open_source(args)
    detector = FaceDetector()
    print(f"Opened {src.describe()} | model {scorer.name} on {device} | threshold {threshold:.2f} | q = quit")

    if not args.headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    fitted, trial, n_trials = False, None, 0
    fps, t_prev, n_read = 0.0, time.perf_counter(), 0
    file_fps = src.fps_nominal if src.fps_nominal and src.fps_nominal > 1 else 30.0
    try:
        while True:
            frame = src.read(timeout=2.0)
            n_read += 1
            # live: wall clock; video file: the video's own time, however fast we process it
            now = n_read / file_fps if src.is_file else time.perf_counter()
            if frame is None:
                if src.is_file:
                    break
                print("Waiting for the stream... (is the phone app open and the screen on?)")
                if not args.headless and cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue
            if not args.headless and not fitted:
                ov.fit_window(WINDOW, frame.shape)
                fitted = True

            faces = detector.detect(frame)
            face = faces[0] if faces and faces[0].size >= config.MIN_FACE_PX else None
            status = "show a face to the camera" if not faces else (
                "move closer" if face is None else "")

            # --- trial bookkeeping: end the trial when the face is gone or replaced
            if trial is not None:
                gone = face is None and now - trial.last_seen > ABSENT_RESET_S
                if gone or (face is not None and jumped(trial.last_face, face)):
                    trial = None
            if face is not None:
                if trial is None:
                    n_trials += 1
                    trial = Trial(number=n_trials, started=now)
                trial.last_face, trial.last_seen = face, now
                if trial.answer is None:
                    trial.scores.append(scorer(crop_face(frame, face)))
                    elapsed = now - trial.started
                    if elapsed >= DECISION_WINDOW_S and len(trial.scores) >= MIN_FRAMES:
                        trial.median = float(np.median(trial.scores))
                        trial.answer = "REAL" if trial.median >= threshold else "FAKE"
                        trial.decided_after = elapsed
                        log_decision(args.log, trial, threshold, scorer.name)
                        print(f"trial {trial.number}: {trial.answer}  (median score {trial.median:.2f}, "
                              f"{len(trial.scores)} frames, {elapsed:.1f} s)")

            t_wall = time.perf_counter()
            dt = t_wall - t_prev
            t_prev = t_wall
            fps = (1 / dt) if fps == 0 else 0.9 * fps + 0.1 * (1 / max(dt, 1e-6))
            if args.headless:
                continue
            view = frame.copy()
            hud = [f"{src.describe()} | {fps:4.1f} fps | model on {device} | threshold {threshold:.2f}",
                   f"trial {trial.number}" if trial else ""]
            if src.reconnects:
                hud.append(f"reconnected {src.reconnects}x")
            draw(view, trial, face, status, hud, threshold, now)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        src.close()
        detector.close()
        cv2.destroyAllWindows()
    print(f"{n_trials} trials; decisions logged to {args.log}")


if __name__ == "__main__":
    main()
