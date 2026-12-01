"""Record labelled training data from the phone camera, or import video files / image folders.

LIVE RECORDING (one run per person):
    python -m liveness.collect --person p01 --source http://172.20.10.1:4747/video --tag livingroom

    Keys in the window:
      1 real | 2 print | 3 screen | 4 replay   what is in front of the camera (switch between takes)
      SPACE   start / stop a take (stops by itself after --take-frames saved frames)
      X       delete the last take of this run (e.g. recorded with the wrong label)
      Q / Esc quit (a running take is saved first)

IMPORT (videos recorded with the iPhone Camera app, or data shared by classmates):
    python -m liveness.collect --person p07 --label replay --source D:\\clips\\p07_replay.mov
    python -m liveness.collect --person p07 --label print  --source D:\\clips\\p07_prints\\
    Each video becomes one take; all images of a folder become one take.

--person is the identity of the FACE that is shown, also for fakes: a printed photo of p03
is recorded as --person p03 with label "print". Use pseudonymous ids (p01, p02, ...), never names.

Saved as  data/raw/<person>/<label>/<take>/000001.jpg  plus take.json (metadata).
A take = one continuous recording under one condition. A frame is saved only if it contains
exactly ONE face that is big enough (no ambiguous labels), and at most one frame every
--interval seconds, because neighbouring video frames are near-duplicates.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from . import config
from . import overlay as ov
from .camera import FrameSource, ROTATIONS, parse_source
from .cli import add_camera_args, open_source
from .face import Face, FaceDetector, crop_box
from .summary import print_summary

WINDOW = "Collect: 1-4 label | SPACE record | X delete last take | Q quit"
PERSON_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm", ".3gp"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
JPEG_QUALITY = 95  # visually lossless; keeps fine texture (print dots, screen moire)

LABEL_COLORS = {"real": (60, 170, 60), "print": (0, 140, 255), "screen": (190, 60, 190), "replay": (40, 40, 220)}
KEY_TO_LABEL = {ord(str(i + 1)): label for i, label in enumerate(config.LABELS)}


# ----------------------------------------------------------------------------- helpers
def imread_any(path: Path) -> np.ndarray | None:
    """cv2.imread that also works with non-ASCII paths on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def write_jpeg(path: Path, frame: np.ndarray) -> None:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise OSError(f"JPEG encoding failed for {path}")
    path.write_bytes(buf.tobytes())


def pick_face(detector: FaceDetector, frame: np.ndarray) -> tuple[Face | None, Face | None, str]:
    """Decide whether this frame may be saved.

    Returns (face_to_save or None, face_to_draw or None, reason). A frame is saved only if
    exactly one face is at least MIN_FACE_PX big: with two faces in view (e.g. the person
    holding a printed photo is also visible) we could not know which one the label is for.
    """
    faces = detector.detect(frame)
    if not faces:
        return None, None, "no face"
    big = [f for f in faces if f.size >= config.MIN_FACE_PX]
    if not big:
        return None, faces[0], f"face too small ({faces[0].size}px): move closer"
    if len(big) > 1:
        return None, big[0], f"{len(big)} faces in view: not saving (ambiguous label)"
    return big[0], big[0], "ok"


def count_frames(raw_dir: Path, person: str) -> dict[str, int]:
    counts = {}
    for label in config.LABELS:
        counts[label] = sum(1 for _ in (raw_dir / person / label).glob("*/*.jpg"))
    return counts


def clean_tag(tag: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "-", tag.lower()).strip("-")[:24]


# ----------------------------------------------------------------------------- one take
class Take:
    """One continuous recording of one person + label under one condition."""

    def __init__(self, raw_dir: Path, person: str, label: str, tag: str, source: str,
                 source_kind: str, interval: float | None):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = f"{stamp}_{tag}" if tag else stamp
        parent = raw_dir / person / label
        folder, i = parent / base, 2
        while folder.exists():
            folder, i = parent / f"{base}-{i}", i + 1
        folder.mkdir(parents=True)
        self.dir = folder
        self.n = 0
        self._writes: list[Future] = []
        self.meta = {
            "take": folder.name, "person": person, "label": label, "is_live": config.is_live(label),
            "tag": tag, "source": source, "source_kind": source_kind,
            "started": datetime.now().isoformat(timespec="seconds"),
            "interval_s": interval, "detector": config.DETECTOR, "frame_size": None, "n_frames": 0,
        }

    def add(self, frame: np.ndarray, pool: ThreadPoolExecutor) -> None:
        """Queue one full frame for saving (JPEG encoding runs on a worker thread)."""
        self.n += 1
        if self.meta["frame_size"] is None:
            self.meta["frame_size"] = [int(frame.shape[1]), int(frame.shape[0])]
        self._writes.append(pool.submit(write_jpeg, self.dir / f"{self.n:06d}.jpg", frame))

    def finish(self) -> int:
        """Wait until all frames are on disk and write take.json. An empty take is removed."""
        for w in self._writes:
            w.result()  # re-raises a write error instead of losing frames silently
        self._writes.clear()
        if self.n == 0:
            shutil.rmtree(self.dir, ignore_errors=True)
            return 0
        self.meta.update(n_frames=self.n, finished=datetime.now().isoformat(timespec="seconds"))
        (self.dir / "take.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
        return self.n

    def delete(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


# ----------------------------------------------------------------------------- live recorder
class Recorder:
    """State of a live recording session (kept separate from the window so it can be tested)."""

    def __init__(self, raw_dir: Path, person: str, tag: str, interval: float, take_frames: int,
                 source_desc: str, label: str = "real"):
        self.raw_dir, self.person, self.tag = raw_dir, person, tag
        self.interval, self.take_frames, self.source_desc = interval, take_frames, source_desc
        self.label = label
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.take: Take | None = None
        self.finished: list[Take] = []
        self.last_save = float("-inf")
        self.counts = count_frames(raw_dir, person)
        self.message, self.message_until = "", 0.0

    def notify(self, text: str, now: float, seconds: float = 3.0) -> None:
        self.message, self.message_until = text, now + seconds
        print(text)

    def start(self, now: float) -> None:
        self.take = Take(self.raw_dir, self.person, self.label, self.tag, self.source_desc,
                         "live", self.interval)
        self.last_save = float("-inf")
        self.notify(f"recording {self.label} -> {self.take.dir.name}", now)

    def stop(self, now: float) -> None:
        take, self.take = self.take, None
        if take is None:
            return
        n = take.finish()
        if n:
            self.finished.append(take)
            self.notify(f"saved take {take.dir.name}: {n} frames of {take.meta['label']}", now)
        else:
            self.notify("take had no usable frames: discarded", now)

    def delete_last(self, now: float) -> None:
        if self.take is not None:
            self.notify("stop recording first (SPACE)", now)
        elif not self.finished:
            self.notify("no take from this run to delete", now)
        else:
            take = self.finished.pop()
            take.delete()
            self.counts[take.meta["label"]] -= take.n
            self.notify(f"deleted take {take.dir.name} ({take.n} frames of {take.meta['label']})", now)

    def on_frame(self, frame: np.ndarray, face: Face | None, now: float) -> bool:
        """Save the frame if recording, a usable face is present and the interval has passed."""
        if self.take is None or face is None or now - self.last_save < self.interval:
            return False
        self.take.add(frame, self.pool)
        self.last_save = now
        self.counts[self.label] += 1
        if self.take.n >= self.take_frames:
            self.stop(now)
        return True

    def on_key(self, key: int, now: float) -> bool:
        """Handle a key press. Returns False when the user wants to quit."""
        if key in (ord("q"), ord("Q"), 27):
            self.stop(now)
            return False
        if key == ord(" "):
            if self.take:
                self.stop(now)
            else:
                self.start(now)
        elif key in KEY_TO_LABEL:
            if self.take:
                self.notify("stop the take (SPACE) before changing the label", now)
            else:
                self.label = KEY_TO_LABEL[key]
                self.notify(f"label: {self.label} ({config.LABEL_DESCRIPTIONS[self.label]})", now)
        elif key in (ord("x"), ord("X")):
            self.delete_last(now)
        return True

    def close(self) -> None:
        self.stop(time.perf_counter())
        self.pool.shutdown(wait=True)


def draw(view: np.ndarray, rec: Recorder, face_draw: Face | None, can_save: bool, reason: str,
         now: float) -> None:
    """Overlay for the live collection window."""
    H, W = view.shape[:2]
    if face_draw is not None:
        ov.rect(view, face_draw.x, face_draw.y, face_draw.w, face_draw.h, ov.GREEN if can_save else ov.RED)
        x0, y0, side = crop_box(face_draw, view.shape)
        ov.rect(view, x0, y0, side, side, ov.YELLOW, 1)
    if rec.take:
        cv2.rectangle(view, (0, 0), (W - 1, H - 1), ov.RED, 8)  # unmistakable "recording" frame

    color = LABEL_COLORS[rec.label]
    ov.text(view, f" {rec.label.upper()} ", (14, 40), 1.1, ov.WHITE, 2, bg=color)
    ov.text(view, f"{rec.person}  |  {config.LABEL_DESCRIPTIONS[rec.label]}", (14, 76), 0.55)
    if rec.take:
        status = f"REC  {rec.take.n}/{rec.take_frames}" + ("" if can_save else f"  - {reason}")
        ov.text(view, status, (14, 106), 0.65, ov.WHITE, 2, bg=ov.RED)
    else:
        ov.text(view, "PAUSED - press SPACE to record" + ("" if can_save else f"  ({reason})"), (14, 106), 0.6)
    counts = "  ".join(f"{lab} {rec.counts[lab]}" for lab in config.LABELS)
    ov.text(view, f"saved for {rec.person}:  {counts}", (14, 136), 0.55)
    if now < rec.message_until:
        ov.text(view, rec.message, (14, 166), 0.55, ov.YELLOW)
    ov.text(view, "1 real  2 print  3 screen  4 replay  |  SPACE record  |  X delete last take  |  Q quit",
            (14, H - 14), 0.5)


def run_live(args: argparse.Namespace, person: str) -> None:
    src = open_source(args)
    detector = FaceDetector()
    rec = Recorder(args.raw_dir, person, args.tag, args.interval, args.take_frames, src.describe(),
                   label=args.label or "real")
    print(f"Recording {person} from {src.describe()} into {args.raw_dir / person}")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    fitted = False
    try:
        while True:
            frame = src.read(timeout=2.0)
            now = time.perf_counter()
            if frame is None:
                if src.is_file:
                    break
                print("Waiting for the stream... (is the phone app open and the screen on?)")
                if not rec.on_key(cv2.waitKey(1) & 0xFF, now):
                    break
                continue
            if not fitted:
                ov.fit_window(WINDOW, frame.shape)
                fitted = True
            face, face_draw, reason = pick_face(detector, frame)
            rec.on_frame(frame, face, now)
            view = frame.copy()  # draw on a copy: the saved frame must stay clean
            draw(view, rec, face_draw, face is not None, reason, now)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key != 255 and not rec.on_key(key, now):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        rec.close()
        src.close()
        detector.close()
        cv2.destroyAllWindows()
    print_summary(args.raw_dir, person=person)


# ----------------------------------------------------------------------------- import
def find_media(path: Path) -> tuple[list[Path], list[Path]]:
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    videos = [p for p in files if p.suffix.lower() in VIDEO_EXT]
    images = [p for p in files if p.suffix.lower() in IMAGE_EXT]
    return videos, images


def import_video(path: Path, detector: FaceDetector, pool: ThreadPoolExecutor,
                 args: argparse.Namespace, person: str) -> int:
    """One video -> one take. Saved frames are spread over the whole video."""
    try:
        src = FrameSource(str(path), rotate=args.rotate)
    except ConnectionError:
        print(f"  skipped {path.name}: OpenCV cannot open it (on iPhone set Camera > Formats > Most Compatible)")
        return 0
    with src:
        fps = src.fps_nominal if src.fps_nominal and src.fps_nominal > 0 else 30.0
        duration = src.frame_count / fps if src.frame_count > 0 else 0.0
        # spread take_frames samples over the whole video (more variety than the first 20 s)
        interval = max(args.interval, duration / args.take_frames) if duration else args.interval
        step = max(1, round(interval * fps))
        take = Take(args.raw_dir, person, args.label, args.tag, path.name, "file", round(interval, 3))
        i, next_i = -1, 0
        with tqdm(total=src.frame_count or None, desc=f"  {path.name}", unit="frame", leave=False) as bar:
            while take.n < args.take_frames:
                frame = src.read()
                if frame is None:
                    break
                i += 1
                bar.update(1)
                if i < next_i:
                    continue
                face, _, _ = pick_face(detector, frame)
                if face is not None:
                    take.add(frame, pool)
                    next_i = i + step
        n = take.finish()
    print(f"  {path.name}: {n} frames saved ({duration:.0f} s video, about one every {interval:.2f} s)")
    return n


def import_images(images: list[Path], detector: FaceDetector, pool: ThreadPoolExecutor,
                  args: argparse.Namespace, person: str) -> int:
    """All images of the folder -> one take (only images with exactly one big face)."""
    take = Take(args.raw_dir, person, args.label, args.tag, f"{len(images)} images from {Path(args.source).name}",
                "images", None)
    skipped = 0
    for p in tqdm(images, desc="  images", unit="img", leave=False):
        frame = imread_any(p)
        if frame is not None and ROTATIONS[args.rotate] is not None:
            frame = cv2.rotate(frame, ROTATIONS[args.rotate])
        face = pick_face(detector, frame)[0] if frame is not None else None
        if face is None:
            skipped += 1
            continue
        take.add(frame, pool)
    n = take.finish()
    print(f"  images: {n} saved, {skipped} skipped (no face / several faces / face too small / unreadable)")
    return n


def run_import(args: argparse.Namespace, person: str) -> None:
    path = Path(args.source)
    videos, images = find_media(path)
    if not videos and not images:
        sys.exit(f"No videos ({', '.join(sorted(VIDEO_EXT))}) or images found in {path}")
    print(f"Importing {len(videos)} video(s) and {len(images)} image(s) as {person}/{args.label}")
    detector = FaceDetector()
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        for video in videos:
            import_video(video, detector, pool, args, person)
        if images:
            import_images(images, detector, pool, args, person)
    finally:
        pool.shutdown(wait=True)
        detector.close()
    print_summary(args.raw_dir, person=person)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_camera_args(ap)
    ap.add_argument("--person", required=True,
                    help="pseudonymous id of the face shown, e.g. p01 (also for fakes of that person)")
    ap.add_argument("--label", choices=config.LABELS,
                    help="what is in front of the camera. Required for import; starting label for live recording")
    ap.add_argument("--tag", default="", help="short condition note for take names, e.g. lamp, window, laser-a4, ipad-bright")
    ap.add_argument("--interval", type=float, default=0.33, help="minimum seconds between saved frames (default 0.33)")
    ap.add_argument("--take-frames", type=int, default=60,
                    help="frames per take: live takes stop by themselves; videos are sampled evenly (default 60)")
    ap.add_argument("--raw-dir", type=Path, default=config.RAW_DIR, help="where to save (default data/raw)")
    args = ap.parse_args()

    person = args.person.strip().lower()
    if not PERSON_RE.match(person):
        ap.error("--person must be a short id of letters, digits, '-' or '_' (e.g. p01), not a real name")
    if config.is_public(person):
        ap.error(f"--person {person}: ids starting with {', '.join(config.PUBLIC_PREFIXES)} are reserved "
                 "for the public CelebA-Spoof data")
    args.tag = clean_tag(args.tag)
    if args.source is None:
        ap.error("--source is required")

    source = parse_source(args.source)
    is_import = isinstance(source, str) and "://" not in source
    if is_import:
        if not Path(source).exists():
            ap.error(f"file or folder not found: {source}")
        if args.label is None:
            ap.error("--label is required when importing files")
        run_import(args, person)
    else:
        run_live(args, person)


if __name__ == "__main__":
    main()
