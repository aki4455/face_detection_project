"""Live preview: check the phone stream and the face detector before collecting data.

Examples (iPhone):
    # DroidCam app on the phone, stream URL shown in the app (laptop on the same Wi-Fi / iPhone hotspot)
    python -m liveness.preview --source http://172.20.10.1:4747/video

    # Iriun / DroidCam Windows client: the phone appears as a webcam; find its index first
    python -m liveness.preview --list-devices
    python -m liveness.preview --source 1

Window: green box = face the model will judge (largest), gray = other faces,
yellow square = region cut out for the model; top-right = the exact 224x224 model input.
Keys: q or Esc = quit.
"""
from __future__ import annotations

import argparse
import sys
import time

import cv2

from . import config
from . import overlay as ov
from .camera import FrameSource, list_devices
from .face import FaceDetector, crop_box, crop_face

WINDOW = "Preview: phone camera + face detector (q = quit)"


def add_camera_args(ap: argparse.ArgumentParser) -> None:
    """Camera options shared by preview, collect and demo."""
    ap.add_argument("--source", help="phone stream URL, device index (e.g. 1) or video file")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                    help="rotate frames clockwise (if the phone stream arrives sideways)")
    ap.add_argument("--width", type=int, help="requested width (device sources only)")
    ap.add_argument("--height", type=int, help="requested height (device sources only)")
    ap.add_argument("--detector", default=config.DETECTOR, choices=sorted(config.DETECTOR_MODELS),
                    help="MediaPipe face-detector variant")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_camera_args(ap)
    ap.add_argument("--list-devices", action="store_true", help="list camera device indices and exit")
    args = ap.parse_args()

    if args.list_devices:
        devices = list_devices()
        if not devices:
            print("No camera devices found.")
        for idx, w, h in devices:
            print(f"device {idx}: {w}x{h}")
        print("The laptop webcam is usually 0; a phone webcam app (Iriun/DroidCam client) is usually 1 or 2.")
        return
    if args.source is None:
        ap.error("--source is required (or use --list-devices)")

    try:
        src = FrameSource(args.source, rotate=args.rotate, width=args.width, height=args.height)
    except ConnectionError as e:
        sys.exit(f"\n{e}\n")
    detector = FaceDetector(args.detector)
    print(f"Opened {src.describe()}  |  detector: {detector.kind}-range  |  q = quit")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    fitted = False
    loop_fps = 0.0
    t_prev = time.perf_counter()
    try:
        while True:
            frame = src.read(timeout=2.0)
            if frame is None:
                if src.is_file:
                    break
                print("Waiting for the stream... (is the phone app open and the screen on?)")
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue
            if not fitted:
                ov.fit_window(WINDOW, frame.shape)
                fitted = True

            t0 = time.perf_counter()
            faces = detector.detect(frame)
            det_ms = (time.perf_counter() - t0) * 1000

            view = frame.copy()
            for f in faces[1:]:
                ov.rect(view, f.x, f.y, f.w, f.h, ov.GRAY, 1)
            status = "no face"
            if faces:
                main_face = faces[0]
                ok_size = main_face.size >= config.MIN_FACE_PX
                ov.rect(view, main_face.x, main_face.y, main_face.w, main_face.h, ov.GREEN if ok_size else ov.RED)
                x0, y0, side = crop_box(main_face, frame.shape)
                ov.rect(view, x0, y0, side, side, ov.YELLOW, 1)
                ov.inset(view, crop_face(frame, main_face), "model input 224x224")
                status = (f"face {main_face.size}px  conf {main_face.score:.2f}" if ok_size
                          else f"face too small ({main_face.size}px < {config.MIN_FACE_PX}px): move closer")

            now = time.perf_counter()
            dt = now - t_prev
            t_prev = now
            loop_fps = (1 / dt) if loop_fps == 0 else 0.9 * loop_fps + 0.1 * (1 / max(dt, 1e-6))
            h, w = frame.shape[:2]
            hud = [
                f"{src.describe()}  {w}x{h}",
                f"stream {src.stream_fps:4.1f} fps | display {loop_fps:4.1f} fps | detect {det_ms:4.1f} ms",
                f"faces: {len(faces)} | {status}",
            ]
            if src.reconnects:
                hud.append(f"reconnected {src.reconnects}x")
            ov.lines(view, hud)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        src.close()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
