"""Camera input: a phone stream URL, a phone that appears as a webcam, or a video file.

Live sources (URL or device index) are read on a background thread that keeps only
the NEWEST frame. Video streams arrive at a steady rate; if we read them on the
main thread and processing a frame takes longer than one frame interval, unread
frames pile up in OpenCV's buffer and the picture on screen falls further and
further behind reality. Reading on a separate thread and dropping stale frames
keeps the delay constant and small, which the "answer within ~3 s" rule needs.

Video files are read frame by frame in order, with nothing dropped.

If a live stream drops (Wi-Fi hiccup, phone screen locked), the reader keeps
trying to reconnect in the background instead of crashing.
"""
from __future__ import annotations

import platform
import socket
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

# Give up on an unreachable / silent stream after a few seconds instead of FFmpeg's
# default 30 s, so failures are reported quickly and reconnects happen fast in the demo.
STREAM_OPEN_TIMEOUT_MS = 5000
STREAM_READ_TIMEOUT_MS = 3000
RECONNECT_AFTER_S = 2.0  # no frame for this long -> reconnect

ROTATIONS = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def parse_source(source: str | int) -> str | int:
    """'1' -> 1 (device index); anything else (URL or file path) stays a string."""
    if isinstance(source, int):
        return source
    s = source.strip()
    return int(s) if s.isdigit() else s


def _is_url(source: str | int) -> bool:
    return isinstance(source, str) and "://" in source


def _open_capture(source: str | int) -> cv2.VideoCapture:
    if isinstance(source, int):
        # DirectShow opens webcams (and virtual phone webcams) much faster than the default on Windows.
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        return cv2.VideoCapture(source, backend)
    if _is_url(source):
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, STREAM_OPEN_TIMEOUT_MS,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, STREAM_READ_TIMEOUT_MS,
        ])
    return cv2.VideoCapture(source)  # video file


def _local_ipv4() -> list[str]:
    """This computer's IPv4 addresses (without loopback / link-local)."""
    try:
        ips = socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        return []
    return sorted({ip for ip in ips if not ip.startswith(("127.", "169.254."))})


def diagnose_url(url: str, timeout: float = 3.5) -> str:
    """Explain in plain words why a phone stream URL could not be opened.

    The timeout is > 2 s on purpose: Windows retries a refused connection for ~2 s
    before reporting it, and we want "refused" (app closed) and "timed out"
    (different network) to be told apart.
    """
    u = urlparse(url)
    host, port = u.hostname, u.port or (443 if u.scheme == "https" else 80)
    if not host:
        return f"'{url}' is not a valid stream URL (expected e.g. http://172.20.10.1:4747/video)."
    try:
        with socket.create_connection((host, port), timeout=timeout):
            reachable, reason = True, ""
    except ConnectionRefusedError:
        reachable, reason = False, "refused"
    except TimeoutError:
        reachable, reason = False, "timed out"
    except OSError as e:
        reachable, reason = False, e.strerror or str(e)

    if reachable:
        return (f"The phone at {host}:{port} answered, but no video arrived from '{url}'.\n"
                "  - Check the URL ends with /video (DroidCam).\n"
                "  - DroidCam serves ONE viewer at a time: close browser tabs / the DroidCam client.")
    if reason == "refused":
        return (f"Reached {host}, but nothing is listening on port {port}.\n"
                "  - Open the DroidCam app on the phone (keep it in front, screen on).\n"
                "  - Check the port number shown in the app (default 4747).")
    mine = ", ".join(_local_ipv4()) or "unknown"
    return (f"Cannot reach the phone at {host}:{port} ({reason}).\n"
            f"  Phone: {host}   This computer: {mine}\n"
            "  The phone and this computer must be on the SAME network (usually the first three\n"
            "  numbers of both addresses match). Fixes:\n"
            "  - connect this computer's Wi-Fi to the same Wi-Fi network as the phone, or\n"
            "  - turn on the iPhone's Personal Hotspot, connect this computer to it and use\n"
            "      --source http://172.20.10.1:4747/video")


def list_devices(max_index: int = 6) -> list[tuple[int, int, int]]:
    """Probe device indices 0..max_index-1; return (index, width, height) for those that deliver frames."""
    found = []
    for i in range(max_index):
        cap = _open_capture(i)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                found.append((i, frame.shape[1], frame.shape[0]))
        cap.release()
    return found


class FrameSource:
    """Unified frame reader for phone streams, device indices and video files.

    Usage:
        src = FrameSource("http://172.20.10.1:4747/video")
        frame = src.read()     # newest frame (BGR) or None if nothing arrived in time / end of file
        src.close()
    """

    def __init__(self, source: str | int, rotate: int = 0, width: int | None = None,
                 height: int | None = None, live: bool | None = None):
        self.source = parse_source(source)
        self.is_file = isinstance(self.source, str) and Path(self.source).is_file()
        self.live = (not self.is_file) if live is None else live
        if rotate not in ROTATIONS:
            raise ValueError(f"rotate must be one of {sorted(ROTATIONS)}")
        self._rotation = ROTATIONS[rotate]
        self._width, self._height = width, height

        try:
            self.cap = self._connect()
        except ConnectionError:
            if _is_url(self.source):
                raise ConnectionError(diagnose_url(self.source)) from None
            if isinstance(self.source, int):
                raise ConnectionError(f"Cannot open camera device {self.source}. "
                                      "Run with --list-devices to see which indices exist.") from None
            raise
        self.fps_nominal = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if self.is_file else 0

        # state shared with the reader thread
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._frame_time = 0.0
        self._last_returned_id = 0
        self._running = self.live
        self.connected = True
        self.reconnects = 0
        self.stream_fps = 0.0  # measured rate at which frames arrive from the source

        if self.live:
            self._thread = threading.Thread(target=self._reader, name="frame-reader", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------------ setup
    def _connect(self) -> cv2.VideoCapture:
        cap = _open_capture(self.source)
        if not cap.isOpened():
            raise ConnectionError(f"Cannot open video source {self.source!r}")
        if isinstance(self.source, int):
            if self._width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            if self._height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # hint only; some backends ignore it (the thread handles that)
        return cap

    def _prepare(self, frame: np.ndarray) -> np.ndarray:
        return cv2.rotate(frame, self._rotation) if self._rotation is not None else frame

    # ------------------------------------------------------- live reader thread
    def _reader(self) -> None:
        last_ok = time.perf_counter()
        last_t = None
        while self._running:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                if time.perf_counter() - last_ok > RECONNECT_AFTER_S:  # stream dropped: reconnect
                    self._reconnect()
                    last_ok = time.perf_counter()
                    last_t = None
                else:
                    time.sleep(0.03)
                continue
            now = time.perf_counter()
            last_ok = now
            if last_t is not None:
                dt = now - last_t
                if dt > 0:
                    inst = 1.0 / dt
                    self.stream_fps = inst if self.stream_fps == 0 else 0.9 * self.stream_fps + 0.1 * inst
            last_t = now
            frame = self._prepare(frame)
            with self._cond:
                self._frame = frame
                self._frame_id += 1
                self._frame_time = now
                self.connected = True
                self._cond.notify_all()

    def _reconnect(self) -> None:
        self.connected = False
        self.cap.release()
        while self._running:
            try:
                self.cap = self._connect()
                self.reconnects += 1
                return
            except ConnectionError:
                time.sleep(1.0)

    # ------------------------------------------------------------------ reading
    def read(self, timeout: float = 2.0) -> np.ndarray | None:
        """Return the next frame.

        Live: the newest frame not returned before (waits up to `timeout` s), or None if
        the stream delivered nothing in that time.
        File: the next frame in order, or None at the end of the file.
        """
        if not self.live:
            ok, frame = self.cap.read()
            return self._prepare(frame) if ok and frame is not None else None
        with self._cond:
            if not self._cond.wait_for(lambda: self._frame_id > self._last_returned_id, timeout=timeout):
                return None
            self._last_returned_id = self._frame_id
            return self._frame

    def frame_age(self) -> float:
        """Seconds since the newest frame arrived (live sources); shows a stalled stream."""
        return time.perf_counter() - self._frame_time if self._frame_time else float("inf")

    def describe(self) -> str:
        kind = "video file" if self.is_file else ("device" if isinstance(self.source, int) else "stream")
        return f"{kind} {self.source}"

    def close(self) -> None:
        self._running = False
        if self.live and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.cap.release()

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
