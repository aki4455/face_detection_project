"""Small drawing helpers for the preview, data-collection and demo windows."""
from __future__ import annotations

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (60, 200, 60)
RED = (40, 40, 230)
YELLOW = (0, 215, 255)
GRAY = (160, 160, 160)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def text(img: np.ndarray, s: str, org: tuple[int, int], scale: float = 0.6, color=WHITE,
         thickness: int = 1, bg=BLACK) -> int:
    """Text on a filled background box (readable on any picture). Returns the text height."""
    (tw, th), base = cv2.getTextSize(s, FONT, scale, thickness)
    x, y = org
    if bg is not None:
        cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + 4, y + base + 2), bg, -1)
    cv2.putText(img, s, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)
    return th + base + 8


def lines(img: np.ndarray, rows: list[str], org: tuple[int, int] = (12, 28), scale: float = 0.6,
          color=WHITE) -> None:
    """Several lines of HUD text, top-down."""
    x, y = org
    for row in rows:
        if row:
            y += text(img, row, (x, y), scale, color) - 4
        else:
            y += 10  # blank row = small gap


def rect(img: np.ndarray, x: int, y: int, w: int, h: int, color, thickness: int = 2) -> None:
    cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), color, thickness)


def inset(img: np.ndarray, small: np.ndarray, label: str | None = None, margin: int = 12) -> None:
    """Paste a small image in the top-right corner (e.g. the exact crop the model sees)."""
    h, w = small.shape[:2]
    H, W = img.shape[:2]
    if h + 2 * margin > H or w + 2 * margin > W:
        return
    x0, y0 = W - w - margin, margin + (22 if label else 0)
    img[y0:y0 + h, x0:x0 + w] = small
    cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + w, y0 + h), WHITE, 1)
    if label:
        text(img, label, (x0, y0 - 8), 0.5)


def fit_window(name: str, frame_shape: tuple[int, ...], max_w: int = 1280, max_h: int = 800) -> None:
    """Resize a WINDOW_NORMAL window so large phone frames fit on the laptop screen."""
    h, w = frame_shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    cv2.resizeWindow(name, int(w * s), int(h * s))
