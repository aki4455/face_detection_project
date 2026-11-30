"""Command-line helpers shared by preview, collect and demo."""
from __future__ import annotations

import argparse
import sys

from .camera import FrameSource


def add_camera_args(ap: argparse.ArgumentParser) -> None:
    """Camera options, identical in every tool (same phone settings everywhere)."""
    g = ap.add_argument_group("camera")
    g.add_argument("--source", help="phone stream URL (e.g. http://172.20.10.1:4747/video), "
                                    "device index (e.g. 1) or a video file / folder")
    g.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                   help="rotate frames clockwise (if the phone stream arrives sideways)")
    g.add_argument("--width", type=int, help="requested width (device sources only)")
    g.add_argument("--height", type=int, help="requested height (device sources only)")


def open_source(args: argparse.Namespace) -> FrameSource:
    """Open the camera from parsed args; on failure print the plain-language diagnosis and exit."""
    try:
        return FrameSource(args.source, rotate=args.rotate, width=args.width, height=args.height)
    except ConnectionError as e:
        sys.exit(f"\n{e}\n")
