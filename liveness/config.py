"""Project-wide settings shared by every script.

Everything that must be identical when collecting data, training and running the
live demo (labels, face-crop geometry, input size, normalisation) is defined here
once. If training and the demo prepared faces differently, the model would see a
different kind of picture in class than it was trained on and accuracy would drop.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"                  # PRIVATE (faces). Git-ignored, never published.
RAW_DIR = DATA_DIR / "raw"                # full phone frames: raw/<person>/<label>/<session>/*.jpg
CROPS_DIR = DATA_DIR / "crops"            # face crops cut from the raw frames (same layout as raw/)
MANIFEST_CSV = DATA_DIR / "manifest.csv"  # one row per crop: path, person, label, take, ...
SPLIT_JSON = DATA_DIR / "split.json"      # which person is in which group (train / val / test)
SPLITS = ("train", "val", "test")

MODELS_DIR = ROOT / "models"              # trained weights + face-detector model. Git-ignored.
RUNS_DIR = ROOT / "runs"                  # one folder per training run (logs, curves, checkpoints). Git-ignored.
OUTPUTS_DIR = ROOT / "outputs"            # data statistics and evaluation results. Git-ignored.
FIGURES_DIR = ROOT / "docs" / "figures"   # face-free figures for the README/report (committed)

# ----------------------------------------------------------------------------
# Labels
# ----------------------------------------------------------------------------
# What was in front of the camera. Only "real" is a live person; the other three
# are the attack types the assignment requires us to catch. We keep the attack
# type (instead of a plain fake/real flag) so we can report errors per attack type.
LABELS = ("real", "print", "screen", "replay")
ATTACK_TYPES = ("print", "screen", "replay")

LABEL_DESCRIPTIONS = {
    "real": "live person in front of the phone",
    "print": "face printed on paper, held up to the camera",
    "screen": "photo of a face shown on a phone/tablet/laptop screen",
    "replay": "video of a face played on a screen",
}


def is_live(label: str) -> int:
    """Binary target used by the model: 1 = REAL (live person), 0 = FAKE (any attack)."""
    return int(label == "real")


# ----------------------------------------------------------------------------
# Public data (CelebA-Spoof, imported by celeba_spoof.py)
# ----------------------------------------------------------------------------
# Public identities are named <prefix><CelebA-Spoof id>, e.g. cstr04930. The prefix fixes
# their group: people from CelebA-Spoof's own training part go to our train group, people
# from its test part (different people) to our val group. Public people NEVER go to our
# test group: the final test measures our own camera setup (iPhone + DroidCam), which is
# what the live demo uses.
PUBLIC_PREFIXES = {"cstr": "train", "csva": "val"}


def public_group(person: str) -> str | None:
    """The fixed group of a public identity, or None for our own people (p01, gen01, ...)."""
    for prefix, group in PUBLIC_PREFIXES.items():
        if person.startswith(prefix):
            return group
    return None


def is_public(person: str) -> bool:
    return public_group(person) is not None


# ----------------------------------------------------------------------------
# Face crop: identical for data collection, training and the live demo
# ----------------------------------------------------------------------------
# The detector returns a tight box around the face. We cut a larger SQUARE around
# it: side = CROP_SCALE x the longer side of the box. The extra margin keeps cues
# that sit around the face: paper edges, fingers holding a print, phone bezels,
# screen glare. Too large a margin would mostly add background, which the model
# could memorise instead of learning real-vs-fake cues.
CROP_SCALE = 1.8
MIN_FACE_PX = 60           # ignore faces whose box is smaller than this (too far away to judge)
DET_MIN_CONFIDENCE = 0.5   # face-detector confidence threshold

# ----------------------------------------------------------------------------
# Face detector: off-the-shelf MediaPipe BlazeFace (allowed by the assignment).
# It only FINDS the face; the REAL/FAKE decision is made by our own model.
# ----------------------------------------------------------------------------
# "short": tuned for faces within ~2 m of the camera (selfie distance), fastest.
# "full":  also finds smaller / farther faces (up to ~5 m), a little slower.
# We use "full": on a test clip of a moving face, short-range found the face in only
# 30/60 frames, full-range in 60/60, for ~4 ms instead of ~2 ms per frame on the CPU.
# A detector that drops faces makes the demo hesitate, so reliability wins.
# The two variants draw boxes of different size, so the choice is fixed here once:
# data collection and the demo must use the same detector (same crop).
_MP_MODELS = "https://storage.googleapis.com/mediapipe-models/face_detector"
DETECTOR_MODELS = {
    "short": ("blaze_face_short_range.tflite",
              f"{_MP_MODELS}/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"),
    "full": ("blaze_face_full_range.tflite",
             f"{_MP_MODELS}/blaze_face_full_range/float16/latest/blaze_face_full_range.tflite"),
}
DETECTOR = "full"
DETECTOR_DIR = MODELS_DIR / "detector"

# ----------------------------------------------------------------------------
# Model input
# ----------------------------------------------------------------------------
# ImageNet-pretrained networks expect 224x224 RGB, normalised with the ImageNet
# channel mean/std that they were originally trained with.
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SEED = 42
