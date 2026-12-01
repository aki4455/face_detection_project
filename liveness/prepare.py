"""Cut the face crops for training from the raw frames, then split the people.

    python -m liveness.prepare                      # crop new frames + person-wise split
    python -m liveness.prepare --test p07,gen02     # choose the held-out test people yourself
    python -m liveness.prepare --test p01,gen02 --rest-train   # ... and every other own person -> train
    python -m liveness.prepare --force              # re-crop everything

For every raw frame data/raw/<person>/<label>/<take>/<n>.jpg the face is detected again and
cut out with face.crop_face(), the same function the live demo uses, then saved as
data/crops/<person>/<label>/<take>/<n>.jpg (224x224). data/manifest.csv gets one row per crop.

A frame is skipped by the same rule as during recording: exactly one face, big enough.
Already cut frames are reused, so after recording more takes only the new frames are processed.
If the crop settings in config.py change (margin, size, detector), everything is re-cropped
automatically, so the crops always match what the demo will produce.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from . import config, split
from .collect import imread_any, pick_face, write_jpeg
from .face import FaceDetector, crop_face
from .summary import scan

MANIFEST_COLUMNS = ["crop", "raw", "person", "label", "live", "take", "tag", "source_kind",
                    "face_px", "det_score"]
PARAMS_FILE = "params.json"


def crop_params() -> dict:
    """Everything that changes what a crop looks like. Stored next to the crops."""
    return {"crop_scale": config.CROP_SCALE, "img_size": config.IMG_SIZE, "detector": config.DETECTOR,
            "min_face_px": config.MIN_FACE_PX, "det_min_confidence": config.DET_MIN_CONFIDENCE}


def _skip_reason(reason: str) -> str:
    if reason.startswith("face too small"):
        return "face too small"
    if "faces in view" in reason:
        return "several faces"
    return reason


def _remove_orphans(crops_dir: Path, keep: set[str]) -> int:
    """Delete crops whose raw frame no longer exists (e.g. a deleted take)."""
    removed = 0
    for p in crops_dir.rglob("*.jpg"):
        if p.relative_to(crops_dir).as_posix() not in keep:
            p.unlink()
            removed += 1
    for d in sorted((d for d in crops_dir.rglob("*") if d.is_dir()), key=lambda d: len(d.parts), reverse=True):
        if not any(d.iterdir()):
            d.rmdir()
    return removed


def prepare(raw_dir: Path, crops_dir: Path, manifest_path: Path, force: bool = False) -> pd.DataFrame:
    """Crop all raw frames that are not cropped yet; write and return the manifest."""
    params = crop_params()
    params_path = crops_dir / PARAMS_FILE
    if not force and params_path.exists():
        old_params = json.loads(params_path.read_text(encoding="utf-8"))
        if old_params != params:
            print(f"Crop settings changed ({old_params} -> {params}): re-cropping everything")
            force = True
    old_rows = {}
    if not force and manifest_path.exists():
        old = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
        old_rows = {r["raw"]: r for r in old.to_dict("records")}

    rows, todo = [], []
    for t in scan(raw_dir).itertuples(index=False):
        take_dir = raw_dir / t.person / t.label / t.take
        for img in sorted(p for p in take_dir.iterdir() if p.suffix.lower() == ".jpg"):
            raw_rel = img.relative_to(raw_dir).as_posix()
            crop_rel = Path(raw_rel).with_suffix(".jpg").as_posix()
            base = {"crop": crop_rel, "raw": raw_rel, "person": t.person, "label": t.label,
                    "live": config.is_live(t.label), "take": t.take, "tag": t.tag, "source_kind": t.source_kind}
            prev, crop_path = old_rows.get(raw_rel), crops_dir / crop_rel
            if prev is not None and crop_path.exists() and crop_path.stat().st_mtime >= img.stat().st_mtime:
                rows.append({**base, "face_px": prev["face_px"], "det_score": prev["det_score"]})
            else:
                todo.append((img, base))

    skipped: Counter = Counter()
    if todo:
        t0 = time.perf_counter()
        with FaceDetector() as detector:
            for img, base in tqdm(todo, desc="cropping faces", unit="frame"):
                frame = imread_any(img)
                if frame is None:
                    skipped["unreadable file"] += 1
                    continue
                face, _, reason = pick_face(detector, frame)
                if face is None:
                    skipped[_skip_reason(reason)] += 1
                    continue
                out = crops_dir / base["crop"]
                out.parent.mkdir(parents=True, exist_ok=True)
                write_jpeg(out, crop_face(frame, face))
                rows.append({**base, "face_px": face.size, "det_score": round(face.score, 3)})
        dt = time.perf_counter() - t0
        # skipped frames are not in the manifest, so they are checked again on every run
        print(f"Checked {len(todo)} frames in {dt:.0f} s ({1000 * dt / len(todo):.0f} ms/frame): "
              f"{len(todo) - sum(skipped.values())} cropped, {sum(skipped.values())} skipped")

    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS).sort_values("crop").reset_index(drop=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    removed = _remove_orphans(crops_dir, set(manifest["crop"]))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    params_path.write_text(json.dumps(params, indent=2), encoding="utf-8")

    new = len(todo) - sum(skipped.values())
    print(f"{len(manifest)} face crops in {manifest_path} ({len(rows) - new} reused, {new} new"
          + (f", {removed} stale crops removed" if removed else "") + ")")
    if skipped:
        print("Skipped frames: " + ", ".join(f"{n} {why}" for why, n in skipped.most_common()))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", help="comma-separated identities to hold out for the final test (remembered)")
    ap.add_argument("--val", help="comma-separated identities for validation (remembered)")
    ap.add_argument("--reset", action="store_true", help="forget remembered --test/--val choices")
    split.add_rest_train_arg(ap)
    ap.add_argument("--force", action="store_true", help="re-crop every frame")
    ap.add_argument("--data-dir", type=Path, default=config.DATA_DIR,
                    help="folder with raw/; crops/, manifest.csv and split.json are written there (default data/)")
    ap.add_argument("--outputs-dir", type=Path, default=config.OUTPUTS_DIR, help="where the statistics are saved")
    args = ap.parse_args()

    raw_dir = args.data_dir / config.RAW_DIR.name
    if not raw_dir.exists():
        raise SystemExit(f"{raw_dir} not found: record data first (python -m liveness.collect)")
    manifest = prepare(raw_dir, args.data_dir / config.CROPS_DIR.name,
                       args.data_dir / config.MANIFEST_CSV.name, args.force)
    if manifest.empty:
        raise SystemExit("No face crops: nothing to split")
    try:
        split.run(manifest.astype(str), args.data_dir / config.SPLIT_JSON.name, split.parse_ids(args.test),
                  split.parse_ids(args.val), args.reset, config.SEED, args.outputs_dir, args.rest_train)
    except ValueError as e:
        print(f"\nSplit not made yet: {e}")


if __name__ == "__main__":
    main()
