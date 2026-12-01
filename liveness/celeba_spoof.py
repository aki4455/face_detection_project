"""Import a balanced sample of the public CelebA-Spoof dataset (read straight from its zip).

    python -m liveness.celeba_spoof --zip C:\\Users\\me\\Downloads\\CelebA_Spoof.zip
    python -m liveness.celeba_spoof --zip ... --train-people 1000 --val-people 250 --per-label 2
    python -m liveness.prepare --test p01,gen02 --rest-train      # then crop + split as usual

Why: only one outside person agreed to be recorded and we could not print photos, so our own
data has few faces and no printed attacks. CelebA-Spoof (Zhang et al., ECCV 2020; 10,177
celebrities, 625k images, non-commercial research licence) adds many different people, live
and spoofed, and labels every spoof with its type, so it maps onto our three labels:

    live                              -> real
    photo, poster, A4 (paper prints)  -> print
    PC, tablet, phone (screens)       -> screen
    paper-cut masks, 3D masks         -> not used (not one of the assignment's attack types)

How:
  * Only the label files and the chosen images are read from the zip; it is never unpacked.
  * People from CelebA-Spoof's training part become our train people (ids cstr<id>), people
    from its test part (different people) our val people (csva<id>). They never go to our test
    group, which is kept for our own camera data (see config.PUBLIC_PREFIXES).
  * People are picked evenly per fake sub-type (most people were spoofed with one medium only),
    and each brings live images too, so every face is seen both real and fake.
  * A few images per person and label: the variety comes from many people, not from many
    near-identical images of one person.
  * Images are saved as data/raw/<id>/<label>/celeba_<subtype>/<image>.jpg + take.json, exactly
    like our own takes, so prepare.py detects and crops them with the SAME detector and crop
    as the live demo (we do not use CelebA-Spoof's own face boxes).
  * Selection is seeded: re-running gives the same sample and skips images already saved.
  * Images whose folder (live/spoof) disagrees with their label file are skipped.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from . import config
from .collect import write_jpeg

LABEL_FILES = {"train": "metas/intra_test/train_label.json", "test": "metas/intra_test/test_label.json"}
OUR_GROUP = {"train": "train", "test": "val"}           # CelebA-Spoof part -> our group
SPOOF_TYPE, LIVE_FLAG = 40, 43                          # positions in the label vector (dataset README)
TYPES = {                                               # CelebA-Spoof spoof type -> (our label, sub-type)
    0: ("real", "live"),
    1: ("print", "photo"), 2: ("print", "poster"), 3: ("print", "a4"),
    7: ("screen", "pc"), 8: ("screen", "pad"), 9: ("screen", "phone"),
}
LICENSE = "CelebA-Spoof, non-commercial research use only (https://github.com/ZhangYuanhan-AI/CelebA-Spoof)"


def person_id(cs_part: str, cs_id: str) -> str:
    prefix = next(p for p, g in config.PUBLIC_PREFIXES.items() if g == OUR_GROUP[cs_part])
    return f"{prefix}{int(cs_id):05d}"


def read_labels(z: zipfile.ZipFile) -> pd.DataFrame:
    """One row per usable image: path, part, cs_id, label, subtype. Inconsistent rows dropped."""
    rows, dropped = [], 0
    for part, member in LABEL_FILES.items():
        for path, v in json.loads(z.read(member)).items():
            parts = path.split("/")                      # Data/<part>/<id>/<live|spoof>/<file>
            folder_live = parts[3] == "live"
            if folder_live != (v[LIVE_FLAG] == 0) or folder_live != (v[SPOOF_TYPE] == 0):
                dropped += 1
                continue
            if v[SPOOF_TYPE] in TYPES:
                label, sub = TYPES[v[SPOOF_TYPE]]
                rows.append((path, part, parts[2], label, sub))
    df = pd.DataFrame(rows, columns=["path", "part", "cs_id", "label", "subtype"])
    print(f"Label files: {len(df):,} usable images ({dropped:,} skipped: folder and label disagree; "
          "masks not used)")
    return df


def choose_people(df: pd.DataFrame, part: str, n: int, rng: np.random.Generator) -> list[str]:
    """n random people of one CelebA-Spoof part, spread evenly over the six fake sub-types.

    Most CelebA-Spoof people were spoofed with ONE medium only (e.g. only A4 prints, or only a
    phone screen), so people are picked for each sub-type in turn (photo, poster, A4, PC,
    tablet, phone): every sub-type gets about n/6 people. Each person must also have live
    images, so the same face is seen both real and fake (the model cannot use identity as a cue).
    """
    d = df[df["part"] == part]
    has_live = set(d.loc[d["label"] == "real", "cs_id"])
    subtypes = sorted(d.loc[d["label"] != "real", "subtype"].unique())
    pools = {}
    for s in subtypes:
        pools[s] = sorted((p for p in set(d.loc[d["subtype"] == s, "cs_id"]) if p in has_live), key=int)
        rng.shuffle(pools[s])
    chosen: list[str] = []
    seen: set[str] = set()
    while len(chosen) < n and any(pools.values()):
        for s in subtypes:
            while pools[s] and pools[s][-1] in seen:
                pools[s].pop()
            if pools[s] and len(chosen) < n:
                seen.add(pools[s][-1])
                chosen.append(pools[s].pop())
    if len(chosen) < n:
        print(f"  only {len(chosen)} suitable people in the {part} part; taking all of them")
    return sorted(chosen, key=int)


def pick_images(images: pd.DataFrame, k: int, rng: np.random.Generator) -> list[pd.Series]:
    """Up to k images, rotating over the sub-types (photo/poster/a4, pc/pad/phone)."""
    pools = [list(g.sample(frac=1, random_state=int(rng.integers(2**31))).itertuples(index=False))
             for _, g in images.groupby("subtype", sort=True)]
    rng.shuffle(pools)
    picked = []
    while len(picked) < k and any(pools):
        for pool in pools:
            if pool and len(picked) < k:
                picked.append(pool.pop())
    return picked


def select(df: pd.DataFrame, train_people: int, val_people: int, per_label: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    chosen = []
    for part, n in (("train", train_people), ("test", val_people)):
        people = choose_people(df, part, n, rng)
        sub = df[(df["part"] == part) & df["cs_id"].isin(set(people))]
        for (cs_id, label), images in sub.groupby(["cs_id", "label"], sort=True):
            for r in pick_images(images, per_label, rng):
                chosen.append({**r._asdict(), "person": person_id(part, cs_id)})
    return pd.DataFrame(chosen)


def save(z: zipfile.ZipFile, chosen: pd.DataFrame, raw_dir: Path) -> tuple[int, int, int]:
    """Write the chosen images as takes. Returns (new, already there, unreadable)."""
    new = existing = bad = 0
    for (person, label, subtype), rows in tqdm(chosen.groupby(["person", "label", "subtype"]),
                                               desc="saving images", unit="take"):
        take_dir = raw_dir / person / label / f"celeba_{subtype}"
        take_dir.mkdir(parents=True, exist_ok=True)
        for path in rows["path"]:
            out = take_dir / (Path(path).stem + ".jpg")
            if out.exists():
                existing += 1
                continue
            data = z.read(path)
            if path.lower().endswith((".jpg", ".jpeg")):
                out.write_bytes(data)                    # original bytes: no second JPEG compression
            else:                                        # PNG (CelebA-Spoof test part): one high-quality JPEG
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    bad += 1
                    continue
                write_jpeg(out, img)
            new += 1
        n_frames = sum(1 for p in take_dir.iterdir() if p.suffix == ".jpg")
        meta = {"take": take_dir.name, "person": person, "label": label, "is_live": config.is_live(label),
                "tag": subtype, "source": f"CelebA-Spoof {rows['part'].iloc[0]} part, id {rows['cs_id'].iloc[0]}",
                "source_kind": "public", "license": LICENSE, "n_frames": n_frames,
                "imported": datetime.now().isoformat(timespec="seconds")}
        (take_dir / "take.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return new, existing, bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, required=True, help="the downloaded CelebA_Spoof.zip")
    ap.add_argument("--train-people", type=int, default=1000, help="people from the training part -> our train")
    ap.add_argument("--val-people", type=int, default=250, help="people from the test part -> our val")
    ap.add_argument("--per-label", type=int, default=2, help="images per person and label (default 2)")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--raw-dir", type=Path, default=config.RAW_DIR, help="where to save (default data/raw)")
    args = ap.parse_args()
    if not args.zip.exists():
        raise SystemExit(f"{args.zip} not found")

    with zipfile.ZipFile(args.zip) as z:
        df = read_labels(z)
        chosen = select(df, args.train_people, args.val_people, args.per_label, args.seed)
        new, existing, bad = save(z, chosen, args.raw_dir)

    table = chosen.assign(group=chosen["person"].map(config.public_group))
    counts = table.pivot_table(index="group", columns="label", values="path", aggfunc="count", fill_value=0)
    counts["people"] = table.groupby("group")["person"].nunique()
    print(f"\nSelected {len(chosen):,} images: {new:,} saved, {existing:,} already there"
          + (f", {bad} unreadable" if bad else ""))
    print(counts.to_string())
    print("\nSub-types:", table.groupby(["label", "subtype"]).size().to_dict())
    print("\nNext: python -m liveness.prepare   (crops the faces with our detector and updates the split)")


if __name__ == "__main__":
    main()
