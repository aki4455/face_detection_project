"""Overview of the collected raw data: frames and takes per person and label, plus warnings.

    python -m liveness.summary                 # everybody
    python -m liveness.summary --person p03    # one person

It counts what is actually on disk (data/raw/<person>/<label>/<take>/*.jpg), so deleting a
bad take folder is immediately reflected.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import config

MIN_PEOPLE = 6  # with fewer people, holding ~2 out for testing leaves too few to train on


def scan(raw_dir: Path = config.RAW_DIR) -> pd.DataFrame:
    """One row per take: person, label, take, frames, tag, source_kind."""
    rows = []
    if raw_dir.exists():
        for take_dir in sorted(raw_dir.glob("*/*/*")):
            if not take_dir.is_dir():
                continue
            person, label = take_dir.parent.parent.name, take_dir.parent.name
            if label not in config.LABELS:
                continue
            frames = sum(1 for p in take_dir.iterdir() if p.suffix.lower() == ".jpg")
            if frames == 0:
                continue
            meta = {}
            meta_path = take_dir / "take.json"
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    meta = {}
            rows.append({"person": person, "label": label, "take": take_dir.name, "frames": frames,
                         "tag": meta.get("tag", ""), "source_kind": meta.get("source_kind", "")})
    return pd.DataFrame(rows, columns=["person", "label", "take", "frames", "tag", "source_kind"])


def _pivot(df: pd.DataFrame, values: str, agg: str) -> pd.DataFrame:
    table = df.pivot_table(index="person", columns="label", values=values, aggfunc=agg, fill_value=0)
    table = table.reindex(columns=list(config.LABELS), fill_value=0)
    table["TOTAL"] = table.sum(axis=1)
    table.loc["TOTAL"] = table.sum(axis=0)
    return table.astype(int)


def warnings_for(df: pd.DataFrame) -> list[str]:
    """To-do list for OUR recordings (public CelebA-Spoof people are complete as imported)."""
    warns = []
    df = df[~df["person"].map(config.is_public)]
    for person, g in df.groupby("person"):
        missing = [lab for lab in config.LABELS if lab not in set(g["label"])]
        # extra fake-only identities (e.g. AI-generated faces "gen01") are not expected to have live data
        if person.startswith("gen"):
            missing = [m for m in missing if m != "real"]
        if missing:
            warns.append(f"{person}: nothing yet for {', '.join(missing)}")
    live_people = df.loc[df["label"] == "real", "person"].nunique()
    if live_people < MIN_PEOPLE:
        who = "person" if live_people == 1 else "people"
        warns.append(f"only {live_people} {who} with live recordings: aim for at least {MIN_PEOPLE} "
                     "(about 2 are held out for testing)")
    takes = df.groupby("label")["take"].count()
    for lab in config.LABELS:
        if takes.get(lab, 0) < 3:
            warns.append(f"only {takes.get(lab, 0)} take(s) of '{lab}': record more, with different devices/conditions")
    return warns


def print_summary(raw_dir: Path = config.RAW_DIR, person: str | None = None) -> pd.DataFrame:
    df = scan(raw_dir)
    if person:
        df = df[df["person"] == person]
    if df.empty:
        print(f"No data yet in {raw_dir}" + (f" for {person}" if person else ""))
        return df
    pd.set_option("display.width", 120)
    # public people: one row per group instead of one per person
    shown = df.assign(person=[f"CelebA-Spoof ({config.public_group(p)})" if config.is_public(p) else p
                              for p in df["person"]])
    print(f"\nFRAMES per person and label  ({raw_dir})")
    print(_pivot(shown, "frames", "sum").to_string())
    print("\nTAKES per person and label")
    print(_pivot(shown, "take", "count").to_string())

    total = int(df["frames"].sum())
    live = int(df.loc[df["label"] == "real", "frames"].sum())
    n_public = df.loc[df["person"].map(config.is_public), "person"].nunique()
    print(f"\n{total} frames, {len(df)} takes, {df['person'].nunique()} people"
          + (f" ({n_public} of them public)" if n_public else "") + " | "
          f"REAL {live} ({live / total:.0%})  FAKE {total - live} ({(total - live) / total:.0%})")
    warns = warnings_for(df) if not person else [w for w in warnings_for(df) if w.startswith(f"{person}:")]
    if warns:
        print("\nTo do:")
        for w in warns:
            print(f"  - {w}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--person", help="show one person only")
    ap.add_argument("--raw-dir", type=Path, default=config.RAW_DIR, help="raw data folder (default data/raw)")
    args = ap.parse_args()
    print_summary(args.raw_dir, args.person)


if __name__ == "__main__":
    main()
