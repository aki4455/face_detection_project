"""Person-wise split into train / val / test groups.

    python -m liveness.split                          # automatic (prepare runs this too)
    python -m liveness.split --test p07,gen02         # choose the held-out test people yourself
    python -m liveness.split --test p07 --val p06     # choices are remembered in data/split.json
    python -m liveness.split --reset                  # forget manual choices, split automatically

Every identity (the person whose FACE is shown, live or on a print/screen/video) goes to
exactly ONE group, together with all of its takes:
  train  the model learns from these people
  val    picks the best training epoch and the decision threshold
  test   untouched until the final evaluation: people the model has never seen,
         like the professor and the volunteers in the live test

Splitting by frame instead would put near-identical frames of one take into both train and
test, and the test score would measure memory instead of generalisation.

The automatic split tries a few thousand random assignments (fixed seed, so it is
reproducible) and keeps the one that best meets these goals, in order of importance:
every group contains every label that exists in the data (real + each attack type),
about 25% / 15% of the live people go to test / val, and the frame shares are close to
60 / 15 / 25 %.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

TARGET_FRACTION = {"train": 0.60, "val": 0.15, "test": 0.25}
MISSING_LABEL_PENALTY = {"train": 1000.0, "val": 30.0, "test": 100.0}
N_TRIALS = 5000
MIN_LIVE_PEOPLE = 3  # one live person per group at the very least


# ----------------------------------------------------------------------------- helpers
def parse_ids(text: str | None) -> list[str] | None:
    if text is None:
        return None
    return [t.strip().lower() for t in text.split(",") if t.strip()]


def identity_table(frames: pd.DataFrame) -> pd.DataFrame:
    """Frames per identity (rows) and label (columns)."""
    table = frames.pivot_table(index="person", columns="label", values="crop", aggfunc="count", fill_value=0)
    return table.reindex(columns=list(config.LABELS), fill_value=0).astype(int)


def live_targets(n_live: int) -> dict[str, int]:
    """How many people with live recordings go to each group."""
    test = max(1, round(0.25 * n_live))
    val = max(1, round(0.15 * n_live))
    return {"train": n_live - test - val, "val": val, "test": test}


def _score(onehot: np.ndarray, counts: np.ndarray, has_live: np.ndarray, present: np.ndarray,
           targets: dict[str, int]) -> float:
    """Lower is better. onehot: people x 3 groups, counts: people x labels."""
    per_group = onehot.T @ counts                       # groups x labels (frames)
    total = counts.sum()
    live_col = config.LABELS.index("real")
    score = 0.0
    for g, name in enumerate(config.SPLITS):
        missing = np.sum(present & (per_group[g] == 0))
        score += MISSING_LABEL_PENALTY[name] * missing
        n_live = int(onehot[has_live, g].sum())
        score += 10.0 * abs(n_live - targets[name])
        if n_live == 0:
            score += 1000.0
        # frame shares, separately for live and fake frames
        live_total, fake_total = counts[:, live_col].sum(), total - counts[:, live_col].sum()
        if live_total:
            score += 20.0 * abs(per_group[g, live_col] / live_total - TARGET_FRACTION[name])
        if fake_total:
            fake = per_group[g].sum() - per_group[g, live_col]
            score += 20.0 * abs(fake / fake_total - TARGET_FRACTION[name])
    return score


# ----------------------------------------------------------------------------- split
def make_split(frames: pd.DataFrame, test: list[str] | None = None, val: list[str] | None = None,
               seed: int = config.SEED) -> dict[str, list[str]]:
    """Assign every identity to train / val / test. Manually chosen people are kept fixed."""
    table = identity_table(frames)
    people = list(table.index)
    test, val = test or [], val or []
    unknown = sorted(set(test + val) - set(people))
    if unknown:
        raise ValueError(f"unknown people (no frames): {', '.join(unknown)}. Known: {', '.join(people)}")
    both = sorted(set(test) & set(val))
    if both:
        raise ValueError(f"in both --test and --val: {', '.join(both)}")

    counts = table.to_numpy(dtype=np.float64)
    has_live = counts[:, config.LABELS.index("real")] > 0
    n_live = int(has_live.sum())
    if n_live < MIN_LIVE_PEOPLE:
        raise ValueError(f"need at least {MIN_LIVE_PEOPLE} people with live recordings for a person-wise "
                         f"train/val/test split, found {n_live}")
    present = counts.sum(axis=0) > 0
    targets = live_targets(n_live)

    fixed = {p: "test" for p in test} | {p: "val" for p in val}
    free = [i for i, p in enumerate(people) if p not in fixed]
    base = np.zeros((len(people), len(config.SPLITS)))
    for i, p in enumerate(people):
        if p in fixed:
            base[i, config.SPLITS.index(fixed[p])] = 1

    rng = np.random.default_rng(seed)
    probs = np.array([TARGET_FRACTION[s] for s in config.SPLITS])
    best, best_score = None, np.inf
    for _ in range(N_TRIALS):
        onehot = base.copy()
        if free:
            choice = rng.choice(len(config.SPLITS), size=len(free), p=probs)
            onehot[free, choice] = 1
        s = _score(onehot, counts, has_live, present, targets)
        if s < best_score:
            best, best_score = onehot, s
    groups = {name: [p for i, p in enumerate(people) if best[i, g]] for g, name in enumerate(config.SPLITS)}
    check_disjoint(groups, people)
    return groups


def check_disjoint(groups: dict[str, list[str]], people: list[str] | None = None) -> None:
    """Fail loudly if one identity is in two groups (or, given `people`, in none)."""
    seen: dict[str, str] = {}
    for name, members in groups.items():
        for p in members:
            if p in seen:
                raise AssertionError(f"{p} is in both {seen[p]} and {name}")
            seen[p] = name
    if people is not None:
        missing = sorted(set(people) - set(seen))
        if missing:
            raise AssertionError(f"not assigned to any group: {', '.join(missing)}")


def save(groups: dict[str, list[str]], path: Path, manual: dict[str, list[str]], seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"created": datetime.now().isoformat(timespec="seconds"), "seed": seed,
            "manual": manual, "groups": groups}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load(path: Path = config.SPLIT_JSON) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python -m liveness.prepare  first")
    data = json.loads(path.read_text(encoding="utf-8"))
    check_disjoint(data["groups"])
    return data


def person_to_group(split_data: dict) -> dict[str, str]:
    return {p: g for g, members in split_data["groups"].items() for p in members}


# ----------------------------------------------------------------------------- report
def _md_table(df: pd.DataFrame, index_name: str) -> str:
    cols = [index_name] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row.tolist()]) + " |")
    return "\n".join(lines)


def stats_tables(frames: pd.DataFrame, groups: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(frames per group x label, frames per person x label with the group)."""
    owner = {p: g for g, members in groups.items() for p in members}
    df = frames.assign(group=frames["person"].map(owner))
    by_group = df.pivot_table(index="group", columns="label", values="crop", aggfunc="count", fill_value=0)
    by_group = by_group.reindex(index=list(config.SPLITS), columns=list(config.LABELS), fill_value=0).astype(int)
    by_group["fake"] = by_group[list(config.ATTACK_TYPES)].sum(axis=1)
    by_group["total"] = by_group["real"] + by_group["fake"]
    by_group["people"] = [len(groups[g]) for g in config.SPLITS]
    by_group["live people"] = [df.loc[(df["group"] == g) & (df["label"] == "real"), "person"].nunique()
                               for g in config.SPLITS]
    by_group.loc["all"] = by_group.sum(axis=0)
    by_person = identity_table(frames)
    by_person["total"] = by_person.sum(axis=1)
    by_person.insert(0, "group", [owner.get(p, "-") for p in by_person.index])
    order = {g: i for i, g in enumerate(config.SPLITS)}
    by_person = (by_person.assign(_order=by_person["group"].map(order))
                 .sort_values(["_order", "total"], ascending=[True, False]).drop(columns="_order"))
    return by_group, by_person


def split_warnings(by_group: pd.DataFrame) -> list[str]:
    warns = []
    present = [lab for lab in config.LABELS if by_group.loc["all", lab] > 0]
    for g in config.SPLITS:
        missing = [lab for lab in present if by_group.loc[g, lab] == 0]
        if missing:
            warns.append(f"{g} group has no {', '.join(missing)} frames: record them for one of "
                         f"{g}'s people, or move people with --test/--val")
    for lab in config.LABELS:
        if lab not in present:
            warns.append(f"no '{lab}' data at all yet")
    return warns


def report(frames: pd.DataFrame, split_data: dict, out_dir: Path | None = config.OUTPUTS_DIR) -> str:
    """Print the split statistics; save them as Markdown + CSV for the report."""
    groups = split_data["groups"]
    by_group, by_person = stats_tables(frames, groups)
    warns = split_warnings(by_group)
    real, fake = int(by_group.loc["all", "real"]), int(by_group.loc["all", "fake"])
    text = "\n".join([
        "# Data split (person-wise)", "",
        f"Created {split_data.get('created', '?')}, seed {split_data.get('seed', '?')}. "
        f"Manual choices: {split_data.get('manual') or 'none'}.", "",
        f"{real + fake} face crops: {real} real ({real / max(real + fake, 1):.0%}), {fake} fake.", "",
        "## Frames per group and label", "", _md_table(by_group, "group"), "",
        "## Frames per identity", "", _md_table(by_person, "identity"), "",
        "## People per group", "",
        *[f"- **{g}**: {', '.join(groups[g]) or '-'}" for g in config.SPLITS], "",
        *(["## Warnings", "", *[f"- {w}" for w in warns], ""] if warns else []),
    ])
    print(f"\nFRAMES per group and label\n{by_group.to_string()}\n")
    for g in config.SPLITS:
        print(f"  {g:5s}: {', '.join(groups[g]) or '-'}")
    for w in warns:
        print(f"  WARNING: {w}")
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "data_split.md").write_text(text, encoding="utf-8")
        by_person.to_csv(out_dir / "data_split_by_person.csv")
        by_group.to_csv(out_dir / "data_split_by_group.csv")
        print(f"\nSaved {out_dir / 'data_split.md'}")
    return text


def run(frames: pd.DataFrame, split_path: Path, test: list[str] | None, val: list[str] | None,
        reset: bool = False, seed: int = config.SEED, out_dir: Path | None = config.OUTPUTS_DIR) -> dict:
    """Split (re-using remembered manual choices unless reset), save, report."""
    manual = {"test": [], "val": []}
    if split_path.exists() and not reset:
        try:
            manual.update(json.loads(split_path.read_text(encoding="utf-8")).get("manual", {}))
        except (OSError, json.JSONDecodeError):
            pass
    # remembered choices whose data was deleted are dropped quietly; ids typed now must exist
    # (make_split rejects unknown ids, which catches typos like --test p7 instead of p07)
    people = set(frames["person"])
    for key in ("test", "val"):
        gone = [p for p in manual[key] if p not in people]
        if gone:
            print(f"  note: remembered {key} choice {', '.join(gone)} has no frames any more: dropped")
            manual[key] = [p for p in manual[key] if p in people]
    if test is not None:
        manual["test"] = test
    if val is not None:
        manual["val"] = val
    groups = make_split(frames, manual["test"], manual["val"], seed)
    save(groups, split_path, manual, seed)
    data = load(split_path)
    report(frames, data, out_dir)
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", help="comma-separated identities to hold out for the final test")
    ap.add_argument("--val", help="comma-separated identities for validation")
    ap.add_argument("--reset", action="store_true", help="forget remembered --test/--val choices")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--data-dir", type=Path, default=config.DATA_DIR,
                    help="folder with manifest.csv and split.json (default data/)")
    ap.add_argument("--outputs-dir", type=Path, default=config.OUTPUTS_DIR, help="where the statistics are saved")
    args = ap.parse_args()
    manifest = args.data_dir / config.MANIFEST_CSV.name
    if not manifest.exists():
        raise SystemExit(f"{manifest} not found: run  python -m liveness.prepare  first")
    frames = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    try:
        run(frames, args.data_dir / config.SPLIT_JSON.name, parse_ids(args.test), parse_ids(args.val),
            args.reset, args.seed, args.outputs_dir)
    except ValueError as e:
        raise SystemExit(f"Cannot split: {e}")


if __name__ == "__main__":
    main()
