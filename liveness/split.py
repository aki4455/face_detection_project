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

Public people (CelebA-Spoof, ids cstr... / csva...) are not part of that search: their group
is fixed (train / val, see config.PUBLIC_PREFIXES) and they are never put in test. The search
then only places our OWN people, and the people/frame-share goals are about our own data.

    python -m liveness.split --test p01,gen02 --rest-train   # every other own person -> train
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


def add_rest_train_arg(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--rest-train", action=argparse.BooleanOptionalAction, default=None,
                    help="put every own person not chosen with --test/--val into train (remembered; "
                         "--no-rest-train switches it off)")


def identity_table(frames: pd.DataFrame) -> pd.DataFrame:
    """Frames per identity (rows) and label (columns)."""
    table = frames.pivot_table(index="person", columns="label", values="crop", aggfunc="count", fill_value=0)
    return table.reindex(columns=list(config.LABELS), fill_value=0).astype(int)


def live_targets(n_live: int, covered: frozenset[str] = frozenset()) -> dict[str, int]:
    """How many of OUR people with live recordings go to each group.

    `covered` = groups that already get live people from the public data: there, own live
    people are welcome but not required. Test is never covered (no public data in test).
    """
    test = max(1, round(0.25 * n_live))
    val = round(0.15 * n_live) if "val" in covered else max(1, round(0.15 * n_live))
    val = min(val, n_live - test)                       # very few people: the test group comes first
    return {"train": n_live - test - val, "val": val, "test": test}


def _score(onehot: np.ndarray, counts: np.ndarray, has_live: np.ndarray, own: np.ndarray,
           present: np.ndarray, targets: dict[str, int], covered: frozenset[str]) -> float:
    """Lower is better. onehot: people x 3 groups, counts: people x labels, own: our people (not public).

    Label coverage counts everybody; the people and frame-share goals count our own people only
    (the public people's groups are fixed anyway).
    """
    per_group = onehot.T @ counts                       # groups x labels (frames), everybody
    own_group = onehot[own].T @ counts[own]             # groups x labels, our own people
    live_col = config.LABELS.index("real")
    live_total = counts[own, live_col].sum()
    fake_total = counts[own].sum() - live_total
    score = 0.0
    for g, name in enumerate(config.SPLITS):
        missing = np.sum(present & (per_group[g] == 0))
        score += MISSING_LABEL_PENALTY[name] * missing
        n_live = int(onehot[has_live & own, g].sum())
        score += 10.0 * abs(n_live - targets[name])
        if n_live == 0 and name not in covered:
            score += 1000.0
        # frame shares, separately for live and fake frames
        if live_total:
            score += 20.0 * abs(own_group[g, live_col] / live_total - TARGET_FRACTION[name])
        if fake_total:
            fake = own_group[g].sum() - own_group[g, live_col]
            score += 20.0 * abs(fake / fake_total - TARGET_FRACTION[name])
    return score


# ----------------------------------------------------------------------------- split
def make_split(frames: pd.DataFrame, test: list[str] | None = None, val: list[str] | None = None,
               seed: int = config.SEED, rest_to_train: bool = False) -> dict[str, list[str]]:
    """Assign every identity to train / val / test.

    Kept fixed: manually chosen people, public people (their own group), and with
    `rest_to_train` every other own person (-> train). The rest is placed by random search.
    """
    table = identity_table(frames)
    people = list(table.index)
    test, val = test or [], val or []
    own_people = [p for p in people if not config.is_public(p)]
    unknown = sorted(set(test + val) - set(people))
    if unknown:
        raise ValueError(f"unknown people (no frames): {', '.join(unknown)}. Known: {', '.join(own_people)}"
                         + (" (+ public people)" if len(own_people) < len(people) else ""))
    public_chosen = sorted(p for p in test + val if config.is_public(p))
    if public_chosen:
        raise ValueError(f"public people have a fixed group and cannot be chosen with --test/--val: "
                         f"{', '.join(public_chosen)}")
    both = sorted(set(test) & set(val))
    if both:
        raise ValueError(f"in both --test and --val: {', '.join(both)}")

    counts = table.to_numpy(dtype=np.float64)
    has_live = counts[:, config.LABELS.index("real")] > 0
    own = np.array([not config.is_public(p) for p in people])
    n_live = int(has_live.sum())
    if n_live < MIN_LIVE_PEOPLE:
        raise ValueError(f"need at least {MIN_LIVE_PEOPLE} people with live recordings for a person-wise "
                         f"train/val/test split, found {n_live}")
    if not (has_live & own).any():
        raise ValueError("none of our own people has live recordings: the test group (own camera data "
                         "only) would have no real faces")
    present = counts.sum(axis=0) > 0
    covered = frozenset(config.public_group(p) for p, live in zip(people, has_live) if live and config.is_public(p))
    targets = live_targets(int((has_live & own).sum()), covered)

    fixed = {p: "test" for p in test} | {p: "val" for p in val}
    fixed |= {p: config.public_group(p) for p in people if config.is_public(p)}
    if rest_to_train:
        fixed |= {p: "train" for p in own_people if p not in fixed}
    free = [i for i, p in enumerate(people) if p not in fixed]
    base = np.zeros((len(people), len(config.SPLITS)))
    for i, p in enumerate(people):
        if p in fixed:
            base[i, config.SPLITS.index(fixed[p])] = 1

    rng = np.random.default_rng(seed)
    probs = np.array([TARGET_FRACTION[s] for s in config.SPLITS])
    best, best_score = None, np.inf
    for _ in range(N_TRIALS if free else 1):
        onehot = base.copy()
        if free:
            choice = rng.choice(len(config.SPLITS), size=len(free), p=probs)
            onehot[free, choice] = 1
        s = _score(onehot, counts, has_live, own, present, targets, covered)
        if s < best_score:
            best, best_score = onehot, s
    groups = {name: [p for i, p in enumerate(people) if best[i, g]] for g, name in enumerate(config.SPLITS)}
    check_disjoint(groups, people)
    check_public_groups(groups)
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


def check_public_groups(groups: dict[str, list[str]]) -> None:
    """Fail loudly if a public person is outside its fixed group (above all: in test)."""
    wrong = [f"{p} in {g}" for g, members in groups.items() for p in members
             if config.is_public(p) and config.public_group(p) != g]
    if wrong:
        raise AssertionError(f"public people outside their fixed group: {', '.join(wrong[:10])}")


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
    check_public_groups(data["groups"])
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


PUBLIC_NAME = "CelebA-Spoof"


def _label_table(df: pd.DataFrame, index: str, rows: list) -> pd.DataFrame:
    """Frames per <index> x label, plus fake / total / people / live people columns."""
    t = df.pivot_table(index=index, columns="label", values="crop", aggfunc="count", fill_value=0)
    t = t.reindex(index=rows, columns=list(config.LABELS), fill_value=0).astype(int)
    t["fake"] = t[list(config.ATTACK_TYPES)].sum(axis=1)
    t["total"] = t["real"] + t["fake"]
    t["people"] = [df.loc[df[index] == r, "person"].nunique() for r in rows]
    t["live people"] = [df.loc[(df[index] == r) & (df["label"] == "real"), "person"].nunique() for r in rows]
    return t


def stats_tables(frames: pd.DataFrame, groups: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame,
                                                                                pd.DataFrame]:
    """(per group x label, per identity x label with the group, per group and source x label).

    Our own people get one row each in the identity table; public people one row per group.
    """
    owner = {p: g for g, members in groups.items() for p in members}
    df = frames.assign(group=frames["person"].map(owner),
                       source=np.where(frames["person"].map(config.is_public), "public", "own"))
    by_group = _label_table(df, "group", list(config.SPLITS))
    by_group.loc["all"] = by_group.sum(axis=0)

    df["group_source"] = df["group"] + " / " + df["source"]
    rows = [f"{g} / {s}" for g in config.SPLITS for s in ("own", "public") if (df["group_source"] == f"{g} / {s}").any()]
    by_source = _label_table(df, "group_source", rows)

    df["identity"] = np.where(df["source"] == "public", PUBLIC_NAME + " (" + df["group"] + ")", df["person"])
    by_person = identity_table(df.assign(person=df["identity"]))
    by_person["total"] = by_person.sum(axis=1)
    by_person.insert(0, "people", [df.loc[df["identity"] == i, "person"].nunique() for i in by_person.index])
    by_person.insert(0, "group", [df.loc[df["identity"] == i, "group"].iloc[0] for i in by_person.index])
    order = {g: i for i, g in enumerate(config.SPLITS)}
    by_person = (by_person.assign(_order=by_person["group"].map(order).fillna(len(order)))
                 .sort_values(["_order", "total"], ascending=[True, False]).drop(columns="_order"))
    return by_group, by_person, by_source


def _people_line(members: list[str]) -> str:
    own = [p for p in members if not config.is_public(p)]
    n_public = len(members) - len(own)
    text = ", ".join(own) or "-"
    return text + (f" + {n_public} {PUBLIC_NAME} people" if n_public else "")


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
    by_group, by_person, by_source = stats_tables(frames, groups)
    warns = split_warnings(by_group)
    real, fake = int(by_group.loc["all", "real"]), int(by_group.loc["all", "fake"])
    has_public = frames["person"].map(config.is_public).any()
    text = "\n".join([
        "# Data split (person-wise)", "",
        f"Created {split_data.get('created', '?')}, seed {split_data.get('seed', '?')}. "
        f"Manual choices: {split_data.get('manual') or 'none'}.", "",
        f"{real + fake} face crops: {real} real ({real / max(real + fake, 1):.0%}), {fake} fake.", "",
        "## Frames per group and label", "", _md_table(by_group, "group"), "",
        *(["## Own vs public data", "",
           f"own = recorded with our phone camera; public = {PUBLIC_NAME} (train and val only, never test).", "",
           _md_table(by_source, "group / source"), ""] if has_public else []),
        "## Frames per identity", "", _md_table(by_person, "identity"), "",
        "## People per group", "",
        *[f"- **{g}**: {_people_line(groups[g])}" for g in config.SPLITS], "",
        *(["## Warnings", "", *[f"- {w}" for w in warns], ""] if warns else []),
    ])
    print(f"\nFRAMES per group and label\n{by_group.to_string()}\n")
    if has_public:
        print(f"OWN vs PUBLIC\n{by_source.to_string()}\n")
    for g in config.SPLITS:
        print(f"  {g:5s}: {_people_line(groups[g])}")
    for w in warns:
        print(f"  WARNING: {w}")
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "data_split.md").write_text(text, encoding="utf-8")
        by_person.to_csv(out_dir / "data_split_by_person.csv")
        by_group.to_csv(out_dir / "data_split_by_group.csv")
        by_source.to_csv(out_dir / "data_split_by_source.csv")
        print(f"\nSaved {out_dir / 'data_split.md'}")
    return text


def run(frames: pd.DataFrame, split_path: Path, test: list[str] | None, val: list[str] | None,
        reset: bool = False, seed: int = config.SEED, out_dir: Path | None = config.OUTPUTS_DIR,
        rest_to_train: bool | None = None) -> dict:
    """Split (re-using remembered manual choices unless reset), save, report.

    test / val / rest_to_train = None keep the remembered choice."""
    manual = {"test": [], "val": [], "rest_to_train": False}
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
    if rest_to_train is not None:
        manual["rest_to_train"] = rest_to_train
    groups = make_split(frames, manual["test"], manual["val"], seed, bool(manual["rest_to_train"]))
    save(groups, split_path, manual, seed)
    data = load(split_path)
    report(frames, data, out_dir)
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", help="comma-separated identities to hold out for the final test")
    ap.add_argument("--val", help="comma-separated identities for validation")
    ap.add_argument("--reset", action="store_true", help="forget remembered --test/--val choices")
    add_rest_train_arg(ap)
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
            args.reset, args.seed, args.outputs_dir, args.rest_train)
    except ValueError as e:
        raise SystemExit(f"Cannot split: {e}")


if __name__ == "__main__":
    main()
