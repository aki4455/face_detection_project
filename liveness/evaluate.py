"""Final evaluation on the held-out test people, with the decision threshold chosen on validation.

    python -m liveness.evaluate                        # models/liveness.pt, CPU
    python -m liveness.evaluate --model runs/<run>/best.pt --no-write-threshold

1. Scores (probability of REAL) for every frame of the val and test people.
2. Threshold, chosen on the VALIDATION people only (the test people stay untouched):
   the threshold that minimises the bank's expected cost

        cost = 3 x APCER_worst + 1 x BPCER

   APCER_worst = the share of fakes accepted, for the attack type that gets through most
   often (ISO/IEC 30107-3 reports the worst attack type, because an attacker picks the one
   that works). The 3 : 1 weighting is the bank's view: a fake accepted is fraud on a
   customer's account; a real customer rejected only has to try again. But a bank also
   cannot reject most of its customers, so only thresholds with val BPCER <= 20% compete
   (otherwise "reject everybody" would win for a weak model). Between equally good
   thresholds the middle one is taken, to keep a margin on both sides.
3. On the TEST people at that threshold: APCER per attack type, BPCER, ACER, AUC, the
   confusion matrix, errors for every threshold, per-identity and per-take results (a take
   = one recording; its mean score is close to what the demo decides from ~1 s of frames).
4. The worst mistakes are copied to outputs/failures/ (git-ignored: they are faces) for the
   report's "what fools the model" section.
5. The chosen threshold is written into the model file, so the demo uses it.

Writes outputs/evaluation.md (+ .json, scores.csv), docs/figures/confusion_matrix.png and
docs/figures/error_vs_threshold.png.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import config, plots
from .data import CropDataset, build_transform, load_frames
from .metrics import auc, sigmoid
from .model import load_checkpoint, predict
from .train import LIVENESS_MODEL, resolve_device

COST_FALSE_ACCEPT = 3.0   # a fake accepted as REAL: fraud
COST_FALSE_REJECT = 1.0   # a real customer rejected: has to try again
MAX_BPCER = 0.20          # ... but a bank cannot turn away more than 1 in 5 real customers
GRID = np.round(np.linspace(0.0, 1.0, 1001), 3)
N_FAILURES = 12


# ----------------------------------------------------------------------------- metrics
def rates(df: pd.DataFrame, t: float) -> dict[str, float]:
    """APCER per attack type, APCER over all fakes, worst-type APCER, BPCER, ACER at threshold t."""
    accepted = df["score"] >= t
    live = df["live"] == 1
    out = {}
    for a in config.ATTACK_TYPES:
        m = df["label"] == a
        if m.any():
            out[f"apcer_{a}"] = float(accepted[m].mean())
    present = [out[k] for k in out]
    out["apcer"] = float(accepted[~live].mean()) if (~live).any() else float("nan")
    out["apcer_worst"] = max(present) if present else float("nan")
    out["bpcer"] = float((~accepted[live]).mean()) if live.any() else float("nan")
    out["acer"] = (out["apcer_worst"] + out["bpcer"]) / 2       # ISO: worst attack type
    out["acc"] = float((accepted == live).mean())
    return out


def sweep(df: pd.DataFrame) -> pd.DataFrame:
    """Error rates for every threshold of the grid."""
    rows = [{"threshold": t, **rates(df, t)} for t in GRID]
    return pd.DataFrame(rows)


def choose_threshold(val_curve: pd.DataFrame, where: str = "the val people") -> tuple[float, dict]:
    """Bank rule: lowest cost among thresholds that keep BPCER <= MAX_BPCER (on the given scores)."""
    cost = COST_FALSE_ACCEPT * val_curve["apcer_worst"] + COST_FALSE_REJECT * val_curve["bpcer"]
    usable = val_curve["bpcer"] <= MAX_BPCER + 1e-9
    capped = bool(usable.any())
    if not capped:
        print(f"WARNING: no threshold keeps val BPCER <= {MAX_BPCER:.0%}: using the lowest cost without that limit")
        usable[:] = True
    best = cost[usable].min()
    ties = val_curve.loc[usable & np.isclose(cost, best), "threshold"].to_numpy()
    t = float(ties[len(ties) // 2])                              # middle of the optimal range
    eer_i = int((val_curve["apcer"] - val_curve["bpcer"]).abs().idxmin())
    rule = {"rule": f"min {COST_FALSE_ACCEPT:g} x APCER_worst + {COST_FALSE_REJECT:g} x BPCER on {where}"
                    + (f", with BPCER <= {MAX_BPCER:.0%}" if capped else " (BPCER limit not reachable)"),
            "val_cost": float(best), "optimal_range": [float(ties.min()), float(ties.max())],
            "eer_threshold_val": float(val_curve.at[eer_i, "threshold"])}
    return t, rule


def confusion(df: pd.DataFrame, t: float) -> pd.DataFrame:
    """Rows: what was shown (real + attack types present); columns: the decision."""
    decided = np.where(df["score"] >= t, "accepted as REAL", "rejected as FAKE")
    table = pd.crosstab(df["label"], decided).reindex(
        index=[lab for lab in config.LABELS if (df["label"] == lab).any()],
        columns=["accepted as REAL", "rejected as FAKE"], fill_value=0)
    table.index.name, table.columns.name = None, None
    return table


def per_take(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["person", "label", "take"], as_index=False).agg(score=("score", "mean"), frames=("score", "size"),
                                                                   live=("live", "first"))
    return g


def per_identity(df: pd.DataFrame, t: float) -> pd.DataFrame:
    df = df.assign(accepted=df["score"] >= t)
    g = df.groupby(["person", "label"]).agg(frames=("score", "size"), mean_score=("score", "mean"),
                                            accepted_as_real=("accepted", "mean"))
    return g.round(3)


# ----------------------------------------------------------------------------- outputs
def _fmt(x: float) -> str:
    return "-" if x != x else f"{x:.1%}"                         # NaN -> "-"


def _md(df: pd.DataFrame, index: bool = True) -> str:
    cols = ([df.index.name or ""] if index else []) + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join(([str(idx)] if index else []) + [str(v) for v in row.tolist()]) + " |")
    return "\n".join(lines)


def save_failures(test: pd.DataFrame, t: float, crops_dir: Path, out_dir: Path, n: int = N_FAILURES) -> pd.DataFrame:
    """Copy the most confident mistakes (fakes with the highest score, reals with the lowest)."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    fa = test[(test["live"] == 0) & (test["score"] >= t)].sort_values("score", ascending=False).head(n)
    fr = test[(test["live"] == 1) & (test["score"] < t)].sort_values("score").head(n)
    rows = []
    for kind, part in (("false_accept", fa), ("false_reject", fr)):
        for i, r in enumerate(part.itertuples(index=False), 1):
            name = f"{kind}_{i:02d}_{r.label}_{r.person}_score{r.score:.2f}.jpg"
            shutil.copy2(crops_dir / r.crop, out_dir / name)
            rows.append({"file": name, "kind": kind, "person": r.person, "label": r.label, "take": r.take,
                         "tag": r.tag, "score": round(float(r.score), 4), "crop": r.crop})
    table = pd.DataFrame(rows, columns=["file", "kind", "person", "label", "take", "tag", "score", "crop"])
    table.to_csv(out_dir / "failures.csv", index=False)
    if rows:   # one contact sheet per kind, for a quick look (stays in the git-ignored outputs/)
        for kind in ("false_accept", "false_reject"):
            files = [out_dir / f for f in table.loc[table["kind"] == kind, "file"]]
            if files:
                tiles = [cv2.resize(cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR), (160, 160))
                         for f in files]
                while len(tiles) % 4:
                    tiles.append(np.full_like(tiles[0], 255))
                sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
                ok, buf = cv2.imencode(".jpg", sheet)
                if ok:
                    (out_dir / f"sheet_{kind}.jpg").write_bytes(buf.tobytes())
    return table


def write_threshold(model_path: Path, t: float, rule: dict, summary: dict) -> None:
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    ckpt["threshold"] = t
    ckpt["threshold_rule"] = rule
    ckpt["evaluation"] = summary
    tmp = model_path.with_suffix(".part")
    torch.save(ckpt, tmp)
    tmp.replace(model_path)


def check_unseen(train_groups: dict | None, frames: pd.DataFrame) -> None:
    """The val/test people must not have been training people of this model (e.g. after a re-split)."""
    if not train_groups:
        print("WARNING: the model file does not record its training split: cannot check for leakage")
        return
    trained_on = set(train_groups.get("train", []))
    leaked = sorted(set(frames.loc[frames["split"].isin(["val", "test"]), "person"]) & trained_on)
    if leaked:
        raise SystemExit(f"These val/test people were TRAINING people of this model: {', '.join(leaked[:10])}. "
                         "The split changed after training: train again (python -m liveness.train).")


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=config.MODELS_DIR / LIVENESS_MODEL)
    ap.add_argument("--device", default="cpu", help="cpu (default), cuda or auto")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    ap.add_argument("--outputs-dir", type=Path, default=config.OUTPUTS_DIR)
    ap.add_argument("--figures-dir", type=Path, default=config.FIGURES_DIR)
    ap.add_argument("--no-write-threshold", action="store_true", help="do not store the threshold in the model file")
    args = ap.parse_args()

    device = resolve_device(args.device)
    model, ckpt = load_checkpoint(args.model, device)
    frames = load_frames(args.data_dir)
    check_unseen(ckpt.get("split"), frames)
    crops = args.data_dir / config.CROPS_DIR.name

    scored = {}
    for group in ("val", "test"):
        df = frames[frames["split"] == group].reset_index(drop=True)
        if df.empty or df["live"].nunique() < 2:
            raise SystemExit(f"The {group} group needs both real and fake frames")
        dl = DataLoader(CropDataset(df, build_transform(False), crops), batch_size=args.batch_size,
                        num_workers=args.workers, shuffle=False)
        logits, _, idx = predict(model, dl, device)
        df.loc[idx, "score"] = sigmoid(logits)
        scored[group] = df
        print(f"{group}: scored {len(df)} frames of {df['person'].nunique()} identities")
    val, test = scored["val"], scored["test"]

    val_curve, test_curve = sweep(val), sweep(test)
    t, rule = choose_threshold(val_curve)
    at = {"val": rates(val, t), "test": rates(test, t)}
    test_auc, val_auc = auc(test["score"], test["live"]), auc(val["score"], val["live"])

    # thresholds compared on the test people (all chosen without looking at the test people)
    candidates = {"0.5 (default)": 0.5, f"equal error on val ({rule['eer_threshold_val']:.2f})": rule["eer_threshold_val"],
                  f"bank rule on val ({t:.2f}) - CHOSEN": t}
    thr_table = pd.DataFrame([{"threshold": name, **{k: _fmt(v) for k, v in rates(test, v_).items()
                                                      if k.startswith(("apcer", "bpcer", "acer"))}}
                              for name, v_ in candidates.items()]).set_index("threshold")

    takes = per_take(test)
    take_rates = rates(takes, t)
    cm = confusion(test, t)
    ident = per_identity(test, t)

    out = args.outputs_dir
    out.mkdir(parents=True, exist_ok=True)
    fails = save_failures(test, t, crops, out / "failures")
    pd.concat([val.assign(group="val"), test.assign(group="test")])[
        ["group", "crop", "person", "label", "live", "take", "tag", "score"]].to_csv(out / "scores.csv", index=False)
    figs = {}
    if args.figures_dir is not None:
        figs["confusion"] = plots.confusion_matrix(
            cm, args.figures_dir / "confusion_matrix.png",
            title=f"Test people, threshold {t:.2f}: {len(test)} frames")
        figs["curves"] = plots.error_curves(
            {"Validation people (threshold chosen here)": val_curve, "Test people (never seen)": test_curve}, t,
            args.figures_dir / "error_vs_threshold.png")

    summary = {"created": datetime.now().isoformat(timespec="seconds"), "model": str(args.model),
               "model_run": ckpt.get("run"), "threshold": t, "threshold_rule": rule,
               "val": {**at["val"], "auc": val_auc, "frames": len(val), "identities": int(val["person"].nunique())},
               "test": {**at["test"], "auc": test_auc, "frames": len(test), "identities": int(test["person"].nunique())},
               "test_takes": {**take_rates, "takes": len(takes)},
               "test_people": sorted(test["person"].unique()), "failures_saved": len(fails)}
    (out / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    r = at["test"]
    attack_rows = [f"| {a} | {_fmt(r[f'apcer_{a}'])} | {int((test['label'] == a).sum())} |"
                   for a in config.ATTACK_TYPES if f"apcer_{a}" in r]
    missing = [a for a in config.ATTACK_TYPES if f"apcer_{a}" not in r]
    md = [
        "# Evaluation on held-out people", "",
        f"Model `{args.model.name}` (run {ckpt.get('run', '?')}). Test people (never used for training or for "
        f"choosing anything): {', '.join(summary['test_people'])}, {len(test)} frames.", "",
        "## Threshold (chosen on the validation people)", "",
        f"**{t:.2f}**: {rule['rule']}; equally good range {rule['optimal_range'][0]:.2f}-{rule['optimal_range'][1]:.2f}, "
        f"middle taken. A fake accepted is fraud; a real customer rejected only has to try again, so a false "
        f"accept is weighted {COST_FALSE_ACCEPT:g}x; but no more than {MAX_BPCER:.0%} of real customers may be "
        "turned away. APCER_worst = the attack type that gets through most often.", "",
        "## Test results at the chosen threshold", "",
        "| metric | test | val |", "|---|---|---|",
        f"| APCER, all fakes (fake accepted as REAL) | {_fmt(r['apcer'])} | {_fmt(at['val']['apcer'])} |",
        f"| APCER, worst attack type | {_fmt(r['apcer_worst'])} | {_fmt(at['val']['apcer_worst'])} |",
        f"| BPCER (real rejected as FAKE) | {_fmt(r['bpcer'])} | {_fmt(at['val']['bpcer'])} |",
        f"| ACER = (APCER_worst + BPCER) / 2 | {_fmt(r['acer'])} | {_fmt(at['val']['acer'])} |",
        f"| accuracy | {_fmt(r['acc'])} | {_fmt(at['val']['acc'])} |",
        f"| AUC (threshold-free) | {test_auc:.3f} | {val_auc:.3f} |", "",
        "### APCER per attack type (test)", "", "| attack | APCER | frames |", "|---|---|---|", *attack_rows, "",
        *([f"No {', '.join(missing)} frames among the test people: not measured on our own camera."] if missing else []),
        "", "### Confusion matrix (test, frames)", "", _md(cm), "",
        "### Per take (mean score of a recording, closer to the demo's decision)", "",
        f"{len(takes)} takes: APCER {_fmt(take_rates['apcer'])}, BPCER {_fmt(take_rates['bpcer'])}.", "",
        "### Per identity (test)", "", _md(ident), "",
        "## The same test people at other thresholds", "", _md(thr_table), "",
        "## Most confident mistakes", "",
        f"{len(fails)} images in `outputs/failures/` (git-ignored: faces), listed in failures.csv.", "",
    ]
    (out / "evaluation.md").write_text("\n".join(md), encoding="utf-8")

    print(f"\nThreshold {t:.2f} (chosen on val: {rule['rule']})")
    print(f"TEST  APCER {_fmt(r['apcer'])} (worst type {_fmt(r['apcer_worst'])})  BPCER {_fmt(r['bpcer'])}  "
          f"ACER {_fmt(r['acer'])}  AUC {test_auc:.3f}")
    for a in config.ATTACK_TYPES:
        if f"apcer_{a}" in r:
            print(f"      APCER {a:6s} {_fmt(r[f'apcer_{a}'])}")
    print(f"\nConfusion matrix (test frames)\n{cm.to_string()}")
    print(f"\nPer take: APCER {_fmt(take_rates['apcer'])}, BPCER {_fmt(take_rates['bpcer'])} ({len(takes)} takes)")
    print(f"\nSaved {out / 'evaluation.md'}" + "".join(f", {p}" for p in figs.values()))
    print(f"{len(fails)} failure cases in {out / 'failures'} (private, git-ignored)")
    if not args.no_write_threshold:
        write_threshold(args.model, t, rule, summary)
        print(f"Threshold {t:.2f} stored in {args.model} (the demo uses it)")


if __name__ == "__main__":
    main()
