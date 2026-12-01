"""Compare freeze policies on the same data and split (evidence for the report).

    python -m liveness.compare                     # head only, layer4, layer3+4, everything
    python -m liveness.compare --policies 0,2

Each policy is trained exactly like train.py (same phase 1, same seed, same data). The policy
with the lowest VALIDATION loss becomes models/liveness.pt; the test people stay untouched.

Writes outputs/freeze_comparison.md (+ .csv) and docs/figures/freeze_comparison.png.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import config, plots
from .train import add_train_args, config_from_args, parse_unfreeze, promote, run_training

DEFAULT_POLICIES = "0,1,2,all"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_train_args(ap)
    ap.add_argument("--policies", default=DEFAULT_POLICIES,
                    help=f"comma-separated --unfreeze values to compare (default {DEFAULT_POLICIES})")
    ap.add_argument("--outputs-dir", type=Path, default=config.OUTPUTS_DIR)
    args = ap.parse_args()
    policies = [parse_unfreeze(p) for p in args.policies.split(",") if p.strip()]

    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    results, histories = [], {}
    for p in policies:
        print(f"\n{'=' * 70}\nPOLICY unfreeze={'all' if p < 0 else p}\n{'=' * 70}")
        cfg = config_from_args(args, unfreeze=p, promote=False,
                               name=f"{stamp}_compare_{args.arch}_unfreeze{'all' if p < 0 else p}")
        s = run_training(cfg)
        results.append(s)
        histories[s["policy"]] = pd.read_csv(Path(s["run_dir"]) / "history.csv")

    table = pd.DataFrame([{
        "fine-tuned in phase 2": s["policy"],
        "trainable params": f"{s['trainable_params']:,}",
        "frozen params": f"{s['frozen_params']:,}",
        "best epoch": s["best_epoch"],
        "val loss": round(s["val"]["loss"], 4),
        "val AUC": round(s["val"]["auc"], 3),
        "val APCER@0.5": round(s["val"]["apcer"], 3),
        "val BPCER@0.5": round(s["val"]["bpcer"], 3),
        "minutes": round(s["minutes"], 1),
    } for s in results])
    best = min(results, key=lambda s: s["val"]["loss"])

    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.outputs_dir / "freeze_comparison.csv", index=False)
    md = ["# Freeze policy comparison", "",
          f"{args.arch}, same data, split and seed for every policy; chosen by validation loss.", "",
          "| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    md += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    md += ["", f"Chosen: **{best['policy']}** (run {best['run']})."]
    (args.outputs_dir / "freeze_comparison.md").write_text("\n".join(md), encoding="utf-8")
    print("\n" + table.to_string(index=False))
    print(f"\nChosen by validation loss: {best['policy']}  ->  {args.outputs_dir / 'freeze_comparison.md'}")

    unfreeze_at = args.epochs_head + 0.5 if args.epochs_head > 0 and args.epochs > 0 else None
    if args.figures_dir is not None:
        plots.comparison_curves(histories, args.figures_dir / "freeze_comparison.png", unfreeze_at=unfreeze_at)
        print(f"Figure for the report: {args.figures_dir / 'freeze_comparison.png'}")
    promote(Path(best["run_dir"]), config_from_args(args, unfreeze=best["unfreeze"]))


if __name__ == "__main__":
    main()
