"""Leave-one-person-out check on our OWN camera data, the demo threshold, and the final demo model.

    python -m liveness.crossval --own-share 0.2 --unfreeze all            # one setting, 2 folds
    python -m liveness.crossval --own-share 0.2 --unfreeze all --final    # ... then the demo model

Why: we have only two own live people (p01, p02). evaluate.py holds out p01 and showed that the
model memorised p02, the only own live face in training (p02 scored 1.00, the unseen p01 0.02),
and that a threshold chosen on public faces does not fit our camera. Here every fold holds out
ONE own live person and ONE AI-face identity, trains on everything else (+ the public data, same
validation people), and scores the held-out frames. Pooled over the folds, these are scores of
people the fold's model never saw, filmed with OUR camera. They are used to
  1. compare training settings (share of own frames per batch, freeze policy), and
  2. choose the demo threshold with the same bank rule as evaluate.py (3 x APCER_worst + BPCER,
     BPCER <= 20%), instead of on public faces.
--final then trains one model on ALL people with the same setting (nobody held out: this is
the model for the live demo, where all faces are new anyway) and stores that threshold in it.
The model evaluated in the report is kept as models/liveness_heldout_eval.pt.

Honest caveat for the report: p01 was looked at before this check was designed, so these
numbers are optimistic; there is no untouched own live person left.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import config, split
from .data import CropDataset, build_transform, load_frames
from .evaluate import choose_threshold, rates, sweep, write_threshold
from .metrics import auc, sigmoid
from .model import load_checkpoint, predict
from .train import LIVENESS_MODEL, TrainConfig, parse_unfreeze, resolve_device, run_training

DEFAULT_FOLDS = ["p01,gen02", "p02,gen01"]
EVAL_BACKUP = "liveness_heldout_eval.pt"


def make_fold_split(manifest: pd.DataFrame, held_out: list[str], path: Path) -> dict:
    """held_out -> test; every other own person -> train; public people keep their fixed group."""
    groups = split.make_split(manifest, test=held_out, val=[], rest_to_train=True)
    split.save(groups, path, {"test": held_out, "val": [], "rest_to_train": True}, config.SEED)
    return groups


def score_group(model_path: Path, frames: pd.DataFrame, group: str, device: torch.device) -> pd.DataFrame:
    model, _ = load_checkpoint(model_path, device)
    df = frames[frames["split"] == group].reset_index(drop=True)
    dl = DataLoader(CropDataset(df, build_transform(False), config.CROPS_DIR), batch_size=128, num_workers=0)
    logits, _, idx = predict(model, dl, device)
    df.loc[idx, "score"] = sigmoid(logits)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", nargs="+", default=DEFAULT_FOLDS,
                    help="one comma-separated list of held-out own identities per fold")
    ap.add_argument("--own-share", type=float, default=0.5)
    ap.add_argument("--unfreeze", default="all")
    ap.add_argument("--final", action="store_true", help="then train the demo model on all data")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    unfreeze = parse_unfreeze(args.unfreeze)
    setting = f"own{args.own_share:g}_unfreeze{args.unfreeze}"
    cv_dir = config.RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_crossval_{setting}"
    cv_dir.mkdir(parents=True)
    manifest = pd.read_csv(config.MANIFEST_CSV, dtype=str, keep_default_na=False)
    device = resolve_device(args.device)
    base = dict(unfreeze=unfreeze, own_share=args.own_share, promote=False, figures_dir=None,
                runs_dir=cv_dir, device=args.device)

    held = []
    for i, fold in enumerate(args.folds, 1):
        ids = split.parse_ids(fold)
        split_path = cv_dir / f"fold{i}_split.json"
        make_fold_split(manifest, ids, split_path)
        print(f"\n{'=' * 70}\nFOLD {i}: held out {', '.join(ids)} | {setting}\n{'=' * 70}")
        s = run_training(TrainConfig(**base, name=f"fold{i}", split_file=split_path))
        frames = load_frames(config.DATA_DIR, split_path)
        held.append(score_group(Path(s["run_dir"]) / "best.pt", frames, "test", device).assign(fold=i))
    pooled = pd.concat(held, ignore_index=True)
    pooled.to_csv(cv_dir / "heldout_scores.csv", index=False)

    t, rule = choose_threshold(sweep(pooled), where="held-out own-camera frames (leave-one-person-out)")
    per_fold = {i: rates(g, t) for i, g in pooled.groupby("fold")}
    allr = rates(pooled, t)
    medians = pooled.groupby(["fold", "person", "label"])["score"].median().round(3)
    takes = pooled.groupby(["person", "label", "take"], as_index=False).agg(score=("score", "mean"), live=("live", "first"))
    take_r = rates(takes, t)
    summary = {"setting": setting, "own_share": args.own_share, "unfreeze": args.unfreeze, "folds": args.folds,
               "threshold": t, "rule": rule, "pooled": {**allr, "auc": auc(pooled["score"], pooled["live"])},
               "pooled_takes": take_r, "per_fold": per_fold,
               "cost_at_threshold": 3 * allr["apcer_worst"] + allr["bpcer"],
               "median_scores": {f"fold{k[0]} {k[1]} {k[2]}": v for k, v in medians.items()}}
    (cv_dir / "crossval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{setting}: held-out own-camera frames, pooled over {len(args.folds)} folds")
    print(medians.to_string())
    print(f"threshold {t:.3f} ({rule['rule']})")
    print(f"pooled: APCER {allr['apcer']:.1%}  BPCER {allr['bpcer']:.1%}  AUC {summary['pooled']['auc']:.3f}  "
          f"cost {summary['cost_at_threshold']:.3f} | per take APCER {take_r['apcer']:.1%} BPCER {take_r['bpcer']:.1%}")
    for i, r in per_fold.items():
        print(f"  fold {i}: APCER {r['apcer']:.1%}  BPCER {r['bpcer']:.1%}")
    print(f"Saved {cv_dir / 'crossval.json'}")

    if args.final:
        split_path = cv_dir / "final_split.json"
        make_fold_split(manifest, [], split_path)
        print(f"\n{'=' * 70}\nFINAL demo model on all people | {setting}\n{'=' * 70}")
        s = run_training(TrainConfig(**base, name="final", split_file=split_path))
        target = config.MODELS_DIR / LIVENESS_MODEL
        backup = config.MODELS_DIR / EVAL_BACKUP
        if target.exists() and not backup.exists():
            shutil.copy2(target, backup)
            print(f"Report model kept as {backup}")
        shutil.copy2(Path(s["run_dir"]) / "best.pt", target)
        write_threshold(target, t, rule, {"crossval": summary, "final_run": s["run"]})
        print(f"Demo model: {target} (threshold {t:.3f} from the leave-one-person-out check)")


if __name__ == "__main__":
    main()
