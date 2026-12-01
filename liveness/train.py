"""Train the liveness model: transfer learning from ImageNet in two phases.

    python -m liveness.train                        # ResNet-18: head first, then layer3 + layer4
    python -m liveness.train --unfreeze 1           # fine-tune only layer4
    python -m liveness.train --unfreeze all         # fine-tune everything
    python -m liveness.train --arch mobilenet_v3_large
    python -m liveness.compare                      # several freeze policies side by side

Phase 1 (--epochs-head): the pretrained network is frozen, only the new REAL/FAKE layer learns.
  A freshly initialised layer produces large, random gradients; letting them flow into the
  pretrained layers right away would damage features that took ImageNet to learn.
Phase 2 (--epochs): the top --unfreeze stages are unfrozen and fine-tuned with a 10x lower
  learning rate than the head (they only need small adjustments), with cosine decay and
  early stopping.
The best epoch is chosen on the VALIDATION people (balanced loss), never on the test people.

Output: runs/<run>/best.pt, history.csv, curves.png, layers.md, summary.json. The best model is
also copied to models/liveness.pt (used by the evaluation and the demo), and its curves to
docs/figures/training_curves.png (face-free, for the report).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import config, plots
from . import model as model_lib
from .data import CropDataset, balanced_sampler, build_transform, load_frames
from .metrics import auc, balanced_bce, error_rates, sigmoid
from .split import load as load_split

LIVENESS_MODEL = "liveness.pt"


@dataclass
class TrainConfig:
    arch: str = model_lib.DEFAULT_ARCH
    unfreeze: int = 2             # top backbone stages fine-tuned in phase 2; -1 = all
    epochs_head: int = 3
    epochs: int = 15
    patience: int = 5             # phase 2 stops after this many epochs without a better val loss
    batch_size: int = 64
    lr_head: float = 1e-3
    lr_backbone: float = 1e-4
    weight_decay: float = 1e-2
    workers: int = 4
    device: str = "auto"
    seed: int = config.SEED
    data_dir: Path = config.DATA_DIR
    runs_dir: Path = config.RUNS_DIR
    models_dir: Path = config.MODELS_DIR
    figures_dir: Path | None = config.FIGURES_DIR
    name: str = ""
    promote: bool = True
    own_share: float = 0.5        # share of our own camera frames within each label (rest: public data)
    split_file: Path | None = None  # default: <data_dir>/split.json


# ----------------------------------------------------------------------------- setup
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available: use --device cpu")
    return torch.device(name)


def report_gpu(device: torch.device) -> None:
    if device.type != "cuda":
        return
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name()}, {free / 2**30:.1f} of {total / 2**30:.1f} GB free")
    if free < 2 * 2**30:
        print("WARNING: less than 2 GB of GPU memory free (another job running?): "
              "lower --batch-size if training fails with 'out of memory'")


def make_loaders(frames: pd.DataFrame, cfg: TrainConfig, device: torch.device):
    train_df = frames[frames["split"] == "train"].reset_index(drop=True)
    val_df = frames[frames["split"] == "val"].reset_index(drop=True)
    for name, df in (("train", train_df), ("val", val_df)):
        if df.empty or df["live"].nunique() < 2:
            raise SystemExit(f"The {name} group needs both real and fake frames: record more data "
                             "or change the split (python -m liveness.split)")
    crops = cfg.data_dir / config.CROPS_DIR.name
    kw = {"num_workers": cfg.workers, "pin_memory": device.type == "cuda", "persistent_workers": cfg.workers > 0}
    train_dl = DataLoader(CropDataset(train_df, build_transform(True), crops), batch_size=cfg.batch_size,
                          sampler=balanced_sampler(train_df, cfg.seed, cfg.own_share),
                          drop_last=len(train_df) > cfg.batch_size, **kw)  # a batch of 1 breaks BatchNorm
    val_dl = DataLoader(CropDataset(val_df, build_transform(False), crops), batch_size=cfg.batch_size * 2,
                        shuffle=False, **kw)
    return train_dl, val_dl, train_df, val_df


def make_optimizer(model: model_lib.LivenessNet, cfg: TrainConfig) -> torch.optim.Optimizer:
    head, backbone = model.trainable_groups()
    groups = [{"params": head, "lr": cfg.lr_head}]
    if backbone:
        groups.append({"params": backbone, "lr": cfg.lr_backbone})
    return torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)


def cosine(total_steps: int):
    """Learning-rate factor: smooth decay from 1 to 0.01 over the phase."""
    return lambda step: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(step, total_steps) / total_steps))


# ----------------------------------------------------------------------------- one epoch
def train_epoch(model, loader, opt, sched, device) -> dict[str, float]:
    model.train()
    loss_sum, correct, n = 0.0, 0, 0
    real_hit = fake_hit = real_n = fake_n = 0
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if device.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        with model_lib.autocast(device):
            logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        pred = (logits.detach() > 0).float()
        loss_sum += loss.item() * len(y)
        n += len(y)
        correct += int((pred == y).sum())
        real_n += int(y.sum())
        fake_n += int((1 - y).sum())
        real_hit += int(((pred == 1) & (y == 1)).sum())
        fake_hit += int(((pred == 0) & (y == 0)).sum())
    bacc = 0.5 * (real_hit / max(real_n, 1) + fake_hit / max(fake_n, 1))
    return {"loss": loss_sum / n, "acc": correct / n, "bacc": bacc}


def evaluate(model, loader, device) -> dict[str, float]:
    logits, targets, _ = model_lib.predict(model, loader, device)
    scores = sigmoid(logits)
    r = error_rates(scores, targets, 0.5)
    return {"loss": balanced_bce(torch.from_numpy(logits), torch.from_numpy(targets)), "acc": r["acc"],
            "bacc": 1 - r["acer"], "auc": auc(scores, targets),
            "apcer": r["apcer"], "bpcer": r["bpcer"], "acer": r["acer"]}


# ----------------------------------------------------------------------------- report helpers
LAYERS_EXPLANATION = """\
Why this split between frozen and trained layers:
- The lower stages compute generic features (edges, colours, small textures) that are useful
  for any photo, including the fine textures that give fakes away (print dots, screen pixels,
  moire). They are kept as learned on 1.2 million ImageNet images: our few thousand frames of a
  handful of people are far too little to improve them, and re-training them would mostly
  memorise those people and rooms.
- The upper stages combine those features into ImageNet concepts (dog faces, car wheels). These
  are the ones that need to change for REAL vs FAKE, so they are fine-tuned with a learning rate
  10x lower than the head.
- The new head (one output) is trained from scratch; it is trained alone first, so its random
  initial gradients do not damage the pretrained layers.
- BatchNorm statistics of the frozen stages are frozen too (kept in eval mode during training).
"""


def policy_label(model: model_lib.LivenessNet, n_top: int) -> str:
    stages = model.stages()
    if n_top == 0:
        return "head only"
    if n_top >= len(stages):
        return "everything"
    names = [name for name, _ in stages[len(stages) - n_top:]]
    return " + ".join(names) + " + head"


def write_layers_md(path: Path, model: model_lib.LivenessNet, n_top: int) -> None:
    model.set_trainable(n_top)
    rows = model.layer_table()
    lines = [f"# {model.arch}: frozen and trained layers (fine-tuning phase: {policy_label(model, n_top)})", "",
             "| part | parameters | phase 1 | phase 2 |", "|---|---|---|---|"]
    for r in rows:
        head = r["part"].startswith("head")
        lines.append(f"| {r['part']} | {r['params']:,} | {'trained' if head else 'frozen'} | "
                     f"{'trained' if r['trainable'] else 'frozen'} |")
    n_train = sum(r["params"] for r in rows if r["trainable"])
    n_all = sum(r["params"] for r in rows)
    lines += ["", f"Phase 2 trains {n_train:,} of {n_all:,} parameters ({n_train / n_all:.1%}).", "",
              LAYERS_EXPLANATION]
    path.write_text("\n".join(lines), encoding="utf-8")


def promote(run_dir: Path, cfg: TrainConfig) -> None:
    """Make this run's best model the one used by the evaluation and the demo."""
    target = cfg.models_dir / LIVENESS_MODEL
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / "best.pt", target)
    print(f"Model for evaluation and demo: {target}")
    if cfg.figures_dir is not None and (run_dir / "curves.png").exists():
        cfg.figures_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_dir / "curves.png", cfg.figures_dir / "training_curves.png")
        print(f"Training curves for the report: {cfg.figures_dir / 'training_curves.png'}")


def _jsonable(cfg: TrainConfig) -> dict:
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()}


# ----------------------------------------------------------------------------- training
def run_training(cfg: TrainConfig) -> dict:
    t_start = time.time()
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    report_gpu(device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    split_path = cfg.split_file or cfg.data_dir / config.SPLIT_JSON.name
    frames = load_frames(cfg.data_dir, split_path)
    split_groups = load_split(split_path)["groups"]
    train_dl, val_dl, train_df, val_df = make_loaders(frames, cfg, device)
    for name, df in (("train", train_df), ("val", val_df)):
        counts = df["label"].value_counts().reindex(list(config.LABELS), fill_value=0)
        print(f"{name:5s}: {len(df):5d} frames, {df['person'].nunique()} identities | "
              + "  ".join(f"{k} {v}" for k, v in counts.items()))

    model = model_lib.LivenessNet(cfg.arch, pretrained=True).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    n_stages = len(model.stages())
    unfreeze = n_stages if cfg.unfreeze < 0 or cfg.unfreeze > n_stages else cfg.unfreeze

    run_name = cfg.name or f"{datetime.now():%Y%m%d-%H%M%S}_{cfg.arch}_unfreeze{unfreeze}"
    run_dir = cfg.runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run folder: {run_dir}  (device {device})")

    history, best = [], None
    epoch = 0
    phases = [(1, cfg.epochs_head, 0), (2, cfg.epochs, unfreeze)]
    for phase, n_epochs, n_top in phases:
        if n_epochs <= 0:
            continue
        model.set_trainable(n_top)
        print(f"\nPHASE {phase}: {policy_label(model, n_top)}\n{model.describe()}")
        opt = make_optimizer(model, cfg)
        sched = (torch.optim.lr_scheduler.LambdaLR(opt, cosine(n_epochs * len(train_dl)))
                 if phase == 2 else None)
        since_best = 0
        for _ in range(n_epochs):
            epoch += 1
            t0 = time.time()
            tr = train_epoch(model, train_dl, opt, sched, device)
            va = evaluate(model, val_dl, device)
            row = {"epoch": epoch, "phase": phase, "trained_stages": n_top,
                   "lr_head": opt.param_groups[0]["lr"],
                   "lr_backbone": opt.param_groups[1]["lr"] if len(opt.param_groups) > 1 else 0.0,
                   **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()},
                   "seconds": time.time() - t0}
            history.append(row)
            improved = best is None or va["loss"] < best["val_loss"] - 1e-4
            if improved:
                best = row
                since_best = 0
                model_lib.save_checkpoint(
                    run_dir / "best.pt", model, epoch=epoch, phase=phase, trained_stages=n_top,
                    policy_unfreeze=unfreeze, val=va, run=run_name, split=split_groups,
                    train_config=_jsonable(cfg), created=datetime.now().isoformat(timespec="seconds"))
            else:
                since_best += 1
            print(f"epoch {epoch:2d} [phase {phase}]  train loss {tr['loss']:.4f} bacc {tr['bacc']:.3f} | "
                  f"val loss {va['loss']:.4f} bacc {va['bacc']:.3f} AUC {va['auc']:.3f} "
                  f"APCER {va['apcer']:.3f} BPCER {va['bpcer']:.3f} | {row['seconds']:.0f}s"
                  + ("  * best" if improved else ""))
            if phase == 2 and since_best >= cfg.patience:
                print(f"Early stop: no better validation loss for {cfg.patience} epochs")
                break

    hist = pd.DataFrame(history)
    hist.to_csv(run_dir / "history.csv", index=False)
    unfreeze_at = cfg.epochs_head + 0.5 if cfg.epochs_head > 0 and cfg.epochs > 0 else None
    plots.training_curves(hist, run_dir / "curves.png", best_epoch=best["epoch"], unfreeze_at=unfreeze_at,
                          title=f"{cfg.arch}, fine-tuning {policy_label(model, unfreeze)}")
    write_layers_md(run_dir / "layers.md", model, unfreeze)
    model.set_trainable(unfreeze)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    summary = {"run": run_name, "run_dir": str(run_dir), "arch": cfg.arch, "unfreeze": unfreeze,
               "policy": policy_label(model, unfreeze), "trainable_params": n_train, "frozen_params": n_all - n_train,
               "best_epoch": best["epoch"], "best_phase": best["phase"], "epochs_run": epoch,
               "val": {k[4:]: best[k] for k in best if k.startswith("val_")},
               "train_frames": len(train_df), "val_frames": len(val_df),
               "minutes": (time.time() - t_start) / 60, "config": _jsonable(cfg)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nBest epoch {best['epoch']} (phase {best['phase']}): val loss {best['val_loss']:.4f}, "
          f"AUC {best['val_auc']:.3f}, APCER {best['val_apcer']:.3f}, BPCER {best['val_bpcer']:.3f} "
          f"at threshold 0.5 | {summary['minutes']:.1f} min")

    # sanity check: the saved file loads back and gives the same validation result
    reloaded, _ = model_lib.load_checkpoint(run_dir / "best.pt", device)
    check = evaluate(reloaded, val_dl, device)
    if abs(check["loss"] - best["val_loss"]) > 1e-3:
        raise RuntimeError(f"reloaded model differs: val loss {check['loss']:.4f} vs {best['val_loss']:.4f}")
    if cfg.promote:
        promote(run_dir, cfg)
    return summary


# ----------------------------------------------------------------------------- command line
def parse_unfreeze(text: str) -> int:
    return -1 if str(text).lower() == "all" else int(text)


def add_train_args(ap: argparse.ArgumentParser) -> None:
    d = TrainConfig()
    ap.add_argument("--arch", choices=model_lib.ARCHS, default=d.arch)
    ap.add_argument("--epochs-head", type=int, default=d.epochs_head, help="phase 1 epochs (head only)")
    ap.add_argument("--epochs", type=int, default=d.epochs, help="phase 2 epochs (fine-tuning), max")
    ap.add_argument("--patience", type=int, default=d.patience, help="early stopping in phase 2")
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--lr-head", type=float, default=d.lr_head)
    ap.add_argument("--lr-backbone", type=float, default=d.lr_backbone)
    ap.add_argument("--weight-decay", type=float, default=d.weight_decay)
    ap.add_argument("--workers", type=int, default=d.workers, help="data-loading processes")
    ap.add_argument("--device", default=d.device, help="auto (GPU if available) / cuda / cpu")
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--data-dir", type=Path, default=d.data_dir)
    ap.add_argument("--runs-dir", type=Path, default=d.runs_dir)
    ap.add_argument("--models-dir", type=Path, default=d.models_dir)
    ap.add_argument("--figures-dir", type=Path, default=d.figures_dir)
    ap.add_argument("--own-share", type=float, default=d.own_share,
                    help="share of our own camera frames within each label, the rest public (default 0.5)")
    ap.add_argument("--split-file", type=Path, default=None, help="use this split instead of data/split.json")


def config_from_args(args: argparse.Namespace, **override) -> TrainConfig:
    fields = TrainConfig.__dataclass_fields__
    cfg = TrainConfig(**{k: v for k, v in vars(args).items() if k in fields})
    return replace(cfg, **override)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_train_args(ap)
    ap.add_argument("--unfreeze", default="2",
                    help="backbone stages fine-tuned in phase 2, counted from the top: 0 = head only, "
                         "1 = layer4, 2 = layer3+layer4 (default), all = everything")
    ap.add_argument("--name", default="", help="run folder name (default: time + settings)")
    ap.add_argument("--no-promote", action="store_true", help="do not copy the result to models/liveness.pt")
    args = ap.parse_args()
    cfg = config_from_args(args, unfreeze=parse_unfreeze(args.unfreeze), promote=not args.no_promote)
    run_training(cfg)


if __name__ == "__main__":
    main()
