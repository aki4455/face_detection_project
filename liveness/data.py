"""Training data: face crops with labels, augmentations, and balanced sampling.

Reads data/manifest.csv (written by prepare) and data/split.json (written by split).

Augmentations (training only) imitate what really varies between our recordings and the
live test: lighting and white balance (ColorJitter), how the detector box sits on the face
(RandomResizedCrop, small rotation), mirror images, and video-stream compression (JPEG).
There is deliberately NO strong blur, noise or sharpening: the cues that separate a live
face from a fake are fine textures (print dots, screen pixels and moire, paper grain), and
those augmentations would wash them out or invent them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.transforms import v2

from . import config, split

MEAN_PIXEL = tuple(int(round(255 * m)) for m in config.IMAGENET_MEAN)  # neutral fill for rotated corners
_MEAN = torch.tensor(config.IMAGENET_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(config.IMAGENET_STD).view(1, 3, 1, 1)


# ----------------------------------------------------------------------------- frames table
def load_frames(data_dir: Path = config.DATA_DIR, split_path: Path | None = None) -> pd.DataFrame:
    """The manifest with a `split` column (train / val / test) taken from split.json
    (or from `split_path`, e.g. one fold of the cross-validation)."""
    manifest = data_dir / config.MANIFEST_CSV.name
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} not found: run  python -m liveness.prepare  first")
    df = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    df["live"] = df["live"].astype(int)
    owner = split.person_to_group(split.load(split_path or data_dir / config.SPLIT_JSON.name))
    df["split"] = df["person"].map(owner)
    missing = df["split"].isna()
    if missing.any():
        who = ", ".join(sorted(set(df.loc[missing, "person"])))
        print(f"WARNING: {int(missing.sum())} frames of {who} are not in split.json (recorded after the "
              "split?). They are ignored: run  python -m liveness.prepare  again.")
        df = df[~missing].copy()
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------- transforms
def build_transform(train: bool) -> v2.Compose:
    tail = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)]
    if not train:
        return v2.Compose([v2.ToImage(), v2.Resize((config.IMG_SIZE, config.IMG_SIZE), antialias=True), *tail])
    return v2.Compose([
        v2.ToImage(),
        # head tilt / phone tilt; corners are filled with the mean colour (= 0 after normalisation)
        v2.RandomApply([v2.RandomRotation(8, interpolation=v2.InterpolationMode.BILINEAR, fill=MEAN_PIXEL)], p=0.5),
        # the face box never sits exactly the same way: zoom in up to ~15% and shift a little
        v2.RandomResizedCrop(config.IMG_SIZE, scale=(0.75, 1.0), ratio=(0.9, 1.1), antialias=True),
        v2.RandomHorizontalFlip(),
        # lighting, white balance, screen brightness
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.03),
        # the phone stream is compressed video: vary the JPEG quality
        v2.RandomApply([v2.JPEG((40, 95))], p=0.5),
        *tail,
    ])


def batch_from_bgr(crops_bgr: list[np.ndarray]) -> torch.Tensor:
    """Model input from crop_face() outputs (BGR uint8, IMG_SIZE x IMG_SIZE), as in build_transform(False).

    Used at evaluation and in the live demo, so training and inference normalise identically.
    """
    rgb = np.stack([c[:, :, ::-1] for c in crops_bgr])
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(0, 3, 1, 2).float().div_(255.0)
    return (x - _MEAN) / _STD


# ----------------------------------------------------------------------------- dataset
class CropDataset(Dataset):
    """Face crops -> (image tensor, target 1.0 = REAL / 0.0 = FAKE, row index)."""

    def __init__(self, frames: pd.DataFrame, transform: v2.Compose, crops_dir: Path = config.CROPS_DIR):
        self.paths = [str(crops_dir / c) for c in frames["crop"]]
        self.targets = torch.tensor(frames["live"].to_numpy(), dtype=torch.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.targets[i], i


# ----------------------------------------------------------------------------- balanced sampling
def label_shares(frames: pd.DataFrame) -> dict[str, float]:
    """Share of each label in a training batch: REAL 50%, the fakes split the other 50% equally.

    Without this, fakes (3 kinds) would outnumber real faces about 3:1 and the model could
    reach 75% accuracy by always answering FAKE.
    """
    present = set(frames["label"])
    attacks = [a for a in config.ATTACK_TYPES if a in present]
    real_share = (0.5 if attacks else 1.0) if "real" in present else 0.0
    shares = {"real": real_share} if "real" in present else {}
    for a in attacks:
        shares[a] = (1.0 - real_share) / len(attacks)
    return shares


OWN_SHARE = 0.5  # default share of our own camera frames within a label (when public frames exist too)


def sample_weights(frames: pd.DataFrame, own_share: float = OWN_SHARE) -> np.ndarray:
    """Per-frame sampling weight.

    1. Each label gets its share (label_shares).
    2. Within a label, our own camera data gets `own_share` and the public data (CelebA-Spoof)
       the rest, when both exist. The public data has far more takes; without this our few
       iPhone/DroidCam takes, the camera the demo uses, would be a tiny fraction of every batch.
       Too large a share, with very few own people, lets the model memorise those people
       (see crossval.py), so the share is a training setting.
    3. Within a label and source, every take (= one recording condition) counts equally,
       however many frames it has.
    """
    shares = label_shares(frames)
    source = pd.Series(np.where(frames["person"].map(config.is_public), "public", "own"), index=frames.index)
    take_id = frames["person"] + "/" + frames["label"] + "/" + frames["take"]
    both = frames["label"].map(source.groupby(frames["label"]).nunique() == 2)
    source_share = np.where(both, np.where(source == "own", own_share, 1.0 - own_share), 1.0)
    takes_per_group = take_id.groupby([frames["label"], source]).nunique().to_dict()  # {(label, source): n}
    n_takes = pd.Series(list(zip(frames["label"], source)), index=frames.index).map(takes_per_group)
    frames_per_take = take_id.map(take_id.value_counts())
    w = frames["label"].map(shares) * source_share / n_takes / frames_per_take
    return w.to_numpy(dtype=np.float64)


def balanced_sampler(frames: pd.DataFrame, seed: int = config.SEED,
                     own_share: float = OWN_SHARE) -> WeightedRandomSampler:
    gen = torch.Generator().manual_seed(seed)
    weights = torch.as_tensor(sample_weights(frames, own_share), dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=len(frames), replacement=True, generator=gen)
