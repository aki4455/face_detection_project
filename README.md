# Fool the Camera: Face Liveness Detection

CSAI-3210 Assignment 2. A real-time **REAL / FAKE** face liveness check (face anti-spoofing)
from a **phone camera**, built by transfer learning on an ImageNet-pretrained CNN.
It must catch three kinds of fake: a **printed photo**, a **photo on a screen** and a **video replay**.

> Work in progress: see [Progress](#progress).

## How it works

```
phone camera ──stream──▶ laptop ──▶ face detector (MediaPipe) ──▶ square face crop
     ──▶ CNN (ImageNet-pretrained, fine-tuned) ──▶ liveness score
     ──▶ average over ~1 s ──▶ REAL / FAKE on screen
```

The face detector only finds and crops the face. The REAL/FAKE decision comes from our own
fine-tuned model.

## Project layout

```
liveness/            all code (run modules with `python -m liveness.<module>`)
  config.py          shared settings: paths, labels, face-crop geometry, input size
  check_env.py       environment check
data/                PRIVATE face images (git-ignored, never published)
models/              trained weights + face-detector model (git-ignored)
docs/figures/        face-free figures for the report (confusion matrix, curves)
```

## Setup (Windows, Python 3.10)

```powershell
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python -m liveness.check_env          # versions + current GPU load (does not use the GPU)
python -m liveness.check_env --gpu    # also runs a short CUDA test
```

## Progress

1. [x] Project setup and environment
2. [ ] Phone camera stream and face detection
3. [ ] Data collection tool
4. [ ] Dataset collection
5. [ ] Person-wise split and dataset pipeline
6. [ ] Model and transfer learning
7. [ ] Evaluation on held-out people and threshold choice
8. [ ] Real-time demo
9. [ ] README and report

## Privacy

Face images are personal data. Everyone photographed for this project agreed to it. Images stay
on this computer under `data/` (git-ignored; every image and video type is also ignored repo-wide)
and are deleted after grades are released.
