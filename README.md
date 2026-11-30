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
  config.py          shared settings: paths, labels, face-crop geometry, input size, detector
  check_env.py       environment check
  camera.py          phone stream / device / video-file reader (newest-frame thread, auto-reconnect)
  face.py            MediaPipe face detector + crop_face(): the one frame -> model-input function
  overlay.py         drawing helpers for the windows
  cli.py             camera command-line options shared by all tools
  preview.py         live preview of the phone stream with face box and model-input crop
  collect.py         record labelled takes from the phone, or import videos / image folders
  summary.py         frames and takes per person and label, with a to-do list
  prepare.py         cut face crops from all raw frames (same crop as the demo) + run the split
  split.py           person-wise train / val / test split and its statistics
  data.py            dataset, augmentations, balanced sampling, demo-side preprocessing
docs/DATA_COLLECTION.md   what to record and how, plus a consent form template
data/                PRIVATE face images (git-ignored, never published)
models/              trained weights + face-detector model (git-ignored)
outputs/             statistics and results computed from the private data (git-ignored)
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

## Phone camera (iPhone)

The live picture must come from a phone (laptop webcams are not accepted). Two ways:

**A. DroidCam (recommended, no software on the laptop)**
1. Install *DroidCam* from the App Store and open it. It shows the phone's IP and port `4747`.
2. Laptop and phone on the same network, then:
   ```powershell
   python -m liveness.preview --source http://<PHONE-IP>:4747/video
   ```
3. Only one viewer at a time: close any browser tab showing the stream.
   Keep the app in front and the screen on (Settings → Display & Brightness → Auto-Lock → Never).

**B. Iriun Webcam (phone appears as a webcam)**
Install *Iriun Webcam* on the iPhone and its Windows client on the laptop, then:
```powershell
python -m liveness.preview --list-devices     # laptop webcam is usually 0, the phone 1 or 2
python -m liveness.preview --source 1
```
Make sure the index you use is the **phone**, not the laptop webcam.

**In class:** university Wi-Fi often blocks traffic between devices. Turn on the iPhone's
**Personal Hotspot** and connect the laptop to it. The phone's address is then usually
`172.20.10.1`, so the source is `http://172.20.10.1:4747/video`.

If the picture arrives sideways, add `--rotate 90` (or 180/270). Collect data and run the demo
with the **same** app, resolution and rotation: the model learns what this camera's pictures look like.

In the preview window: green box = the face the model will judge (the largest),
yellow square = the region cut out for the model, top-right = the exact 224×224 model input.

## Collecting data

Full guide: [docs/DATA_COLLECTION.md](docs/DATA_COLLECTION.md).

```powershell
# live, one run per person: keys 1-4 choose real/print/screen/replay, SPACE records a take
python -m liveness.collect --person p01 --source http://172.20.10.1:4747/video

# import a video or a folder of images (e.g. shared by classmates)
python -m liveness.collect --person p05 --label replay --source D:\clips\p05_replay.mov

python -m liveness.summary    # what has been collected so far
```

Frames are saved as `data/raw/<person>/<label>/<take>/000001.jpg` plus `take.json`. Only frames
with exactly one sufficiently large face are kept, at most one every 0.33 s.

## Preparing the data

```powershell
python -m liveness.prepare                     # face crops + automatic person-wise split
python -m liveness.prepare --test p07,gen02    # or choose the held-out test people yourself
```

Every frame is re-detected and cut with the same `crop_face()` the demo uses (224×224, saved to
`data/crops/`, listed in `data/manifest.csv`). Then every identity goes to exactly one group:
**train** (learning), **val** (choosing the best epoch and the threshold) or **test** (final
evaluation on people the model has never seen). The split keeps real faces and all three fake
types in every group and is saved in `data/split.json`; the statistics for the report are in
`outputs/data_split.md`. Re-running after recording more data only crops the new frames.

## Progress

1. [x] Project setup and environment
2. [x] Phone camera stream and face detection
3. [x] Data collection tool
4. [ ] Dataset collection
5. [x] Person-wise split and dataset pipeline
6. [ ] Model and transfer learning
7. [ ] Evaluation on held-out people and threshold choice
8. [ ] Real-time demo
9. [ ] README and report

## Privacy

Face images are personal data. Everyone photographed for this project agreed to it. Images stay
on this computer under `data/` (git-ignored; every image and video type is also ignored repo-wide)
and are deleted after grades are released.
