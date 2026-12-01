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
  celeba_spoof.py    import a balanced sample of the public CelebA-Spoof dataset (train/val only)
  summary.py         frames and takes per person and label, with a to-do list
  prepare.py         cut face crops from all raw frames (same crop as the demo) + run the split
  split.py           person-wise train / val / test split and its statistics
  data.py            dataset, augmentations, balanced sampling, demo-side preprocessing
  model.py           pretrained CNN with a new REAL/FAKE head, freezing, checkpoints
  metrics.py         APCER / BPCER / ACER, AUC, balanced loss
  train.py           two-phase transfer learning (head first, then the top stages)
  compare.py         trains several freeze policies and keeps the best on validation
  evaluate.py        threshold chosen on validation, final results on the held-out test people
  crossval.py        leave-one-person-out check on own-camera data, demo threshold, final demo model
  demo.py            the live REAL / FAKE demo from the phone camera
  plots.py           face-free figures for the report
docs/DATA_COLLECTION.md   what to record and how, plus a consent form template
data/                PRIVATE face images (git-ignored, never published)
models/              trained weights + face-detector model (git-ignored)
runs/                one folder per training run: checkpoint, history, curves (git-ignored)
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

## Public data (CelebA-Spoof)

Only one outside person agreed to be recorded, and we had no printer. Our own data therefore has
few faces and no printed attacks, so we add a sample of the public
[CelebA-Spoof](https://github.com/ZhangYuanhan-AI/CelebA-Spoof) dataset (Zhang et al., ECCV 2020;
10,177 people, labelled spoof types; **non-commercial research licence**, not redistributed here).

```powershell
python -m liveness.celeba_spoof --zip C:\path\to\CelebA_Spoof.zip   # 1000 train + 250 val people
```

- The images are read straight from the downloaded zip, which is never unpacked (78 GB).
  Only the sample, about 5,300 images, is saved under `data/raw/`, in the same layout as our
  own takes. `prepare` then crops them with **our** detector and crop, exactly as in the demo.
- Labels: live → `real`; photo / poster / A4 → `print`; PC / tablet / phone screen → `screen`.
  Paper-cut and 3D masks are not used. Most CelebA-Spoof people were faked with a single
  medium, so people are picked evenly per fake type, and each brings their live images too.
- People from CelebA-Spoof's training part go to our **train** group (ids `cstr…`). People
  from its test part, who are different people, go to our **val** group (`csva…`). Public
  people are **never in our test group**: the final test measures our own iPhone + DroidCam
  setup, which is what the live demo uses.
- In every training batch, each class is split half our own frames and half public frames.
  Otherwise the thousands of public images would drown out our few phone-camera takes.

## Preparing the data

```powershell
python -m liveness.prepare                     # face crops + automatic person-wise split
python -m liveness.prepare --test p07,gen02    # or choose the held-out test people yourself
python -m liveness.prepare --test p01,gen02 --rest-train   # ... and put all other own people in train
```

Every frame is re-detected and cut with the same `crop_face()` the demo uses (224×224, saved to
`data/crops/`, listed in `data/manifest.csv`). Then every identity goes to exactly one group:
**train** (learning), **val** (choosing the best epoch and the threshold) or **test** (final
evaluation on people the model has never seen). The split keeps real faces and all three fake
types in every group and is saved in `data/split.json`; the statistics for the report are in
`outputs/data_split.md`, with own and public data shown separately. Public people keep their
fixed group (train or val). Re-running after recording more data only crops the new frames.

## Training

```powershell
python -m liveness.train          # ResNet-18 (ImageNet), ~1-5 min on the GPU
python -m liveness.compare        # compare freeze policies: head only / layer4 / layer3+4 / everything
```

ResNet-18 pretrained on ImageNet; its 1000-class layer is replaced by **one REAL/FAKE output**.

| Part | Parameters | Phase 1 | Phase 2 (default) |
|---|---|---|---|
| stem, layer1, layer2 | 0.68 M | frozen | frozen |
| layer3, layer4 | 10.5 M | frozen | fine-tuned, learning rate 1e-4 |
| new head | 513 | trained, learning rate 1e-3 | trained |

- **Phase 1** trains only the new head, so its random initial gradients cannot damage the
  pretrained layers.
- **Phase 2** unfreezes the top stages (task-specific features) with a 10× lower learning rate.
  The lower stages keep their generic ImageNet features, and their BatchNorm statistics are frozen too.
- Loss: binary cross-entropy. Batches are balanced (50% real, about 17% per fake type).
  Optimiser: AdamW, cosine decay, mixed precision on the GPU.
- The best epoch is chosen on the **validation people**. It is saved to `models/liveness.pt`
  together with the crop and normalisation settings, and its curves to `docs/figures/training_curves.png`.

## Evaluation and threshold

```powershell
python -m liveness.evaluate       # CPU; writes outputs/evaluation.md and two figures
```

- **Threshold, chosen on the validation people only.** It minimises a bank's expected cost,
  `3 × APCER_worst + 1 × BPCER`, keeping validation BPCER ≤ 20%. A fake accepted is fraud;
  a real customer rejected only has to try again, but a bank cannot turn most customers away.
  APCER_worst is the attack type that gets through most often, as in ISO/IEC 30107-3. The
  threshold is stored in `models/liveness.pt`, and the demo uses it.
- **Results on the test people, who were never used for training or for choosing anything:**
  APCER per attack type, BPCER, ACER, AUC, the confusion matrix
  (`docs/figures/confusion_matrix.png`), and errors at every threshold
  (`docs/figures/error_vs_threshold.png`). Also per identity and per take; a take's mean score
  is close to what the demo decides from about 1 s of frames.
- The model's most confident mistakes are copied to `outputs/failures/` for the report's
  "what fools the model" section. That folder is git-ignored, because it contains faces.

## What the evaluation found, and the demo model

On the held-out test person (p01, a real face filmed with our camera), the first model said
**FAKE** for 94% of the frames, while it scored the only own live person in training (p02) as
1.00. With one own live face in training, the model learned "a live face through this camera =
p02" instead of "live vs. fake". A threshold chosen on public faces did not fit our camera either.

```powershell
python -m liveness.crossval --own-share 0.2 --unfreeze all            # compare one setting
python -m liveness.crossval --own-share 0.2 --unfreeze all --final    # + train the demo model
```

- **Leave-one-person-out:** each fold holds out one own live person and one AI-face
  identity, and trains on everyone else plus the public data. The held-out frames, pooled
  over the folds, come from people the fold's model never saw, filmed with our camera.
- They are used to compare settings, mainly `--own-share`: the share of own frames in each
  class of a batch. A smaller share leaves less room to memorise our two faces.
- They also choose the **demo threshold**, with the same bank rule.
- `--final` trains the demo model on all people and stores that threshold in
  `models/liveness.pt`. The model evaluated in the report is kept as
  `models/liveness_heldout_eval.pt`.
- These numbers are optimistic: p01 had already been looked at, and no untouched own live
  person is left.

## Live demo

```powershell
python -m liveness.demo --source http://172.20.10.1:4747/video    # iPhone hotspot + DroidCam
python -m liveness.demo --source http://<PHONE-IP>:4747/video     # same Wi-Fi
```

1. A face appears. The largest face is cropped exactly as in training and scored frame by
   frame, while the screen shows **CHECKING** with a progress bar.
2. After **1 second** (at least 6 frames), one answer appears: **REAL** if the median frame
   score is at or above the threshold stored by `evaluate`, otherwise **FAKE**. The median
   means "most frames look real", so a few blurred frames cannot flip it. The time to decide
   is shown on screen and stays well inside the 3-second limit.
3. The answer stays fixed while the face stays, so it never flickers. The next trial starts
   by itself when the face is gone for 0.7 s or is replaced, i.e. the face box jumps.
   No key presses and no blinking or head turns are needed.
4. Each decision is logged to `outputs/demo_log.csv`. No images are saved.

Runs on the GPU if one is available, otherwise on the CPU (about 25 frames/s for ResNet-18).
Test on a recorded video with `--source clip.mov --headless`.

## Progress

1. [x] Project setup and environment
2. [x] Phone camera stream and face detection
3. [x] Data collection tool
4. [ ] Dataset collection: own recordings (in progress); public CelebA-Spoof sample (done)
5. [x] Person-wise split and dataset pipeline
6. [x] Model and transfer learning
7. [ ] Evaluation on held-out people and threshold choice
8. [ ] Real-time demo
9. [ ] README and report

## Privacy

Face images are personal data. Everyone photographed for this project agreed to it. Images stay
on this computer under `data/` (git-ignored; every image and video type is also ignored repo-wide)
and are deleted after grades are released. The CelebA-Spoof sample is kept under `data/` the same
way and is not redistributed, as its licence requires.
