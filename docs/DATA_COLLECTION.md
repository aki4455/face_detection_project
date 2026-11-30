# Data collection guide

The model has to work on **people it has never seen** and on **the professor's own prints, screens
and videos**. What makes that possible is **variety**: many different faces, papers, printers, screens
and lighting conditions. The raw number of frames matters much less, because the frames of one take
are near-copies of each other.

A **take** is one continuous recording under one condition. With `--take-frames 30` it lasts
about 10 s, saves 30 frames and stops by itself.

| | Quick plan (section 2) | Full plan (section 3) |
|---|---|---|
| Live people | 6–8, 2 takes each | 10–15, 3 takes each |
| Fake identities | AI-generated faces + 2–3 real people | every live person |
| Takes in total | ~45 | ~120+ |
| Frames | ~1,300–1,500 | ~5,000+ |
| Time | ~45 min with preparation | several hours |

---

## 0. Before you start

- **Consent.** Every real participant reads and signs the consent form at the end of this page.
  Keep signed forms on paper or in `consent/` (git-ignored). No consent, no recording.
- **Pseudonymous IDs.** Real people are `p01`, `p02`, …; AI-generated faces are `gen01`, `gen02`.
  The list that maps names to IDs stays in `consent/` and never appears in code, data or the report.
- **AI-generated faces** (for example from thispersondoesnotexist.com: refresh and save, about 30 times).
  They belong to no real person, so they need no consent. Put about 20 in a folder `set A` and about 10
  in `set B`. Set B is kept for testing only (see section 5).

## 1. Setup

1. Connect the PC to the iPhone's **Personal Hotspot** (or the same Wi-Fi), then open **DroidCam**.
2. Put the phone on a **stand at face height, 50–80 cm away**, the way you will set it up in class.
3. Use the **same app, resolution and rotation** for all data and for the demo.

## 2. Quick plan (~45 minutes)

`<URL>` below is the DroidCam address, e.g. `http://172.20.10.1:4747/video`.
In the window: keys `1`–`4` choose the label, **SPACE** records a take.

**A. Real faces: as many different people as possible, about 1 minute each**
```powershell
python -m liveness.collect --person p01 --take-frames 30 --source <URL>
```
- 2 takes per person (key `1`): one near a window or bright lamp, one somewhere darker or in another room.
- During a take, slowly move closer and further, turn the head a little, talk or smile.
- Ask each person for a **10–15 s selfie video** from their own phone (for replays, part D).

**B. Screen: slideshow of AI faces (one take = many faces)**
```powershell
python -m liveness.collect --person gen01 --label screen --take-frames 30 --source <URL>
```
- Show set A as a full-screen slideshow (about 1 face per second) and point the phone at it.
- One take on the laptop and one on a phone, each at **low and high brightness** (4 takes).
- Repeat with set B as `--person gen02` (2 takes).

**C. Print: AI faces on paper**
```powershell
python -m liveness.collect --person gen01 --label print --take-frames 30 --source <URL>
```
- Print 4 faces of set A and 2 of set B, **one face per page**, large. Use office paper and, if you
  can, glossy photo paper or a second printer.
- One or two takes per page: held flat, bent, tilted, moving, near and far. Set B pages as `gen02`.

**D. Replay: the selfie videos played on screens**
```powershell
python -m liveness.collect --person p01 --label replay --take-frames 30 --source <URL>
```
- `--person` is the person **in the video**. Play it full screen on the laptop and on a phone (2 takes).

**E. Fakes of 2–3 real people (important)**
For yourself and one or two participants who agreed: one print, one screen photo and one replay each,
recorded under their own ID (`--person p01 --label print`, …). Without this, the model can learn
"AI-looking face = fake" instead of "paper or screen = fake".

| Part | Takes | Camera time |
|---|---|---|
| A. Real: 6–8 people × 2 | 12–16 | ~5 min |
| B. Screen: slideshows | 6 | ~2 min |
| C. Print: 6 pages × 1–2 | 6–12 | ~3 min |
| D. Replay: 5 videos × 2 | 10 | ~3 min |
| E. Fakes of real people | 6–9 | ~2 min |

## 3. Full plan (if there is more time)

The same per person, with 3 takes per label and more variation:

| Key | Label | Vary between takes |
|---|---|---|
| `1` | real | window light / lamp / dim; different room or background; distance 30–100 cm; head turned ±30°; talking, smiling; glasses on/off; sometimes a hand near the face |
| `2` | print | office paper held flat / photo paper bent / tilted and moving; held at different distances; once cut out around the face |
| `3` | screen | photo on a phone / laptop / tablet; brightness low and high; with and without reflections |
| `4` | replay | the person's video on a phone / a laptop in full screen / in a small window |

Use `--tag` to note the condition, e.g. `--tag lamp` or `--tag glossy-paper`.

## 4. While recording

- **Green box = frame is saved. Red box = not saved**, with the reason on screen: no face, face too
  small, or two faces in view.
- The green box must be on the face the label is about. For fakes, **`--person` is the identity on the
  print or screen**, not the person holding it.
- If the person holding a print is also visible, nothing is saved (two faces). Keep your own face out
  of view, or far enough away that it's small.
- Pressed the wrong label? Press **X** right after the take to delete it.

## 5. Don't teach the model shortcuts

A network learns the *easiest* difference between the classes. Make sure that difference is
live versus fake, and nothing else:

- **Same rooms and light for real and fake.** If all fakes are recorded at the desk and all real faces
  at the window, the model learns "desk = fake".
- **Fakes of some real people too** (part E), so a face's identity or "AI look" can't be the answer.
- **Hands appear in both classes.** Prints are held by fingers, so sometimes have a hand near the face
  in real takes too.

## 6. People for testing

About 2 live people (and the AI set B, `gen02`) are **held out**: never used for training, only for the
final test. Record them exactly like everyone else. Their results show how the model does on
strangers, which is what happens in the live test. The split is made automatically (task 5) so that
the test group contains real faces and all three kinds of fake.

## 7. Importing videos and classmates' data

Videos recorded with the iPhone Camera app (set **Settings → Camera → Formats → Most Compatible**,
**Record Video → 1080p 30 fps**, and turn **HDR Video off**):

```powershell
python -m liveness.collect --person p05 --label replay --source D:\clips\p05_replay_laptop.mov --tag laptop
python -m liveness.collect --person p05 --label print  --source D:\clips\p05_prints\
```

Each video becomes one take, with frames spread over the whole video. A folder of photos becomes one take.

**Sharing with classmates** is allowed. Share privately (USB or a restricted link, never a public
repository), only data of people who agreed to sharing within the course, and prefix IDs to avoid
clashes (`--person ab-p01`). Put received files in `incoming/` (git-ignored) and import them from there.
Takes already in this project's layout (`data/raw/<person>/<label>/<take>/`) can be copied straight in.

Note: the live stream is the same kind of picture the model sees in the demo. Imported phone videos are
sharper and compressed differently, so use them **in addition to** live takes, not instead of them.

## 8. Check progress

```powershell
python -m liveness.summary              # table of frames/takes per person and label + to-do list
python -m liveness.summary --person p03
```

---

## Consent form (template)

> **CSAI-3210 Assignment 2: face liveness detection: consent to be recorded**
>
> I agree to take part in collecting data for a university course assignment that trains a computer
> model to tell a live face from a photo or video of a face.
>
> - **What is recorded:** short videos and photos of my face taken with a phone, and photos or videos
>   of my face shown on paper or on screens.
> - **How it is stored:** privately on the student's computer under a code number (e.g. p03), not under
>   my name. It will **not** be published, posted online or uploaded to a public repository.
> - **Who sees it:** the student, the course instructor, and (only if I tick the box below)
>   classmates in this course, for this assignment only.
> - **How long:** it will be deleted after the course grades are released.
> - Taking part is voluntary. I can withdraw at any time, and my data will then be deleted.
>
> ☐ I agree to be recorded.
> ☐ I agree that my photo may be printed or shown on screens to create fake examples.
> ☐ I agree that my data may be shared with classmates in CSAI-3210 for this assignment (optional).
>
> Name: ____________________  Signature: ____________________  Date: __________
>
> Participant ID (filled in by the student): ______
