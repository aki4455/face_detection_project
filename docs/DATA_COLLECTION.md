# Data collection guide

The model has to work on **people it has never seen** and on **the professor's own prints, screens
and videos**. What makes that possible is **variety**: many people, many printers/papers/screens,
many lighting conditions. The raw number of frames matters much less, because frames of one take are
near-copies of each other.

| | Minimum | Good |
|---|---|---|
| People with consent | 6 | 10–15 (swap data with classmates) |
| Takes per person | 1 per label (4) | 3 per label (12) |
| Frames | ~2,000 | ~5,000–8,000 |

A **take** is one continuous recording under one condition: about 20 s, 60 saved frames, and it stops by itself.

---

## 0. Before you start

- **Consent.** Every participant reads and signs the consent form at the end of this page.
  Keep signed forms on paper or in `consent/` (git-ignored). No consent, no recording.
- **Pseudonymous IDs.** Participants are `p01`, `p02`, … in all files. The list that maps names to IDs
  stays in `consent/` and never appears in code, the dataset or the report.
- **Material to prepare for each participant:**
  - one frontal photo (taken separately from the live recordings), for prints and screens;
  - one 10–20 s selfie video (talking, turning a little), for replays;
  - **2 or more prints**: plain office paper and glossy photo paper, or two different printers;
    colour, and one in black & white if possible;
  - **2 or more screens**: phones (OLED and LCD if possible), a laptop, a tablet.
- **Optional extra fake identities.** Print or show AI-generated faces (no real person, so no consent
  needed). Record them as `gen01`, `gen02`, … with fake labels only.

## 1. Setup

1. Connect the PC to the iPhone's **Personal Hotspot** (or the same Wi-Fi), then open **DroidCam**.
2. Put the phone on a **stand at face height, 50–80 cm away**, the way you will set it up in class.
   Do some takes hand-held as well.
3. Use the **same app, resolution and rotation** for all data and for the demo.

```powershell
python -m liveness.collect --person p01 --source http://172.20.10.1:4747/video
```

## 2. Recipe for one person (about 15 minutes, 12 takes)

| Key | Label | Takes | Vary between takes |
|---|---|---|---|
| `1` | real | 3 | window light / lamp / dim; different room or background; distance 30–100 cm; head turned ±30°; talking, smiling; glasses on/off; sometimes a hand near the face |
| `2` | print | 3 | office paper held flat / photo paper bent / tilted and moving; held at different distances; once cut out around the face |
| `3` | screen | 3 | photo on a phone / laptop / tablet; brightness low and high; with and without reflections |
| `4` | replay | 3 | the person's video on a phone / a laptop in full screen / in a small window |

Press the number key, then **SPACE** to record. Slowly change distance and angle during the take.
The take stops by itself after 60 frames. Use `--tag` to note the condition, e.g. `--tag lamp` or
`--tag glossy-paper`.

## 3. While recording

- **Green box = frame is saved. Red box = not saved**, with the reason on screen: no face, face too
  small, or two faces in view.
- The green box must be on the face the label is about. For fakes, **`--person` is the identity on the
  print or screen**, not the person holding it.
- If the person holding a print is also visible, nothing is saved (two faces). Keep your own face out
  of view, or far enough away that it's small.
- Pressed the wrong label? Press **X** right after the take to delete it.

## 4. Don't teach the model shortcuts

A network learns the *easiest* difference between the classes. Make sure that difference is
live versus fake, and nothing else:

- **Same rooms and light for real and fake.** If all fakes are recorded at the desk and all real faces
  at the window, the model learns "desk = fake".
- **Make fakes of the same people you record live.** If p01 is only ever real, the model can learn
  "p01's face = real".
- **Hands appear in both classes.** Prints are held by fingers, so sometimes have a hand near the face
  in real takes too.
- **Vary the backgrounds** behind both classes.

## 5. People for testing

About 2 people will be **held out**: never used for training, only for the final test (task 5).
Record them exactly like everyone else. Their results show how the model does on strangers,
which is what happens in the live test.

## 6. Importing videos and classmates' data

Videos recorded with the iPhone Camera app (set **Settings → Camera → Formats → Most Compatible**,
**Record Video → 1080p 30 fps**, and turn **HDR Video off**):

```powershell
python -m liveness.collect --person p05 --label replay --source D:\clips\p05_replay_laptop.mov --tag laptop
python -m liveness.collect --person p05 --label print  --source D:\clips\p05_prints\
```

Each video becomes one take, with 60 frames spread over the whole video. A folder of photos becomes one take.

**Sharing with classmates** is allowed. Share privately (USB or a restricted link, never a public
repository), only data of people who agreed to sharing within the course, and prefix IDs to avoid
clashes (`--person ab-p01`). Put received files in `incoming/` (git-ignored) and import them from there.
Takes already in this project's layout (`data/raw/<person>/<label>/<take>/`) can be copied straight in.

Note: the live stream is the same kind of picture the model sees in the demo. Imported phone videos are
sharper and compressed differently, so use them **in addition to** live takes, not instead of them.

## 7. Check progress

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
