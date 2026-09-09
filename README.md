# Line Inspection — visual anomaly detection

Trains on **good parts only** and gives every scanned part an **OK / REVIEW / NOT OKAY**
verdict, a confidence score, and a heat map of where the problem is.

Three independent checks run on every part. The verdict follows whichever is least happy:

| check | what it catches | how |
|---|---|---|
| **surface** | stains, marks, texture defects | ResNet18 patch features vs a bank of good parts |
| **outline** | wrong cut profile, missing tab, bad curves | contour matching, affine-invariant |
| **hole** | punched hole too big, too small, or missing | hole area ÷ part area |

```
backend/inspector.py    all three checks + the Model class
backend/train.py        build a reference model for one part from good photos
backend/evaluate.py     accuracy numbers against labelled test photos
backend/sensitivity.py  what size of defect can be caught, with no bad parts
backend/shapecheck.py   outline check as a standalone CLI, for tuning
backend/server.py       FastAPI service the dashboard calls
data/master/<part>/     your golden (good) photos, one folder per part
data/test/ok|ng/        held-out photos for evaluation
models/<part>.npz       the trained model
index.html              dashboard (Live inspection tab)
```
---

## What models this actually uses

**There is no trained neural network in this project.** Training is feature extraction
plus calibration, which is why it takes ~2 seconds and works from a dozen photos. A
fine-tuned CNN would need thousands of labelled examples including defects you do not
have.

### 1. Surface check — ResNet18, frozen

```python
resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)   # torchvision
```

- Input resized to **256×256**
- Taps **layer2** (128ch, 32×32) and **layer3** (256ch, 16×16); layer3 is upsampled and
  concatenated → a **32×32 grid of 384-dim patch vectors**
- 3×3 average pool so each patch sees its neighbours, then L2-normalized
- Weights are **frozen** — never fine-tuned
- Scoring: nearest-neighbour cosine distance from each test patch to a bank of 8,000
  patches taken from the good photos; the image score is the 99th percentile

This is a **PatchCore-style** approach, the standard method for industrial anomaly
detection when only good samples exist.

### 2. Outline check — classical CV, no network

- **Otsu threshold** + `scipy.ndimage` connected components → segment the part
  (the blob touching the frame border least is the part, not the background)
- **scikit-image marching squares** (`measure.find_contours`) → trace the boundary
- Resample to **256 equally spaced points**, then **affine-whiten** — this absorbs the
  foreshortening a tilted camera introduces
- Search all 256 cyclic rotations with **Procrustes alignment**; score is the 95th
  percentile deviation from the closest-matching good outline

### 3. Hole check — geometry

Measures **hole area ÷ part area**. That ratio is what survives a moving camera: tilt
and distance scale the hole and the part together, so the ratio holds. An absolute pixel
diameter would just track how far away the phone was.

### What is stored in a trained model

```
models/<part>.npz          ~10 MB
  bank      (8000, 384)    patch features from the good photos
  contours  (12, 256, 2)   the good outlines
  sidecar                  calibration thresholds, hole size, settings
```

Verdict bands: confidence **≥ 0.75 → OK**, **≥ 0.51 → REVIEW**, below → **NOT OKAY**.

---

## Setup (once)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r backend/requirements.txt
```

The first run downloads ResNet18's ImageNet weights (~45 MB) into `~/.cache/torch/`,
so it needs internet once. Every run after that is offline. The weights are not in the
repo -- torchvision fetches them -- so on an air-gapped line, copy `~/.cache/torch/`
across as well.

Cloning the repo is enough to *run* inspection: `models/*.npz` carries the reference
bank, the thresholds and the scoring settings, and nothing at runtime reads `data/`.
The photos are only needed to retrain a part or to re-verify its accuracy.

## 1. Photograph the parts

What matters, **in order of how much it actually affects results** — measured, not
guessed:

1. **Square-on, not tilted.** The biggest error source. Oblique shots dropped outline
   confidence from 0.93–1.00 down to 0.77 on known-good parts.
2. **In focus, close enough to resolve the fabric weave.** Soft photos measured 2.5–12×
   less sharp and dropped surface confidence to 0.57. If you cannot see the weave, the
   model cannot either.
3. **Same distance and background** every time.
4. **Rotate the part** between shots — that variation is good, it teaches the model that
   orientation is normal.

**Lighting barely matters.** This was tested directly: brightness, contrast and colour
temperature changes moved confidence by at most 0.04 and never changed a verdict. Do not
go out of your way to vary lighting — inconsistent lighting only widens the normal band.
Keep it constant and spend the effort on angle and focus instead.

**Resolution and compression barely matter either.** Good photos shrunk to 1200px and
71 KB still scored 0.96 and passed 5/5. Blur is the problem, not file size.

**20–30 photos minimum** per part to start; a few hundred for production.
Put them in `data/master/<part-id>/`.

> **Check your master folder contains only good parts.** This is the single most
> expensive mistake available. A damaged part in the master set gets learned as normal,
> and the model will then pass that exact defect forever. See *Lessons learned* below.

## 2. Train

```bash
cd backend
../.venv/bin/python train.py --part <id> --images ../data/master/<id> --normalize --augment
```

Flags:

| flag | effect |
|---|---|
| `--normalize` | cut the part from its background, straighten it, rescale. **Use for handheld photos**; unnecessary with a fixed camera |
| `--augment` | add rotated/mirrored copies to the bank so orientation differences stop reading as defects |
| `--square-on` | keep the part's proportions in the outline check instead of absorbing tilt. Only if the camera never tilts |
| `--no-outline` | skip the outline check |
| `--no-hole` | skip the hole check |
| `--roi x,y,w,h` | crop to the part as fractions of the frame |
| `--sensitivity 4.0` | lower is stricter |
| `--contrast` | score each patch against the photo's own typical distance instead of in absolute terms. **Use for small marks under uncontrolled lighting** — see below |
| `--shape-check` | legacy descriptor check. **Off by default** — it produced heavy false alarms without catching anything |

### `--contrast`: small defects under uneven lighting

By default a patch is scored on its absolute distance from the golden bank. That
conflates two different things: a mark on one spot, and a photo that is simply
darker, closer or more glared than the master set. The second lifts *every* patch
at once, and on a handheld line it easily swamps the first — a clean part shot in
poor light out-scores a defective part shot well.

`--contrast` divides each patch distance by the median distance in that same photo.
A uniform shift cancels out; a local defect, which barely moves the median, stands
out at full size. On the Airbag label — a pen scribble a few pixels across in a
4080×3072 frame — this is the difference between the defects scoring *better* than
the good parts and the two classes separating completely:

```
                 good parts        defective
absolute          0.25–0.99 conf   0.70–0.72 conf   ← defects look better
--contrast        0.78–1.00 conf   0.00 conf        ← clean separation
```

Two caveats:

- **Calibrate on photos that are not in the bank.** A master image sits at distance
  ~0 against its own bank, so its median is ~0 and the ratio is meaningless. Point
  `--calibrate-ok` at a held-out folder (see `data/calib/`). This matters far more
  in contrast mode than it does by default.
- **Not for defects that cover much of the part.** A large defect moves the median
  itself, which is exactly what the ratio divides away. Use the default scoring
  there.

The self-consistency table at the end of training is pessimistic for contrast models:
leave-one-out strips the bank to n−1 images, which inflates every ratio. Judge a
contrast model on `evaluate.py` against held-out photos, not on that table.

### Reading the output

```
Calibration: normal anomaly distance 0.031–0.142   ← surface
Outline:     good parts deviate 0.014–0.090        ← outline
Hole:        size 0.01132 of part area (+/- 12.2%) ← hole
```

These three bands are **how different two good parts look to the model**. A defect is
only detectable if it pushes a score outside its band, so **a narrow band is what buys
sensitivity** — narrower matters far more than more photos.

The **self-consistency check** scores every master photo against the others. They are
all genuinely good, so they should all come back OK. If under 70% pass, the master set
is too small or too inconsistent — add photos, do not raise `--sensitivity` to hide it.

## 3. Test

Held-out good photos in `data/test/ok/<part>/`, defective ones in `data/test/ng/<part>/`:

```bash
../.venv/bin/python evaluate.py --part <id> \
    --ok ../data/test/ok/<part> --ng ../data/test/ng/<part>
```

You need real defective photos. Without them you can measure false alarms but never
missed defects, which is the number that actually matters.

## 3b. If you have no defective parts yet

```bash
../.venv/bin/python sensitivity.py --part <id> --images ../data/master/<id>
```

Paints defects of known size onto your own good photos and reports a **detection limit**
per defect type. It measures the detector, not your parts — it cannot tell you whether
real defects look like these painted marks.

Until you have real ones, run in advisory mode: model flags, human decides, photograph
everything it flags. That backlog becomes your NG set.

**You can make defects without damaging stock:** lay a white thread or tape on the part,
sprinkle flour or chalk, press a dent, set a screw on it. Photograph, then brush it off.

## 4. Run the dashboard

```bash
cd backend
../.venv/bin/uvicorn server:app --port 8000
```

Open <http://127.0.0.1:8000> → **Live inspection** in the sidebar. Drop or capture a
photo. You get the verdict, the three sub-scores, which check failed, and the anomaly
overlay. Each scan also flows into the Overview KPIs and the review queues.

**The line picks the part and the model.** Each line runs one part, so the *Line*
selector drives both the *Part* label and the reference model a photo is scored
against — an operator makes one choice, and the two cannot drift apart:

| line | part | model |
|---|---|---|
| Line 1 | Black Sponge | `Black-sponge-good` |
| Line 2 | Airbag | `Airbag` |
| Line 3 | Seat Cover | *not trained yet* |
| Line 4 | Headrest | *not trained yet* |

The mapping is `LINES` near the top of the inspection script in `index.html`; add a row
when you train a new part. Selecting a line with no model says so in the status row
rather than silently scoring against the previous line's reference.

---

## Current state — Black-sponge-good

Trained on 12 good photos.

```
Good parts correctly passed:  11/12  (92%)
Defects caught:                3/3   (100%)   all flagged on outline
Defects MISSED:                0/3   (0%)

Good confidence min 0.67 | Defect confidence max 0.18 | margin +0.49
Classes fully separate.
```

Measured detection limits:

| defect type | limit | validated with |
|---|---|---|
| cut-off tab / wrong profile | caught cleanly | 3 real defective photos |
| hole too big or too small | ~±20% diameter | synthetic, measurement verified to 0.4% |
| missing hole entirely | always caught | synthetic |
| edge notch (whole-part photo) | ~5–6% of part width | synthetic |
| small edge nick (~1%) | **not caught** | real photo — see limits |
| stain / surface mark | **untested** | no examples available |

---

## Current state — Airbag

An airbag warning label. **This is a print check** — the defect is an ink smear on the
printed orange band, roughly 4mm across on a card that fills about a fifth of a
4080×3072 frame. The card outline, the laminate and the material are all unaffected;
only the printed face is wrong.

```bash
../.venv/bin/python train.py --part Airbag --images ../data/master/Airbag \
    --normalize --contrast --no-hole --no-outline --sensitivity 6.0 \
    --calibrate-ok ../data/calib/Airbag
```

Trained on 6 good photos, calibrated on 6 held-out good photos, evaluated on 4 good
photos it had never seen plus 2 real defective ones:

```
Good parts correctly passed:   4/4   (100%)
Defects caught:                2/2   (100%)
Defects MISSED:                0/2   (0%)

Good confidence min 0.78 | Defect confidence max 0.00 | margin +0.78
Classes fully separate.
```

The hottest patches land on the smear itself, so the overlay points the operator at the
bad print rather than just declaring the label bad.

A real defect scores 14.7 against a 2.99–9.93 band, which is 1.69× across it, so
confidence clips to 0.00. That is the model being decisive, not the part being entirely
bad — only 1.56% of it is past the limit. The result card reports both numbers
underneath the confidence, because "0.00 confidence" on a label that looks mostly fine is
otherwise hard to believe. **Confidence is how sure the model is that the whole part is
good, not what fraction of it looks good** — the score is a near-worst-patch statistic
(99th percentile) precisely so a small defect is not averaged away.

Four choices matter here, and each was forced by the data:

- **`--normalize`** — the photos vary from 13% to 37% of frame in part area, and the
  defective ones were shot portrait while the good ones were landscape. Cutting the
  label out and straightening it removes all of that. It also blanks everything outside
  the card, which is what keeps the check on the print: the defective photos have a
  stray pen line on the white laminate, and the model must not be scored on that.
- **`--contrast`** — without it the defective labels scored *better* than several good
  ones, because lighting varied more than the defect did. See the section above.
- **`--no-hole`** — the label has no punched hole, so the hole check locked onto a
  patch of the printed artwork and failed good parts on it.
- **`--no-outline`** — the card outline cannot carry a print defect, and the check only
  ever pulled good labels down (1.00 → 0.91) without catching anything. Drop `--no-outline`
  if you also want torn or miscut cards flagged.

Resolution was tested and left alone: rebuilding the model at 384, 512 and 640px input
instead of 256 did not widen the separation (good-to-defect score ratio stayed at
2.2–2.5× throughout). The smear is large enough in the normalised frame that 256px
already resolves it. A finer print defect — a broken glyph, a missing tick — would be a
different question, and there are no photos of one to test with.

Caveats: 6 master photos is below the recommended 20, and both defective examples are
the same smear in nearly the same place. It catches *that* print defect convincingly;
treat other print defects as untested until there are photos of them.

---

## Known limits

- **Small edge nicks are not detected.** A nick around 1% of part width is below every
  check. In a whole-part photo it is 10–20 pixels; the fix is inspecting the boundary at
  high magnification (crop tiles along the traced edge at native resolution) rather than
  scoring the whole part. Not built yet.
- **Hole limit is ±20% diameter**, set by the parts themselves varying 12.2%. That is
  real variation in the punch, not measurement error — confirmed by re-measuring at
  256/512/1024/2048px, where the mean moved only 0.01163 → 0.01165.
- **Only the largest hole is measured.** An extra hole punched elsewhere is not flagged.
- **Roundness is computed but unused** in the verdict (~0.95 on these parts). A torn or
  oval hole is measurable once there are real examples.
- **Outline check costs ~1 second** per part because it traces contours at high
  resolution. Fine for manual scanning, needs optimising for line speed.
- **One model per part per material.** A bank built on one fabric flags a different one
  as anomalous. That is correct, not a bug.
- **A defect rate from 3 photos of the same physical part is one defect caught three
  times.** Treat per-type limits as provisional until there are several distinct parts.

---

## Lessons learned

**A damaged part was sitting in the master (training) set.** The model learned its shape
as normal and passed that exact defect every time. It had actually been flagging it —
that photo had the worst outline score of all 13 — and the signal was dismissed as
camera tilt. Moving it to `test/ng/` took defect detection from 0/1 to 3/3 immediately.

Two things follow. Audit the master folder before trusting any result. And when one
master photo scores far worse than the rest, check the part before blaming the camera.

**An absent measurement quietly reads as a pass.** A part with no hole punched at all
returned "no hole found", which the code treated as "no information" and skipped —
so the worst possible hole defect scored as fine. Absent measurements now fail loudly.
Worth checking for this pattern anywhere else it appears.
