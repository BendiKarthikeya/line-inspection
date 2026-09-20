# Line Inspection — working notes

Visual anomaly detection for end-of-line part inspection. Trains on GOOD photos only
(one-class), scores a new photo against a bank of local patch features, and returns a
verdict plus a map of *where* the anomaly is. FastAPI backend, single-file dashboard.

## Layout

```
backend/inspector.py   the detector: features, scoring, Model persistence
backend/measure.py     dimensions: Feret sizes, holes, datum, mm conversion
backend/calibrate.py   station calibration from one photo of an A4 sheet
backend/aruco.py       real mm from one ArUco marker in every photo
backend/specs.py       drawing values per part from specs/<part>.json
specs/<part>.json      optional nominal ± tol in mm; missing = golden average
backend/edges.py       pinpoints every edge cut/nick against the master outlines
backend/train.py       build models/<part>.npz from good photos
backend/evaluate.py    accuracy against labelled held-out photos
backend/sensitivity.py threshold sweep when you have no defective photos
backend/server.py      FastAPI: /api/parts, /api/inspect, serves index.html
index.html             the whole dashboard, no build step
models/<part>.npz      one trained model per part
data/master/<part>/    good photos that become the reference bank
data/calib/<part>/     held-out good photos that set the thresholds
data/test/ok|ng/<part>/  held-out photos for evaluate.py
```

## Commands

Always use the venv interpreter; there is no activated shell.

```bash
cd backend
../.venv/bin/python train.py --part <id> --images ../data/master/<id> \
    --normalize --calibrate-ok ../data/calib/<id>
../.venv/bin/python evaluate.py --part <id> \
    --ok ../data/test/ok/<id> --ng ../data/test/ng/<id>
../.venv/bin/uvicorn server:app --port 8000 --reload

# measure a folder on the bench, no model needed
../.venv/bin/python measure.py --images ../data/master/<id> --annotate ../out

# ArUco marker in every photo -> mm per photo, survives a moved camera (preferred)
../.venv/bin/python train.py --part <id> --images ../data/master/<id> \
    --normalize --aruco-mm 40.0 --nominal hole_d=15.0 --tol hole_d=0.4

# one photo of a blank A4 sheet -> scale in mm + tilt correction, per LINE
../.venv/bin/python calibrate.py --image <sheet>.jpg --out ../models/_station1.json
../.venv/bin/python train.py --part <id> --images ../data/master/<id> \
    --station ../models/_station1.json --tol feret_max=1.5 --tol hole_d=0.4
```

`--part <id>` is also the model filename (`models/<id>.npz`) and the id the UI sends to
`/api/inspect`. Keep the three the same.

## Things that have already bitten

**Restart the server after touching backend code.** `get_model` reloads a `.npz` when its
mtime changes, but Python does not reload the module. A server started before an
`inspector.py` change keeps the old scoring code while happily picking up newly trained
models — which silently passed every defective part at confidence 1.00. Run it with
`--reload`, or restart it. If verdicts look uniform, suspect this first.

**Calibrate on photos that are not in the bank.** `--calibrate-ok` must point at good
photos that were *not* used as masters. A master scores ~0 against its own bank, which
makes the band meaningless. This matters more in `--contrast` mode, where the near-zero
median blows the ratio up entirely.

**The training self-consistency table is pessimistic for `--contrast` models.**
Leave-one-out strips the bank to n−1 images and inflates every ratio. Judge those models
on `evaluate.py` against held-out photos, not on that table.

**Check what the sub-checks are actually keying on.** The hole check locked onto printed
artwork on a part with no punched hole and failed good parts on it (`--no-hole` fixed it).
The outline check on a part whose outline cannot be defective only lowers good-part
confidence (`--no-outline`). Disable a check that cannot see the defect you care about.

## Measurement

A fourth check, alongside surface, outline and hole. Texture scoring normalises
size away on purpose, so a part built uniformly too small matches the bank
perfectly — only measuring catches it.

**Scale is a property of the capture, never of the part.** It is fixed once at
train time and stored. Never rescale a part by its own dimension at inference:
it would then measure its nominal size by construction and no size fault could
ever be found again.

Three scale states, in descending order of what they can tell you:

- `--station` (from `calibrate.py`): millimetres, and camera tilt warped out.
  The file belongs to the **line**, not the part — every part on that line uses
  the same one. Re-shoot only if the camera moves.
- `--ref-mm`: millimetres from one known master dimension. Fixes scale, not tilt.
- neither: `unit: "ratio"` — every length over sqrt(area), so camera distance
  cancels. Blind to a part uniformly the wrong size, but still catches a part
  the wrong shape, and needs no calibration at all.

**The dimension check disables itself when the masters cannot support it.**
Training computes what fraction of the master photos its own band would reject;
above 10% it stores `enforce: False`, measurements are still reported on every
scan but get no vote in the verdict, and the reason is printed. That is a
capture problem — handheld photos at varying distance disagree about the part's
size far more than a real defect does. Reshoot on a fixed rig and retrain and it
switches back on. `--enforce-dimensions` overrides, at the cost of false rejects.

**Size comes from Feret diameters, not a bounding box.** On a curved part with no
dominant axis the min-area box flips between hull edges and its length jumps 40%
between two photos of the same part; Feret needs no orientation and held 1.2%
across the sponge masters where the box managed 25%.

**The ArUco marker is the preferred scale.** `--aruco-mm` is the printed size of the
outer black square, measured with a ruler (`docs/aruco-marker-DICT_4X4_50-id0-40mm.pdf`,
DICT_4X4_50, ID 0). Every photo sets its own scale from the marker, so a moved or
handheld camera still measures correctly. `inspect()` finds the marker once, paints it
out for the surface/outline/hole/edge checks (it is a dark square and would be taken
for the part), and measures on the marker-rectified view. Training paints it out of
the masters the same way. No marker in a photo → measurements return
`error: "Marker not visible"` and the dashboard says so; the verdict still comes.

- **A digitally pasted marker gives no real scale.** It is the same pixel size in every
  photo, so it cannot see camera distance — sizes came out ~5× too large and still
  varied 7%. The marker must be physically in the scene when the photo is taken.
- Corners use AprilTag refinement: default/sub-pixel refinement read the marker
  0.2–0.5% small, shrinking every measurement. Search runs on a 1600px copy, corners
  refined on a full-res patch (12 MP search went 1.35 s → 31 ms, no accuracy loss).
- Tested with synthetic re-photographs (50–100% distance, ±40° rotation, tilt, blur,
  JPEG): part sizes within ~0.3% mean, 1.2% worst. Keep the marker and its white
  border fully in frame, beside the part, and leave frame margin for it.

**Drawing values live in `specs/<part>.json`, not in the model.** A dimension listed
there is judged as `nominal ± tol` mm; anything not listed, or a part with no file,
uses the golden masters' average. Read at inspection and re-read on change, so a
tolerance edit needs no retraining. Order of precedence: spec file > `--nominal`/`--tol`
baked in at training > masters. Only applies to mm models; on a ratio model the file
is ignored and the dashboard says so. Unknown names are reported, never dropped
silently. See `specs/README.md`.

**Never put the calibration sheet in an inspection frame.** `segment_part` finds
the part as the largest high-contrast blob and would lock onto the paper instead,
and the patch bank would learn it as normal texture. Shoot the sheet once with
the parts off the table, then take it away.

## Defect boxes

`inspect()` returns `defect_boxes`: every place worth pointing at, most serious
first, each tagged `cut` / `missing` (edge), `surface`, `hole` or `outline`.
`defect_box` is still the single strongest one, for older callers.

**Edge defects come from the outline, not the heat map.** On the sponge the real
faults are extra cuts, and the surface map barely registers them (17–65% of its
limit). `edges.py` compares the outline at 1536px against every master and flags
stretches that differ from *all* of them, so design notches never flag. The
alignment is a homography because a tilted camera is a projective warp; affine
strung false boxes round 4 of 12 tilted good photos.

**A box on a "good" photo is usually real geometry.** The tilted good photos that
still get edge boxes have a bottom corner or tab genuinely outside every master.
Check with an outline overlay before loosening `edge_cal.thr`.

Boxes are only computed when the verdict is not OK, which keeps good scans ~1s;
edge localisation adds about 1.6s to a failing scan (~2.6s total on an M2 CPU).

## Scoring modes

Default scoring uses absolute patch distance. `--contrast` divides each patch distance by
the median distance in the same photo, so a uniform lighting/exposure shift cancels and a
small local defect stands out. Use it for small defects under uncontrolled lighting; not
for defects covering much of the part, which move the median themselves. The mode is
stored in the `.npz` and applied automatically at inference.

## UI

`index.html` is plain HTML/JS, served by the backend at `/`. The **Line** selector drives
both the Part label and the model a photo is scored against — the mapping is the `LINES`
object in the inspection script. Add a row there when you train a new part.

## Conventions

- Photos are gitignored (`data/**/*.jpg` etc.); folder structure is kept by `.gitkeep`.
- `models/_*.npz` is gitignored — use a `_`-prefixed part id for throwaway tuning runs.
- Do not raise `--sensitivity` to hide a model that fails its own good photos. That is a
  data problem; add more varied good photos instead.
- Never put a damaged part in `data/master/`. It gets learned as normal and that exact
  defect passes forever.
