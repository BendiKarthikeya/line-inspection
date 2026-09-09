# Line Inspection — working notes

Visual anomaly detection for end-of-line part inspection. Trains on GOOD photos only
(one-class), scores a new photo against a bank of local patch features, and returns a
verdict plus a map of *where* the anomaly is. FastAPI backend, single-file dashboard.

## Layout

```
backend/inspector.py   the detector: features, scoring, Model persistence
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
