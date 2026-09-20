# Drawing values per part

One file per part, named exactly like the model: `specs/<part>.json`
(e.g. `specs/Black-sponge-good.json` for `models/Black-sponge-good.npz`).

```json
{
  "unit": "mm",
  "datum_h": { "nominal": 45.0, "tol": 0.5 },
  "datum_w": { "nominal": 62.0, "tol": 0.5 },
  "hole_d":  { "nominal": 15.0, "tol": 0.4 }
}
```

- **Listed dimension** → judged against the drawing: `nominal ± tol` (mm).
- **Not listed, or no file at all** → judged against the average of the golden
  master photos, as before.
- **Takes effect on the next scan** — no retraining. Training also prints a
  "masters vs drawing" comparison so you can see whether the golden parts match.
- `nominal` alone: target from the drawing, allowance from the masters' spread.
  `tol` alone: target is the masters' average, allowance is the drawing's ±tol.
- Needs a model that measures in mm (trained with `--aruco-mm`).

| Name | Meaning |
|---|---|
| `datum_h` | Height from the straight datum edge |
| `datum_w` | Width along the datum edge |
| `hole_d` | Hole diameter |
| `hole_offset` | Hole centre to part centre |
| `feret_max` / `feret_min` | Max / min width across (hidden in the dashboard for now) |
| `perimeter` | Outline length |
| `area` | Part area, mm² |

A misspelt name or a non-number is reported in the dashboard and in training,
never silently ignored.
