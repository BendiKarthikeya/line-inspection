"""
Inspection API for the dashboard.

    uvicorn server:app --reload --port 8000

Endpoints
    GET  /api/parts              trained parts available
    POST /api/inspect            image + part -> verdict, confidence, heatmap
    GET  /api/health
"""
from __future__ import annotations

import base64
import io
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image

from inspector import FeatureExtractor, Model, load_image, normalize_part
from measure import FEATURES

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
UI_FILE = Path(__file__).resolve().parent.parent / "index.html"

app = FastAPI(title="Line Inspection API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

_fx: FeatureExtractor | None = None
_models: dict[str, Model] = {}
_stamps: dict[str, int] = {}          # mtime of the .npz each cached model came from
_counter = {"n": 0}


def extractor() -> FeatureExtractor:
    global _fx
    if _fx is None:
        _fx = FeatureExtractor()
    return _fx


def get_model(part: str) -> Model:
    """Cached, but reloaded whenever the .npz is rewritten.

    Retraining is a normal part of using this, and a server holding the model it
    loaded at boot silently serves the old thresholds -- the numbers on screen
    stop matching the numbers train.py just printed, with nothing to indicate it.
    """
    path = MODELS_DIR / f"{part}.npz"
    if not path.exists():
        raise HTTPException(404, f"No trained model for '{part}'. Run train.py first.")
    stamp = path.stat().st_mtime_ns
    cached = _models.get(part)
    if cached is None or _stamps.get(part) != stamp:
        _models[part] = Model.load(path)
        _stamps[part] = stamp
    return _models[part]


def to_data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def heatmap_overlay(img: Image.Image, amap: np.ndarray, model: Model) -> str:
    """Red anomaly overlay as a base64 PNG, for the UI thumbnail.

    The band is the model's own normal range, so a good part stays clean -- an
    overlay that reddens every part teaches an operator to ignore it. Gamma and
    opacity are turned up instead, so wherever a patch *is* anomalous it reads
    strongly rather than as a faint tint.
    """
    lo, hi = model.cal["conf_lo"], model.cal["conf_hi"]
    norm = np.clip((amap - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.6
    mask = Image.fromarray((norm * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    base = img.convert("RGB")
    red = Image.new("RGB", base.size, (235, 20, 20))
    out = Image.composite(red, base, mask.point(lambda v: int(v * 0.92)))
    out.thumbnail((320, 320))
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/api/health")
def health():
    return {"status": "ok", "models_dir": str(MODELS_DIR),
            "loaded": sorted(_models), "inspected": _counter["n"]}


@app.get("/api/parts")
def parts():
    out = []
    for p in sorted(MODELS_DIR.glob("*.npz")):
        try:
            m = Model.load(p)
            out.append({"id": p.stem, "n_master": m.meta.get("n_master"),
                        "trained": m.meta.get("trained"),
                        "sensitivity": m.cal.get("sensitivity"),
                        "normalize": m.normalize})
        except Exception as e:                       # a corrupt file must not
            out.append({"id": p.stem, "error": str(e)})   # hide the good ones
    return {"parts": out}


@app.post("/api/inspect")
async def inspect(part: str = Form(...), file: UploadFile = File(...)):
    model = get_model(part)
    raw = await file.read()
    try:
        img = load_image(io.BytesIO(raw), model.roi)
    except Exception as e:
        raise HTTPException(400, f"Could not read image: {e}")

    t0 = time.time()
    r = model.inspect(img, extractor())
    shot = img.copy()
    # big enough to inspect full screen from the Overview; the result card shows it small
    shot.thumbnail((1600, 1600))
    W, H = img.size
    b = r["defect_box"]
    # boxes as fractions of the photo, so the browser can overlay them at any size
    box_frac = None if b is None else [b[0] / W, b[1] / H, b[2] / W, b[3] / H]
    boxes = [{"box": [round(x["box"][0] / W, 5), round(x["box"][1] / H, 5),
                      round(x["box"][2] / W, 5), round(x["box"][3] / H, 5)],
              "kind": x["kind"], "source": x["source"],
              "severity": round(x["severity"], 2)} for x in r.get("defect_boxes", [])]
    # the heat map is drawn on the photo the checks actually saw -- marker painted out
    clean = r.get("clean_photo", img)
    shown = normalize_part(clean) if model.normalize else clean
    _counter["n"] += 1

    return {
        "serial": f"LIVE-{time.strftime('%H%M%S')}-{_counter['n']:03d}",
        "part": part,
        "filename": file.filename,
        "verdict": r["verdict"],
        "confidence": round(r["confidence"], 3),
        "score": round(r["score"], 4),
        "latency_ms": int((time.time() - t0) * 1000),
        "failed": r["failed"] if r["verdict"] != "OK" else None,
        "outline_score": None if r["outline_score"] is None else round(r["outline_score"], 4),
        "outline_confidence": (None if r["outline_confidence"] is None
                               else round(r["outline_confidence"], 3)),
        "outline_where": r["outline_where"],
        "hole_confidence": (None if r["hole_confidence"] is None
                            else round(r["hole_confidence"], 3)),
        "hole_ratio": (None if r["hole_ratio"] is None else round(r["hole_ratio"], 5)),
        "hole_sigma": (None if r["hole_sigma"] is None or not r["hole_sigma"] < 1e9
                       else round(r["hole_sigma"], 2)),
        "dimension_confidence": (None if r.get("dimension_confidence") is None
                                 else round(r["dimension_confidence"], 3)),
        "measurements": measurements_for(r, model),
        "texture_confidence": round(r["texture_confidence"], 3),
        "severity": round(r["severity"], 2),
        "affected_pct": round(100 * r["affected_frac"], 2),
        "reason": reason_for(r),
        "heatmap": heatmap_overlay(shown, r["anomaly_map"], model),
        "image": to_data_url(shot),
        "defect_box": box_frac,
        # every place worth pointing at, most serious first: kind is cut / missing
        # (edge), surface, hole or outline
        "defect_boxes": boxes,
    }


LABELS = {"feret_max": "Max width across", "feret_min": "Min width across",
          "datum_h": "Height (from datum edge)", "datum_w": "Width (along datum edge)",
          "perimeter": "Outline length", "area": "Area",
          "hole_d": "Hole diameter", "hole_roundness": "Hole roundness",
          "hole_offset": "Hole centre offset", "circularity": "Outline circularity"}


def measurements_for(r: dict, model: Model) -> dict | None:
    """Dimensions for the dashboard, already in display form.

    Reported on every scan, pass or fail: the point of measuring is to see drift
    arriving, and a number that only appears once the part is already bad cannot
    do that.
    """
    m = r.get("measurements")
    if not m:
        return None
    unit = "mm" if m["unit"] == "mm" else "rel"
    rows = []
    for name, f in m["features"].items():
        base = name.split("/")[0]
        kind = FEATURES.get(base, ("none",))[0]
        rows.append({
            "name": LABELS.get(base, base),
            # what the numbers are in. Without a scale a length is a multiple of
            # the part's own size, sqrt(area), not millimetres -- saying so on
            # every row stops anyone reading 1.390 as 1.39 mm
            "unit": ({"len": "mm", "area": "mm²"}.get(kind, "ratio") if unit == "mm"
                     else {"len": "× size", "area": "× size²"}.get(kind, "ratio")),
            "key": name,
            "value": round(f["value"], 3),
            "master": round(f["master"], 3),
            "physical": None if f.get("physical") is None else round(f["physical"], 3),
            "golden_master": None if f.get("golden_master") is None else round(f["golden_master"], 3),
            "from_spec": f.get("from_spec", False),
            "reference": f.get("reference", "masters"),   # "drawing" or "masters"
            "dev": round(f["dev"], 3),
            "dev_pct": None if f["dev_pct"] is None else round(f["dev_pct"], 2),
            "sigma": round(f["sigma"], 2),
            "limit_pct": round(f["limit_pct"]),
            "tol": f["tol"],
            "status": f["status"],
        })
    rows.sort(key=lambda x: -x["limit_pct"])
    return {
        "unit": unit,
        "rows": rows,
        "n_spec": sum(r["from_spec"] for r in rows),
        "worst_sigma": round(m["worst_sigma"], 2),
        "rectified": m["rectified"],
        "enforced": bool(model.dim_cal and model.dim_cal.get("enforce")),
        # a scale-free model compares proportions only; saying so stops an
        # operator reading "rel" as millimetres
        "scale": (model.dim_cal or {}).get("scale_source"),
        "n_holes": m.get("n_holes"),
        # e.g. the ArUco marker was not in the photo, so there is no mm scale
        "error": m.get("error"),
        "spec_file": m.get("spec_file"),
        "spec_problems": m.get("spec_problems") or [],
    }


def reason_for(r: dict) -> str:
    """Say which check objected -- an operator needs to know where to look."""
    if r["verdict"] == "OK":
        return "Surface and outline both match the golden reference."
    strength = "Strong" if r["verdict"] == "NOT OKAY" else "Borderline"
    if r["failed"] == "dimension":
        m = r.get("measurements") or {}
        worst = max(m.get("features", {}).items(),
                    key=lambda kv: kv[1]["sigma"], default=None)
        if worst:
            name, f = worst
            unit = "mm" if m.get("unit") == "mm" else ""
            pct = f"" if f["dev_pct"] is None else f" ({f['dev_pct']:+.1f}%)"
            return (f"{strength} dimensional deviation — {LABELS.get(name.split('/')[0], name)} "
                    f"measured {f['value']:.2f}{unit} against {f['master']:.2f}{unit} "
                    f"on the masters, {f['dev']:+.2f}{unit}{pct}.")
        return f"{strength} dimensional deviation from the master parts."
    if r["failed"] == "outline":
        where = r["outline_where"]
        return (f"{strength} outline deviation — the cut profile differs from the golden "
                f"parts, worst at about {where}% around the edge.")
    return (f"{strength} surface deviation from the golden reference — "
            "see the highlighted region.")


@app.get("/")
def ui():
    # No caching: the dashboard is edited in place and a browser holding an old
    # copy silently scans against whatever model that copy selected. That is how
    # an Airbag photo got scored against the sponge model.
    return FileResponse(UI_FILE, headers={"Cache-Control": "no-store, must-revalidate"})
