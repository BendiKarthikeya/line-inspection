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
    shot.thumbnail((520, 520))
    W, H = img.size
    b = r["defect_box"]
    # box as fractions of the photo, so the browser can overlay it at any size
    box_frac = None if b is None else [b[0] / W, b[1] / H, b[2] / W, b[3] / H]
    shown = normalize_part(img) if model.normalize else img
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
        "texture_confidence": round(r["texture_confidence"], 3),
        "severity": round(r["severity"], 2),
        "affected_pct": round(100 * r["affected_frac"], 2),
        "reason": reason_for(r),
        "heatmap": heatmap_overlay(shown, r["anomaly_map"], model),
        "image": to_data_url(shot),
        "defect_box": box_frac,
    }


def reason_for(r: dict) -> str:
    """Say which check objected -- an operator needs to know where to look."""
    if r["verdict"] == "OK":
        return "Surface and outline both match the golden reference."
    strength = "Strong" if r["verdict"] == "NOT OKAY" else "Borderline"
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
