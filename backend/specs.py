"""
Drawing values per part: specs/<part>.json.

    {
      "unit": "mm",
      "datum_h": {"nominal": 45.0, "tol": 0.5},
      "hole_d":  {"nominal": 15.0, "tol": 0.4}
    }

A dimension listed here is judged against the drawing. A dimension left out -- or
a part with no file at all -- is judged against the average of its golden master
photos, exactly as before. So QA can fill the file in one number at a time.

Read at inspection time and re-read whenever the file changes, so a corrected
tolerance applies on the next scan with no retraining.

Either key may be given alone:
  nominal only -> target is the drawing, allowance is the masters' own spread
  tol only     -> target is the masters' average, allowance is the drawing's ±tol

Values are millimetres, so they apply only to a model that measures in mm (trained
with --aruco-mm or --station). On a model measuring proportions they are ignored,
and that is reported rather than silently mixing units.
"""
from __future__ import annotations

import json
from pathlib import Path

SPECS_DIR = Path(__file__).resolve().parent.parent / "specs"

# names a spec may use, and what they mean
KNOWN = {
    "vcut_dist": "longest distance between V-cuts",
    "datum_h": "height from the datum edge",
    "datum_w": "width along the datum edge",
    "hole_d": "hole diameter",
    "hole_offset": "hole centre to part centre",
    "feret_max": "max width across",
    "feret_min": "min width across",
    "perimeter": "outline length",
    "area": "part area (mm²)",
}
# vcut_v1v2, vcut_v1v3, ... one per pair of V-cuts, numbered as training listed them
for _i in range(1, 9):
    for _j in range(_i + 1, 9):
        KNOWN[f"vcut_v{_i}v{_j}"] = f"V-cut {_i} to V-cut {_j}"

_cache: dict[Path, tuple[int, dict, list[str]]] = {}


def path_for(part: str) -> Path:
    return SPECS_DIR / f"{part}.json"


def load(path: Path | None) -> tuple[dict, list[str]]:
    """-> ({name: {"nominal"?: float, "tol"?: float}}, [problems]).

    A missing file is not a problem -- it simply means "use the masters". A file
    that exists but cannot be used is reported, never half-applied.
    """
    if path is None or not path.exists():
        return {}, []
    stamp = path.stat().st_mtime_ns
    hit = _cache.get(path)
    if hit and hit[0] == stamp:
        return hit[1], hit[2]

    problems: list[str] = []
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        problems.append(f"{path.name}: not valid JSON ({e}) -- using the masters' average")
        _cache[path] = (stamp, {}, problems)
        return {}, problems

    unit = raw.get("unit", "mm")
    if unit != "mm":
        problems.append(f"{path.name}: unit must be \"mm\", got {unit!r} -- ignored")
        _cache[path] = (stamp, {}, problems)
        return {}, problems

    spec = {}
    for name, entry in raw.items():
        if name in ("unit", "notes", "part"):
            continue
        if name not in KNOWN:
            problems.append(f"{path.name}: unknown dimension {name!r} "
                            f"(use one of: {', '.join(KNOWN)})")
            continue
        if not isinstance(entry, dict):
            problems.append(f"{path.name}: {name} must be like "
                            "{\"nominal\": 15.0, \"tol\": 0.4}")
            continue
        clean = {}
        for key in ("nominal", "tol"):
            if key in entry:
                try:
                    clean[key] = float(entry[key])
                except (TypeError, ValueError):
                    problems.append(f"{path.name}: {name}.{key} is not a number")
        if "tol" in clean and clean["tol"] <= 0:
            problems.append(f"{path.name}: {name}.tol must be above zero")
            clean.pop("tol")
        if clean:
            spec[name] = clean
    _cache[path] = (stamp, spec, problems)
    return spec, problems
