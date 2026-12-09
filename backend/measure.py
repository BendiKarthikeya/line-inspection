"""
Dimensional measurement: how big the part actually is, and how far that sits
from the master parts.

Separate from anomaly scoring on purpose. Texture scoring is deliberately blind
to size -- it normalises it away so a part shot from 10cm closer still reads as
normal -- which means it cannot see a part that is simply the wrong size. This
measures the part instead, in millimetres where a scale is known.

Three ideas carry the whole file:

* Size comes from FERET diameters -- the longest and narrowest caliper width
  over every angle -- not from a bounding box. A box needs to know which way the
  part is facing; on a curved part with no dominant axis, the min-area box flips
  between hull edges and its "length" jumps 40% between two photos of the same
  part. Feret needs no orientation at all, and measured 1.2% across the master
  set where the box managed 25%.

* SCALE IS A PROPERTY OF THE CAPTURE, NEVER OF THE PART. It is fixed once, from
  a calibration shot or a known master dimension, and stored. A part must never
  set its own scale: divide a part by its own length and it measures its nominal
  size exactly, defect or not, and no size fault can ever be detected.

* Without a scale, shape is still measurable. Every quantity is also reported
  divided by sqrt(area), which cancels camera distance, so a part with the wrong
  proportions is caught even on an uncalibrated station.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull
from skimage.measure import approximate_polygon, find_contours

from inspector import VALID_EXT, load_image, segment_part

RES = 1536          # working resolution for the boundary; 256 is far too coarse

# Everything measured, with how each is reported. "len" scales linearly with the
# camera distance, "area" as its square, "none" is already dimensionless.
FEATURES = {
    "vcut_dist":     ("len",  "distance between V-cuts"),
    "feret_max":     ("len",  "max width across the part"),
    "feret_min":     ("len",  "narrowest width across the part"),
    "perimeter":     ("len",  "outline length"),
    "area":          ("area", "part area"),
    "circularity":   ("none", "4*pi*A/P^2, 1.0 is a perfect circle"),
    "datum_h":       ("len",  "height square to the datum edge"),
    "datum_w":       ("len",  "width along the datum edge"),
    "hole_d":        ("len",  "hole diameter"),
    "hole_roundness": ("none", "hole circularity, 1.0 is a clean punch"),
    "hole_offset":   ("len",  "hole centre to part centroid"),
}

# Every V-cut pair is its own dimension: v1v2, v1v3, ... A single "distance
# between V-cuts" cannot say WHICH pair moved, and on a part with more than two
# cuts that is the whole question. Registered up to a fixed ceiling so the pair
# names are ordinary features -- to_mm and shape_ratios walk FEATURES, and a key
# invented at measure time would convert to millimetres nowhere.
MAX_VCUT_PTS = 8
VCUT_PAIRS = [(i, j) for i in range(1, MAX_VCUT_PTS + 1)
              for j in range(i + 1, MAX_VCUT_PTS + 1)]
for _i, _j in VCUT_PAIRS:
    FEATURES[f"vcut_v{_i}v{_j}"] = ("len", f"V-cut {_i} to V-cut {_j}")

LENGTHS = [k for k, (kind, _) in FEATURES.items() if kind == "len"]


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def _to_orig(pts_rc: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """mask row/col at RES x RES -> original photo x/y pixels.

    segment_part squashes the frame to a square, so the two axes carry different
    scale factors. Measuring in mask space and converting with one number at the
    end would stretch every dimension by the photo's aspect ratio.
    """
    W, H = size
    return np.column_stack([pts_rc[:, 1] * W / RES, pts_rc[:, 0] * H / RES])


def _contour(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray | None:
    """Subpixel outline of a mask, in original photo pixels.

    find_contours interpolates the 0.5 crossing, so the boundary lands between
    pixels rather than on them -- worth roughly a factor of three in precision
    over tracing whole pixels, and it costs nothing.
    """
    loops = find_contours(np.pad(mask.astype(float), 1), 0.5)
    if not loops:
        return None
    return _to_orig(max(loops, key=len) - 1, size)      # -1 undoes the pad


def _shoelace(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _perimeter(pts: np.ndarray) -> float:
    d = np.diff(np.vstack([pts, pts[:1]]), axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def feret(pts: np.ndarray) -> tuple[float, float]:
    """(max caliper, min caliper) over all angles -- no orientation needed."""
    h = pts[ConvexHull(pts).vertices]
    diff = h[:, None, :] - h[None, :, :]
    fmax = float(np.hypot(diff[..., 0], diff[..., 1]).max())
    fmin = np.inf
    for i in range(len(h)):                      # rotating calipers on the hull
        e = h[(i + 1) % len(h)] - h[i]
        n = np.array([-e[1], e[0]])
        norm = np.hypot(*n)
        if norm < 1e-9:
            continue
        fmin = min(fmin, float(np.ptp((h - h[i]) @ (n / norm))))
    return fmax, float(fmin)


def smooth_closed(pts: np.ndarray, frac: float = 0.01) -> np.ndarray:
    """Circular moving average -- the outline is a loop, so it wraps."""
    w = max(int(len(pts) * frac) // 2 * 2 + 1, 3)
    k = np.ones(w) / w
    out = np.empty_like(pts)
    for j in (0, 1):
        pad = np.concatenate([pts[-w:, j], pts[:, j], pts[:w, j]])
        out[:, j] = np.convolve(pad, k, mode="same")[w:-w]
    return out


def straight_edges(pts: np.ndarray, area: float, min_frac: float = 0.15):
    """Straight runs of the outline, longest first: [(angle_deg, length), ...].

    These are the part's datum candidates -- the flat edges a drawing measures
    from ("70mm from the flat bottom edge to the top of the curve").
    """
    c = smooth_closed(pts)
    poly = approximate_polygon(np.vstack([c, c[:1]]), tolerance=0.004 * np.sqrt(area))
    seg = np.diff(poly, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    keep = np.nonzero(L >= min_frac * np.sqrt(area))[0]
    order = keep[np.argsort(L[keep])[::-1]]
    return [(float(np.degrees(np.arctan2(seg[i, 1], seg[i, 0])) % 180), float(L[i]))
            for i in order]


def _reference_angle(outline: np.ndarray, centroid: np.ndarray) -> float:
    """An angle fixed to the PART, not to the photo -- the frame a datum edge is
    identified in.

    The outline's principal axis. It rotates with the part, so the angle between
    it and a given edge is the same in every photo however the part was laid
    down, which is what makes the datum choice repeatable.

    A hole-to-centroid vector is the tempting alternative and is much worse: on
    this part the hole sits 7% of sqrt(area) from the centroid, so its direction
    is mostly noise. Measured across the masters it scattered the datum offset
    over 110 degrees where the principal axis held it inside 6.

    Defined modulo 180: a principal axis has no head or tail, and every use here
    is an undirected edge angle, so the ambiguity cancels rather than needing a
    sign convention.
    """
    d = outline - centroid
    evals, evecs = np.linalg.eigh(np.cov(d.T))
    major = evecs[:, int(np.argmax(evals))]
    return float(np.degrees(np.arctan2(major[1], major[0])) % 180)


def _major_direction(outline: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    """The principal axis with a head and a tail -- a full 360 degree frame.

    _reference_angle is deliberately modulo 180, which is all a datum edge needs.
    Numbering V-cuts needs more: under a 180 degree ambiguity V1 and the cut
    opposite it swap between photos, and every pair distance is then an average
    over two different pairs.

    The head is the end the part's mass leans towards, from the sign of the third
    moment along the axis. That is a property of the part's own asymmetry, so it
    points the same way in every photo of a part that is not symmetric -- and on
    one that IS symmetric no rule could do better, because the two ends are then
    genuinely indistinguishable.
    """
    d = outline - centroid
    evals, evecs = np.linalg.eigh(np.cov(d.T))
    major = evecs[:, int(np.argmax(evals))]
    return -major if np.mean((d @ major) ** 3) < 0 else major


def concavities(outline: np.ndarray, centroid: np.ndarray, area: float,
                floor: float = 0.003) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every notch, step corner and dent on the outline -> (points, angles, heights).

    Angles are degrees about the centroid in the part's own frame, so the same
    physical feature lands on the same angle in every photo however the part was
    laid down. Sorted by angle. `floor` is a height in units of sqrt(area), set
    low on purpose: picking WHICH of these are the V-cuts is the caller's job.
    """
    span = max(int(len(outline) * 0.012), 12)
    N = len(outline)
    i = np.arange(N)
    p_prev, p_next, p_curr = outline[(i - span) % N], outline[(i + span) % N], outline
    chord = p_next - p_prev
    cross = (chord[:, 0] * (p_curr[:, 1] - p_prev[:, 1])
             - chord[:, 1] * (p_curr[:, 0] - p_prev[:, 0]))
    inward = cross / (np.linalg.norm(chord, axis=1) + 1e-6)

    from scipy.signal import find_peaks
    s = np.sqrt(area)
    peaks, props = find_peaks(inward, height=floor * s,
                              distance=max(int(len(outline) * 0.015), 15))
    if len(peaks) == 0:
        return np.empty((0, 2)), np.empty(0), np.empty(0)

    pts = outline[peaks]
    major = _major_direction(outline, centroid)
    a0 = np.arctan2(major[1], major[0])
    d = pts - centroid
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0]) - a0) % 360
    order = np.argsort(ang)
    return pts[order], ang[order], props["peak_heights"][order] / s


def pick_vcuts(pts: np.ndarray, ang: np.ndarray, hgt: np.ndarray,
               template: list[float] | None, window: float = 15.0) -> np.ndarray:
    """Which concavities are the V-cuts -> their points, in template order.

    With a template (the angles training measured on the masters) each cut is
    matched to the nearest concavity within `window` degrees. That is the only
    thing that numbers them reliably: on the sponge a dent on a curved edge is
    both taller and sharper than two of the real cuts, so no threshold on height,
    prominence or sharpness can tell them apart -- which concavities are cuts is
    a fact about the drawing, not about the photo.

    Without a template -- the bench CLI, and training's own first pass -- the
    strongest few are used, which is enough to find the candidates but is not
    stable enough to number them.
    """
    if len(pts) == 0:
        return np.empty((0, 2))
    if not template:
        keep = np.sort(np.argsort(-hgt)[:MAX_VCUT_PTS])
        return pts[keep]
    out = []
    for t in template:
        off = np.abs((ang - t + 180) % 360 - 180)
        i = int(np.argmin(off))
        out.append(pts[i] if off[i] <= window else np.full(2, np.nan))
    return np.array(out)


def pick_datum(edges, ref_angle: float, learned_offset: float | None):
    """Choose which straight edge is the datum.

    Taking the longest is a coin flip when a part has two comparable straight
    edges -- on the sponge masters the top two came within 1.3% of each other,
    and the frame landed 90 degrees out on those shots. So where training has
    seen this part before, pick the candidate sitting at the angle from the
    part's own reference that the masters agreed on.
    """
    if not edges:
        return None, None
    if learned_offset is None:
        return edges[0][0], "longest"
    best, best_err = None, None
    for ang, _ in edges:
        err = abs((ang - ref_angle - learned_offset + 90) % 180 - 90)
        if best_err is None or err < best_err:
            best, best_err = ang, err
    return best, f"learned ({best_err:.0f}deg off)"


# --------------------------------------------------------------------------
# measurement
# --------------------------------------------------------------------------
def measure_part(img: Image.Image, learned_offset: float | None = None,
                 vcut_template: list[float] | None = None) -> dict | None:
    """Measure one photo. All lengths in ORIGINAL PHOTO PIXELS.

    Converting to millimetres is the caller's job, using a scale that came from
    the capture -- see Scale. Nothing here may look at a calibration, or the
    measurement would define its own answer.

    `vcut_template` is the list of V-cut angles training found on the masters.
    It says which concavities are cuts and what each one is called; without it
    the cuts are still found but cannot be numbered stably. Like the datum
    offset it is a fact about the PART learned from the masters, not a scale --
    it fixes no size, so it cannot make a part measure its own nominal.
    """
    seg = segment_part(img, RES, with_holes=True)
    if seg is None:
        return None
    filled, unfilled = seg

    outline = _contour(filled, img.size)
    if outline is None or len(outline) < 16:
        return None

    area, perim = _shoelace(outline), _perimeter(outline)
    if area <= 0 or perim <= 0:
        return None
    fmax, fmin = feret(outline)
    centroid = outline.mean(axis=0)

    m = {"area": area, "perimeter": perim, "feret_max": fmax, "feret_min": fmin,
         "circularity": 4 * np.pi * area / perim ** 2}

    # ---- holes: every one of them, biggest first ----
    holes = []
    lab, n = ndimage.label(filled & ~unfilled)
    if n:
        sizes = ndimage.sum(filled & ~unfilled, lab, range(1, n + 1))
        for i in np.argsort(sizes)[::-1]:
            if sizes[i] < 20:                 # stray pixels, not a punched hole
                continue
            hc = _contour(lab == (i + 1), img.size)
            if hc is None or len(hc) < 12:
                continue
            ha, hp = _shoelace(hc), _perimeter(hc)
            if ha <= 0 or hp <= 0:
                continue
            holes.append({
                # equivalent diameter from area: averages the whole boundary
                # instead of trusting the two pixels a min/max caliper lands on
                "d": 2 * np.sqrt(ha / np.pi),
                # 4*pi*A/P^2 rather than min/max radius, which one ragged pixel
                # on the rim is enough to ruin
                "roundness": 4 * np.pi * ha / hp ** 2,
                "centre": hc.mean(axis=0), "area": ha,
            })
    m["n_holes"] = len(holes)
    m["holes"] = holes
    if holes:
        m["hole_d"] = holes[0]["d"]
        m["hole_roundness"] = holes[0]["roundness"]
        m["hole_offset"] = float(np.hypot(*(holes[0]["centre"] - centroid)))
        m["hole_area_ratio"] = holes[0]["area"] / area

    # ---- v-cut notches ----
    # Every pair separately: a single "distance between the V-cuts" is the one
    # number that cannot say which cut moved. The points are numbered by angle
    # in the part's own frame, so v1v2 means the same two cuts in every photo.
    cpts, cang, chgt = concavities(outline, centroid, area)
    m["concavity_pts"] = cpts           # kept so training can settle the template
    m["concavity_angles"] = cang        # and re-pick without measuring again
    m["concavity_heights"] = chgt
    vpts = pick_vcuts(cpts, cang, chgt, vcut_template)
    m["vcut_pts"] = vpts
    m["n_vcuts"] = int(np.isfinite(vpts).all(axis=1).sum()) if len(vpts) else 0
    longest = 0.0
    for i in range(len(vpts)):
        for j in range(i + 1, len(vpts)):
            if not (np.isfinite(vpts[i]).all() and np.isfinite(vpts[j]).all()):
                continue            # a cut this photo could not find: report the
                                    # pairs that ARE measurable, skip the rest
            d = float(np.linalg.norm(vpts[i] - vpts[j]))
            if i < MAX_VCUT_PTS and j < MAX_VCUT_PTS:
                m[f"vcut_v{i + 1}v{j + 1}"] = d
            longest = max(longest, d)
    if longest > 0.1 * np.sqrt(area):
        m["vcut_dist"] = longest        # kept for specs and callers that predate
                                        # the per-pair figures
    m["outline"] = outline
    m["centroid"] = centroid
    m["ref_angle"] = _reference_angle(outline, centroid)
    _apply_datum(m, learned_offset)
    return m


def _apply_datum(m: dict, learned_offset: float | None) -> dict:
    """Set the datum-referenced height and width on a measurement, in place."""
    outline, ref = m["outline"], m["ref_angle"]
    edges = straight_edges(outline, m["area"])
    m["n_straight_edges"] = len(edges)
    angle, how = pick_datum(edges, ref, learned_offset)
    if angle is None:
        return m
    t = np.radians(-angle)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    q = outline @ R.T
    m["datum_w"] = float(np.ptp(q[:, 0]))          # along the datum edge
    m["datum_h"] = float(np.ptp(q[:, 1]))          # square to it
    m["datum_angle"] = angle
    m["datum_offset"] = float((angle - ref) % 180)
    m["datum_how"] = how
    return m


def redatum(m: dict, learned_offset: float | None) -> dict:
    """Re-pick the datum on an already-measured part, in place.

    Training has to measure before it can know which edge the masters treat as
    the datum, so the first pass uses the longest edge and a few parts pick the
    wrong one. This replays the choice with the answer, off the outline that is
    already in hand -- no re-segmenting, and the learned band stops carrying the
    spread of a tie-break that has since been settled.
    """
    if learned_offset is None or "outline" not in m:
        return m
    return _apply_datum(m, learned_offset)


def concavity_clusters(ms: list[dict], min_frac: float = 0.8) -> list[dict]:
    """The concavities the masters agree on -> [{angle, seen, height}, ...].

    One photo cannot tell a manufactured cut from a nick in that one part; a
    feature the whole master set shows at the same angle is in the design. Only
    those become candidates, sorted by angle, and it is then the operator who
    says which of them the drawing calls a V-cut -- the sponge has a dent on a
    curved edge that is taller and sharper than two of its real cuts, so nothing
    measurable here can make that call.
    """
    recs = []
    for k, m in enumerate(ms):
        for a, h in zip(m.get("concavity_angles", []), m.get("concavity_heights", [])):
            recs.append((float(a), float(h), k))
    if not recs:
        return []
    recs.sort()
    groups, cur = [], [recs[0]]
    for r in recs[1:]:
        if r[0] - cur[-1][0] <= 8.0:          # same feature, photo to photo
            cur.append(r)
        else:
            groups.append(cur)
            cur = [r]
    groups.append(cur)
    # the loop is cut at 0/360; a feature sitting on the seam is one cluster
    if len(groups) > 1 and (groups[0][0][0] + 360) - groups[-1][-1][0] <= 8.0:
        groups[0] = groups[-1] + [(a - 360, h, k) for a, h, k in groups[0]]
        groups.pop()
    out = []
    for g in groups:
        seen = len({k for _, _, k in g})
        if seen < max(2, int(round(min_frac * len(ms)))):
            continue
        out.append({"angle": float(np.median([a for a, _, _ in g]) % 360),
                    "seen": seen,
                    "height": float(np.median([h for _, h, _ in g]))})
    return sorted(out, key=lambda d: d["angle"])


def revcut(m: dict, template: list[float] | None) -> dict:
    """Re-pick and re-measure the V-cuts on an already-measured part, in place.

    The counterpart of redatum: training cannot know the template until it has
    measured every master, and the first pass numbers the cuts by strength,
    which is not stable. Replays the choice off the concavities already found.
    """
    for k in [k for k in m if k.startswith("vcut_")]:
        del m[k]
    pts = m.get("concavity_pts")
    if pts is None or not len(pts):
        return m
    vpts = pick_vcuts(pts, m["concavity_angles"], m["concavity_heights"], template)
    m["vcut_pts"] = vpts
    m["n_vcuts"] = int(np.isfinite(vpts).all(axis=1).sum()) if len(vpts) else 0
    longest = 0.0
    for i in range(min(len(vpts), MAX_VCUT_PTS)):
        for j in range(i + 1, min(len(vpts), MAX_VCUT_PTS)):
            if not (np.isfinite(vpts[i]).all() and np.isfinite(vpts[j]).all()):
                continue
            d = float(np.linalg.norm(vpts[i] - vpts[j]))
            m[f"vcut_v{i + 1}v{j + 1}"] = d
            longest = max(longest, d)
    if longest > 0:
        m["vcut_dist"] = longest
    return m


def shape_ratios(m: dict) -> dict:
    """Every length divided by sqrt(area) -- camera distance cancels exactly.

    This is what an uncalibrated station can still check: a part of the wrong
    SIZE is invisible here, but a part of the wrong SHAPE is not.
    """
    s = np.sqrt(m["area"])
    out = {f"{k}/sqrtA": m[k] / s for k in LENGTHS if k in m}
    for k in ("circularity", "hole_roundness"):
        if k in m:
            out[k] = m[k]
    return out


# --------------------------------------------------------------------------
# scale: pixels -> millimetres. Fixed once, per station or per master set.
# --------------------------------------------------------------------------
def station_from_calibration(path: str | Path) -> dict:
    """Load a station file written by calibrate.py."""
    d = json.loads(Path(path).read_text())
    d.setdefault("source", str(path))
    return d


def station_from_known(feature: str, mm: float, px: float, img_width: int,
                       n: int) -> dict:
    """Scale from one known dimension on the MEDIAN master.

    Recorded as mm across the frame WIDTH, not mm per pixel, so a photo arriving
    at a different resolution still converts correctly -- a phone switching
    between 12MP and 48MP would otherwise halve every dimension it reports.

    No warp, so this fixes scale but not tilt. Use calibrate.py where the camera
    is not square to the table.
    """
    return {"mm_per_frame_width": mm / px * img_width,
            "source": f"{feature} = {mm:g}mm on the median of {n} masters "
                      f"({px:.1f}px)"}


def prepare(img: Image.Image, station: dict | None, corners=None):
    """-> (the view to measure, px_per_mm or None).

    Where the station carries a homography the photo is warped square-on first,
    which is the only thing that removes camera tilt -- a tilted view images one
    end of the part larger than the other and turns a round hole into an ellipse,
    and no scale factor can undo that.
    """
    if not station:
        return img, None
    if station.get("aruco"):
        # a marker in every photo: scale and tilt come from this photo itself
        from aruco import rectify as by_marker
        a = station["aruco"]
        r = by_marker(img, a["size_mm"], a["id"], a["dict"], corners=corners)
        return (img, None) if r is None else (r[0], r[1])
    if station.get("homography"):
        from calibrate import rectify                 # only needed when warping
        H = np.array(station["homography"], dtype=float)
        out = tuple(station["out_size"])
        return rectify(img, H, out), float(station["px_per_mm"])
    if station.get("mm_per_frame_width"):
        return img, img.size[0] / float(station["mm_per_frame_width"])
    return img, None


def to_mm(m: dict, px_per_mm: float | None) -> dict:
    """Measurement in pixels -> measurement in mm. Returns {} without a scale."""
    if not px_per_mm:
        return {}
    k = 1.0 / px_per_mm
    out = {}
    for name, (kind, _) in FEATURES.items():
        if name not in m:
            continue
        out[name] = (m[name] * k if kind == "len"
                     else m[name] * k * k if kind == "area" else m[name])
    return out


# --------------------------------------------------------------------------
# annotation
# --------------------------------------------------------------------------
def annotate(img: Image.Image, m: dict, path: Path, max_side: int = 900):
    im = img.convert("RGB").copy()
    dr = ImageDraw.Draw(im)
    o = m["outline"]
    dr.line([tuple(p) for p in np.vstack([o, o[:1]])], fill=(0, 235, 0), width=4)
    for h in m.get("holes", []):
        cx, cy = h["centre"]
        r = h["d"] / 2
        dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(40, 130, 255), width=4)
    if "datum_angle" in m:
        t = np.radians(m["datum_angle"])
        c = m["centroid"]
        v = np.array([np.cos(t), np.sin(t)]) * m.get("datum_w", 100) / 2
        dr.line([tuple(c - v), tuple(c + v)], fill=(255, 170, 0), width=5)
    im.thumbnail((max_side, max_side))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


# --------------------------------------------------------------------------
# bench CLI
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--images", required=True)
    ap.add_argument("--ref", default="feret_max", choices=LENGTHS,
                    help="which dimension --ref-mm refers to")
    ap.add_argument("--ref-mm", type=float,
                    help="true size of --ref on a master, from a scan or the drawing")
    ap.add_argument("--calibration", help="station calibration JSON from calibrate.py")
    ap.add_argument("--annotate", help="directory to write overlays into")
    a = ap.parse_args()

    files = sorted(p for p in Path(a.images).rglob("*")
                   if p.suffix.lower() in VALID_EXT and not p.name.startswith("."))
    station = station_from_calibration(a.calibration) if a.calibration else None
    rows = []
    for f in files:
        img = load_image(f)
        view, ppmm = prepare(img, station)
        m = measure_part(view)
        if m is None:
            print(f"  {f.name:32s} segmentation failed")
            continue
        rows.append((f.name, m, view.size[0], ppmm))
        if a.annotate:
            annotate(view, m, Path(a.annotate) / f"{f.stem}.png")
    if not rows:
        raise SystemExit("Nothing measured.")

    if station is None and a.ref_mm:
        px = float(np.median([m[a.ref] for _, m, _, _ in rows]))
        w = int(np.median([w for _, _, w, _ in rows]))
        station = station_from_known(a.ref, a.ref_mm, px, w, len(rows))
        rows = [(n, m, w, w / station["mm_per_frame_width"]) for n, m, w, _ in rows]

    src = station["source"] if station else "NONE -- pixels only"
    print(f"\n{len(rows)} images   scale: {src}")
    unit = "mm" if rows[0][3] else "px"
    cols = [c for c in ("feret_max", "feret_min", "datum_h", "datum_w",
                        "hole_d", "hole_roundness") if any(c in m for _, m, _, _ in rows)]
    print(f"\n{'image':30s} " + " ".join(f"{c:>11s}" for c in cols))
    vals = {c: [] for c in cols}
    for name, m, w, ppmm in rows:
        mm = to_mm(m, ppmm)
        cells = []
        for c in cols:
            v = mm.get(c, m.get(c))
            if v is None:
                cells.append(f"{'--':>11}")
            else:
                vals[c].append(v)
                cells.append(f"{v:11.3f}")
        print(f"{name[:30]:30s} " + " ".join(cells))

    print(f"\n--- spread across the set ({unit}) ---")
    print(f"{'feature':18s} {'median':>10} {'sigma':>9} {'spread':>8}")
    for c in cols:
        v = np.array(vals[c])
        if len(v) < 2:
            continue
        # IQR-based: one failed segmentation must not set the band
        sd = float((np.percentile(v, 75) - np.percentile(v, 25)) / 1.349)
        print(f"{c:18s} {np.median(v):10.3f} {sd:9.4f} "
              f"{100 * (v.max() - v.min()) / abs(np.median(v)):7.1f}%")

    ratios = [shape_ratios(m) for _, m, _, _ in rows]
    print("\n--- scale-free shape (camera distance cancels) ---")
    for k in ratios[0]:
        v = np.array([r[k] for r in ratios if k in r])
        print(f"{k:18s} {np.median(v):10.4f} {'':9} "
              f"{100 * (v.max() - v.min()) / abs(np.median(v)):7.1f}%")


if __name__ == "__main__":
    main()
