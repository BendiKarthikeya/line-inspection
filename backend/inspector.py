"""
Patch-based one-class anomaly detector for end-of-line visual inspection.

Trains on GOOD images only. Instead of collapsing each photo into a single
embedding (which hides a small stain inside a large frame, and lets a constant
background dominate the similarity), it keeps a bank of local patch features
and scores a new photo by how far its worst patch is from anything seen in the
golden set. That gives both a verdict and a map of WHERE the anomaly is.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms
from skimage import measure
from torchvision.models import resnet18, ResNet18_Weights

try:                                  # iPhone .HEIC photos
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif")
INPUT_SIZE = 256          # after crop, every photo is resized to this square
DEVICE = torch.device("cpu")


# --------------------------------------------------------------------------
# capture geometry: the camera is fixed above the table, so the product sits
# in a known sub-rectangle of the frame. Cropping to it is optional -- the
# patch bank tolerates a constant background -- but it sharpens the product.
# --------------------------------------------------------------------------
@dataclass
class Roi:
    """Region of interest as fractions of the frame: 0..1."""
    x: float = 0.0
    y: float = 0.0
    w: float = 1.0
    h: float = 1.0

    def apply(self, img: Image.Image) -> Image.Image:
        if (self.x, self.y, self.w, self.h) == (0.0, 0.0, 1.0, 1.0):
            return img
        W, H = img.size
        box = (int(self.x * W), int(self.y * H),
               int((self.x + self.w) * W), int((self.y + self.h) * H))
        return img.crop(box)


def load_image(path_or_file, roi: Roi | None = None,
               normalize: bool = False) -> Image.Image:
    img = Image.open(path_or_file)
    img = ImageOps.exif_transpose(img)          # honour phone orientation
    img = img.convert("RGB")
    if roi is not None:
        img = roi.apply(img)
    if normalize:
        img = normalize_part(img)
    return img



# --------------------------------------------------------------------------
# part normalisation
#
# Handheld photos vary in angle, distance and framing far more than the part
# itself does. If that variation is left in, "normal" has to be defined widely
# enough to cover it -- and a real defect then fits inside the normal band.
# When the part is clearly separable from its background we cut it out, rotate
# it onto its own principal axis and scale it to a fixed size, so every
# comparison is like-for-like and only the part itself can differ.
# --------------------------------------------------------------------------
def segment_part(img: Image.Image, res: int = 256, with_holes: bool = False):
    """Boolean mask of the largest high-contrast object, or None if unclear.

    `res` is the working resolution. 256 is plenty for cropping and alignment,
    but edge-defect detection needs the full frame: a nick a few pixels across
    in the original is gone entirely once the photo is squeezed to 256.

    Interior holes are filled by default, since cropping and outline tracing
    only care about the outer boundary. Pass `with_holes` to get back
    `(filled, unfilled)` as well, which is what hole measurement needs.
    """
    from scipy import ndimage

    small = img.convert("L").resize((res, res))
    g = np.asarray(small, dtype=np.float32)

    # Otsu threshold
    hist, _ = np.histogram(g, bins=256, range=(0, 256))
    w = hist.cumsum()
    m = (hist * np.arange(256)).cumsum()
    valid = (w > 0) & (w < g.size)
    if not valid.any():
        return None
    between = np.zeros(256)
    between[valid] = ((m[-1] * w[valid] / g.size - m[valid]) ** 2
                      / (w[valid] * (g.size - w[valid])))
    t = int(np.argmax(between))

    # The part may come out as the dark side or the light side of the threshold.
    # Pick by which blob touches the frame border least: the background runs off
    # every edge, the part sits inside the frame.
    best = None
    for mask in (g <= t, g > t):
        lab, n = ndimage.label(mask)
        if n == 0:
            continue
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        blob = lab == (int(np.argmax(sizes)) + 1)
        frac = blob.mean()
        if not (0.04 < frac < 0.85):        # too small to be the part, or the background
            continue
        border = np.concatenate([blob[0], blob[-1], blob[:, 0], blob[:, -1]]).mean()
        filled = ndimage.binary_fill_holes(blob)
        if best is None or border < best[1]:
            best = (filled, border, blob)
    if best is None or best[1] > 0.5:       # even the better blob runs off the frame
        return None
    return (best[0], best[2]) if with_holes else best[0]


def _min_size(box, size, frac: float = 0.11):
    """Grow a box about its centre until it is big enough to see.

    A cut-off tab can be a genuinely tiny fraction of the frame; drawn at true
    size on a thumbnail it comes out smaller than its own label. Growing it
    keeps the centre honest while making it legible.
    """
    if box is None:
        return None
    W, H = size
    want = min(W, H) * frac
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    w, h = max(w, want), max(h, want)
    x, y = cx - w / 2, cy - h / 2
    x, y = min(max(x, 0.0), W - w), min(max(y, 0.0), H - h)   # keep it on the photo
    return [x, y, min(w, W), min(h, H)]


def _bbox(pts, pad: float = 0.0) -> list[float] | None:
    """Axis-aligned box round some points, as [x, y, w, h]; pad is a fraction."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) == 0:
        return None
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    return [float(x0 - dx), float(y0 - dy),
            float(x1 - x0 + 2 * dx), float(y1 - y0 + 2 * dy)]


def hole_metrics(img: Image.Image, res: int = 512, box_of=None) -> dict | None:
    """Measure the punched hole relative to the part itself.

    Reported as an *area ratio* (hole area / part area) because that is
    invariant under any affine view change: tilting the camera shrinks the hole
    and the part by the same factor, so the ratio holds. An absolute diameter in
    pixels would just track how far away the camera was.

    `roundness` is the hole's area against its bounding ellipse -- a clean punch
    is near 1.0, a torn or oval hole drops below.
    """
    from scipy import ndimage

    seg = segment_part(img, res, with_holes=True)
    if seg is None:
        return None
    filled, unfilled = seg
    holes = filled & ~unfilled
    lab, n = ndimage.label(holes)
    if n == 0:
        return None
    sizes = ndimage.sum(holes, lab, range(1, n + 1))
    hole = lab == (int(np.argmax(sizes)) + 1)

    ha, pa = float(hole.sum()), float(filled.sum())
    if ha < 20:                       # a few stray pixels, not the punched hole
        return None
    ys, xs = np.nonzero(hole)
    w = float(xs.max() - xs.min() + 1)
    h = float(ys.max() - ys.min() + 1)
    out = {"area_ratio": ha / pa,
           "diameter_ratio": float(np.sqrt(ha / pa)),
           "roundness": ha / (np.pi * (w / 2) * (h / 2)),
           "n_holes": int(n)}
    if box_of is not None:                       # in the original photo's pixels
        W0, H0 = box_of.size
        out["box"] = [float(xs.min() * W0 / res), float(ys.min() * H0 / res),
                      float(w * W0 / res), float(h * H0 / res)]
    return out


def normalize_part(img: Image.Image, out_size: int = 320) -> Image.Image:
    """Crop to the part, rotate onto its principal axis, scale to a fixed box."""
    return _normalize(img, out_size)[0]


def norm_to_raw(pts: np.ndarray, tf: dict | None) -> np.ndarray:
    """Map points from the normalised square back onto the original photo.

    Normalisation is rotate-about-centre, crop, scale, letterbox; this undoes
    that chain so a defect found in normalised space can be drawn on the photo
    the operator actually took.
    """
    if tf is None:
        return pts
    q = (np.asarray(pts, dtype=float) - tf["off"]) / tf["scale"] + tf["origin"]
    t = np.radians(tf["angle"])
    inv = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return (q - tf["centre"]) @ inv.T + tf["centre"]


SHAPE_NAMES = ("fill", "aspect", "compactness")


def part_descriptors(img: Image.Image, size: int = 256) -> np.ndarray | None:
    """Rotation-robust numbers describing the part's outline.

    Texture scoring deliberately throws away absolute size and framing, which
    also throws away outline differences -- a missing tab, a wrong profile.
    Direct silhouette overlap is too noisy to recover them: a few degrees of
    alignment error moves it more than a real shape change does. These three
    scalars survive that noise.

      fill        area / bounding-box area  -- how much of its box the part fills
      aspect      box width / height
      compactness perimeter^2 / area        -- how ragged the outline is
    """
    sil = _normalize(img, size)[1]
    if sil is None:
        return None
    m = np.asarray(sil) > 127
    ys, xs = np.nonzero(m)
    if len(xs) < 16:
        return None
    h = float(ys.max() - ys.min() + 1)
    w = float(xs.max() - xs.min() + 1)
    area = float(m.sum())
    edge = np.logical_xor(m, np.roll(m, 1, 0)) | np.logical_xor(m, np.roll(m, 1, 1))
    perim = float(edge.sum())
    return np.array([area / (w * h), w / h, perim ** 2 / max(area, 1.0)],
                    dtype=np.float32)


def robust_z(x: np.ndarray, ref: np.ndarray) -> float:
    """Largest robust z-score of x against the reference rows (median/MAD)."""
    med = np.median(ref, axis=0)
    mad = np.median(np.abs(ref - med), axis=0) * 1.4826
    return float(np.max(np.abs(x - med) / np.clip(mad, 1e-3, None)))


def _normalize(img: Image.Image, out_size: int = 320, want_tf: bool = False):
    """-> (normalised RGB, aligned silhouette as an L-mode image or None[, transform])"""
    mask = segment_part(img)
    if mask is None:
        return (img, None, None) if want_tf else (img, None)

    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    y, x = ys - cy, xs - cx
    cov = np.array([[(x * x).mean(), (x * y).mean()],
                    [(x * y).mean(), (y * y).mean()]])
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, int(np.argmax(evals))]
    angle = float(np.degrees(np.arctan2(major[1], major[0])))

    # the principal axis is 180-degree ambiguous; pick the flip that puts the
    # heavier end of the part on the same side every time
    proj = x * major[0] + y * major[1]
    if ((proj ** 3).mean()) < 0:
        angle += 180.0

    W, H = img.size
    sx, sy = W / 256.0, H / 256.0
    full_c = (cx * sx, cy * sy)
    rot = img.rotate(angle, resample=Image.BICUBIC, center=full_c,
                     fillcolor=(255, 255, 255))
    mrot = (Image.fromarray((mask * 255).astype(np.uint8))
            .resize((W, H), Image.NEAREST)
            .rotate(angle, resample=Image.NEAREST, center=full_c, fillcolor=0))

    bb = np.asarray(mrot) > 127
    ys2, xs2 = np.nonzero(bb)
    if len(xs2) == 0:
        return (img, None, None) if want_tf else (img, None)

    # Blank everything that is not the part. Whatever is left in the corners --
    # table, cloth, a thumb, the letterbox padding -- differs from shot to shot
    # and would otherwise be scored as if it were part of the product.
    flat_bg = np.asarray(rot).copy()
    flat_bg[~bb] = 128
    rot = Image.fromarray(flat_bg)

    pad = 0.04
    x0, x1 = xs2.min(), xs2.max()
    y0, y1 = ys2.min(), ys2.max()
    px, py = int((x1 - x0) * pad) + 2, int((y1 - y0) * pad) + 2
    box = (max(x0 - px, 0), max(y0 - py, 0), min(x1 + px, W), min(y1 + py, H))
    crop = rot.crop(box)
    sil_crop = mrot.crop(box)

    # letterbox onto a square so the aspect ratio is preserved
    # letterbox both the same way, so the silhouette stays registered to the crop
    scale = min(out_size / crop.size[0], out_size / crop.size[1])
    new_wh = (max(int(crop.size[0] * scale), 1), max(int(crop.size[1] * scale), 1))
    off = ((out_size - new_wh[0]) // 2, (out_size - new_wh[1]) // 2)

    canvas = Image.new("RGB", (out_size, out_size), (128, 128, 128))
    canvas.paste(crop.resize(new_wh, Image.BICUBIC), off)
    sil = Image.new("L", (out_size, out_size), 0)
    sil.paste(sil_crop.resize(new_wh, Image.NEAREST), off)
    if want_tf:
        tf = {"angle": angle, "centre": np.array(full_c), "origin": np.array(box[:2]),
              "scale": scale, "off": np.array(off)}
        return canvas, sil, tf
    return canvas, sil

_TF = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class FeatureExtractor:
    """ResNet18 layer2+layer3 feature maps, concatenated at layer2 resolution."""

    def __init__(self):
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        net.eval().to(DEVICE)
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net
        self.grid = INPUT_SIZE // 8          # layer2 stride is 8 -> 32x32
        self.dim = 128 + 256

    @torch.no_grad()
    def __call__(self, imgs: list[Image.Image]) -> np.ndarray:
        """-> (N, grid*grid, dim) float32 patch features."""
        x = torch.stack([_TF(im) for im in imgs]).to(DEVICE)
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        x = n.layer1(x)
        f2 = n.layer2(x)                      # (N,128,32,32)
        f3 = n.layer3(f2)                     # (N,256,16,16)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], dim=1)        # (N,384,32,32)
        # local average pooling: each patch also sees its neighbours
        f = F.avg_pool2d(f, kernel_size=3, stride=1, padding=1)
        f = f.flatten(2).transpose(1, 2)      # (N, 1024, 384)
        f = F.normalize(f, dim=2)             # cosine geometry
        return f.cpu().numpy().astype(np.float32)



# --------------------------------------------------------------------------
# edge inspection: small nicks and cuts in the cut edge
#
# A bad cut is a *local* excursion in an otherwise smooth boundary, often only
# a few pixels deep. Matching whole contours against reference parts cannot see
# it -- the defect is far smaller than the natural difference between two good
# parts. So this compares the edge against itself: trace the boundary at full
# resolution, smooth it to get the line the cut *should* have followed, and
# look for places that depart from it.
#
# Being self-referential, it needs no reference part, and is unaffected by
# camera distance, rotation or tilt.
# --------------------------------------------------------------------------
EDGE_RES = 1024


def _smooth_closed(a: np.ndarray, win: int) -> np.ndarray:
    """Circular moving average -- the boundary is a loop, so it wraps."""
    k = np.ones(win) / win
    pad = np.concatenate([a[-win:], a, a[:win]])
    return np.convolve(pad, k, mode="same")[win:-win]


def edge_profile(img: Image.Image, res: int = EDGE_RES, smooth_frac: float = 0.02):
    """-> (residual per boundary point, boundary points, scale) or None.

    The residual is how far the real edge sits from the smoothed edge, in units
    of the part's own size, so it means the same thing at any camera distance.
    """
    mask = segment_part(img, res)
    if mask is None:
        return None
    loops = measure.find_contours(np.pad(mask.astype(float), 1), 0.5)
    if not loops:
        return None
    pts = max(loops, key=len)[:, ::-1]
    if len(pts) < 64:
        return None

    # aspect must be restored before measuring: segment_part works on a square
    W, H = img.size
    pts = pts * np.array([W / res, H / res])
    scale = float(np.sqrt(mask.sum())) * np.sqrt((W / res) * (H / res))

    win = max(int(len(pts) * smooth_frac) | 1, 5)
    ideal = np.stack([_smooth_closed(pts[:, 0], win), _smooth_closed(pts[:, 1], win)], axis=1)
    resid = np.linalg.norm(pts - ideal, axis=1) / max(scale, 1e-6)
    return resid, pts, scale


def edge_defect_score(img: Image.Image, res: int = EDGE_RES) -> tuple[float, int] | None:
    """Worst local edge excursion, and where it is as a percentage round the loop."""
    prof = edge_profile(img, res)
    if prof is None:
        return None
    resid, _, _ = prof
    return float(np.percentile(resid, 99.8)), int(np.argmax(resid) * 100 / len(resid))


# --------------------------------------------------------------------------
# outline inspection: are the cuts and curves right?
# --------------------------------------------------------------------------
N_POINTS = 256          # contour is resampled to this many equally spaced points


def contour_of(img: Image.Image) -> np.ndarray | None:
    """Outer boundary of the part, as an ordered closed loop of points."""
    mask = segment_part(img)
    if mask is None:
        return None
    padded = np.pad(mask.astype(float), 1)          # so a part touching the edge closes
    loops = measure.find_contours(padded, 0.5)
    if not loops:
        return None
    return max(loops, key=len)[:, ::-1]             # (row, col) -> (x, y)


def resample(points: np.ndarray, n: int = N_POINTS) -> np.ndarray:
    """Equally spaced points around the loop, so alignment compares like with like."""
    closed = np.vstack([points, points[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    if arc[-1] <= 0:
        return None
    want = np.linspace(0, arc[-1], n, endpoint=False)
    return np.stack([np.interp(want, arc, closed[:, 0]),
                     np.interp(want, arc, closed[:, 1])], axis=1)


def affine_normalize(pts: np.ndarray) -> np.ndarray:
    """Centre, then whiten by the shape's own covariance.

    Whitening is what buys tolerance to camera angle: a tilt foreshortens the
    part along one axis, and whitening undoes exactly that kind of stretch. The
    price is that genuine overall-proportion errors are absorbed too -- this
    check is about the outline's cuts and curves, not the part's proportions.
    """
    p = pts - pts.mean(axis=0)
    cov = np.cov(p.T)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 1e-9, None)
    w = evecs @ np.diag(evals ** -0.5) @ evecs.T
    p = p @ w.T
    return p / np.sqrt((p ** 2).sum(axis=1).mean())      # unit RMS radius


def similarity_normalize(pts: np.ndarray) -> np.ndarray:
    """Centre and rescale only -- keeps the part's proportions, so a part cut to
    the wrong width or height still shows up. Costs tolerance to camera tilt."""
    p = pts - pts.mean(axis=0)
    return p / np.sqrt((p ** 2).sum(axis=1).mean())


def signature(img: Image.Image, whiten: bool = True, with_points: bool = False):
    """Normalised outline. `with_points` also returns the same contour in the
    original photo's pixels, so a deviation can be pointed at on the image."""
    c = contour_of(img)
    if c is None or len(c) < 32:
        return (None, None) if with_points else None
    r = resample(c)
    if r is None:
        return (None, None) if with_points else None
    sig = affine_normalize(r) if whiten else similarity_normalize(r)
    if not with_points:
        return sig
    W, H = img.size
    # contour_of works on a padded 256-square mask; undo the pad and the squash
    raw = (r - 1.0) * np.array([W / 256.0, H / 256.0])
    return sig, raw


def _procrustes(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    """Best rotation taking b onto a; returns (rms error, rotated b)."""
    u, _, vt = np.linalg.svd(b.T @ a)
    rot = u @ vt
    if np.linalg.det(rot) < 0:                      # keep it a rotation, not a flip
        u[:, -1] *= -1
        rot = u @ vt
    br = b @ rot
    return float(np.sqrt(((a - br) ** 2).sum(axis=1).mean())), br


def compare(test: np.ndarray, ref: np.ndarray, allow_mirror: bool = False):
    """Best alignment over start point (and optionally mirroring).

    Returns (score, per-point deviation, mirrored?). Score is the 95th percentile
    deviation -- a local defect shows up there while a couple of noisy boundary
    pixels do not.
    """
    best = None
    variants = [(ref, False)]
    if allow_mirror:
        variants.append((ref[::-1] * np.array([-1.0, 1.0]), True))
    for cand, mirrored in variants:
        for shift in range(len(cand)):
            rolled = np.roll(cand, shift, axis=0)
            rms, aligned = _procrustes(test, rolled)
            if best is None or rms < best[0]:
                dev = np.linalg.norm(test - aligned, axis=1)
                best = (rms, dev, mirrored)
    return float(np.percentile(best[1], 95)), best[1], best[2]


def score_against(test: np.ndarray, refs: list[np.ndarray], allow_mirror=False):
    """Deviation from the closest-matching good part."""
    out = min((compare(test, r, allow_mirror) for r in refs), key=lambda t: t[0])
    return out



# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def patch_distances(query: np.ndarray, bank: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Nearest-neighbour cosine distance from each query patch to the bank."""
    best = np.empty(len(query), dtype=np.float32)
    for i in range(0, len(query), chunk):
        sims = query[i:i + chunk] @ bank.T
        best[i:i + chunk] = 1.0 - sims.max(axis=1)
    return best


def image_score(dists: np.ndarray, pct: float = 99.0) -> float:
    """One number per image: near-worst patch, robust to a single hot pixel."""
    return float(np.percentile(dists, pct))


# a median this small means the query is essentially a duplicate of a master;
# dividing by it would turn ordinary noise into a huge ratio
CONTRAST_FLOOR = 0.002


def contrast_map(dists: np.ndarray, floor: float = CONTRAST_FLOOR) -> np.ndarray:
    """Rescale patch distances by the image's own typical distance.

    Absolute distance answers "how far is this patch from anything good", which
    conflates two very different things: a mark on one spot, and a photo that is
    simply darker or closer than the golden set. The second lifts *every* patch
    at once, so on a handheld line it swamps the first -- a clean part shot in
    poor light can out-score a defective part shot well.

    Dividing by the median makes each patch relative to that photo's own normal
    level. A uniform shift cancels; a local defect, which leaves the median
    alone, stands out at its full size. Use it when the defect is small and the
    lighting is not controlled.
    """
    return dists / max(float(np.median(dists)), floor)


_SOURCE_OF = {"outline": "edge", "surface": "surface", "hole": "hole", "dimension": "edge"}


def _overlap(a, b) -> float:
    """Fraction of the SMALLER box covered by the other. A small box sitting
    inside a big one is the same finding twice, however different their areas."""
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1 = min(a[0] + a[2], b[0] + b[2])
    y1 = min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    small = min(a[2] * a[3], b[2] * b[3])
    return inter / small if small > 0 else 0.0


def _scale_confidence(score: float | None, lo: float, hi: float) -> float | None:
    """Map raw deviation/anomaly score -> 0..1 confidence that the part is good.

    Scores <= lo receive 1.00 (within normal good variation).
    Scores between lo and hi scale linearly from 1.00 down to 0.50 (review threshold).
    Scores beyond hi decay smoothly from 0.50 down towards 0.05 rather than dropping
    hard to 0.00, giving a realistic non-zero confidence percentage.
    """
    if score is None:
        return None
    if score <= lo:
        return 1.0
    span = max(hi - lo, 1e-6)
    if score <= hi:
        return float(1.0 - 0.50 * ((score - lo) / span))
    excess = (score - hi) / span
    return float(max(0.05, 0.50 / (1.0 + excess)))


class Model:
    """A trained reference bank for one part type, plus its calibration."""

    def __init__(self, bank: np.ndarray, cal: dict, roi: Roi, grid: int, meta: dict,
                 normalize: bool = False, shapes: np.ndarray | None = None,
                 shape_cal: dict | None = None, contours: np.ndarray | None = None,
                 contour_cal: dict | None = None, hole_cal: dict | None = None,
                 contrast: bool = False, dim_cal: dict | None = None,
                 station: dict | None = None, edge_refs: np.ndarray | None = None,
                 edge_cal: dict | None = None):
        self.bank, self.cal, self.roi, self.grid, self.meta = bank, cal, roi, grid, meta
        self.normalize = normalize
        self.contrast = contrast        # score each patch against this photo's own
                                        # normal level rather than in absolute terms
        self.shapes = shapes            # legacy descriptor bank (opt-in --shape-check)
        self.shape_cal = shape_cal
        self.contours = contours        # (M, N, 2) normalised outlines of the good parts
        self.contour_cal = contour_cal
        self.hole_cal = hole_cal        # punched-hole size across the good parts
        self.dim_cal = dim_cal          # measured size of the good parts, in mm or px
        self.station = station          # camera calibration: scale, and the warp that
                                        # squares up a tilted view. Belongs to the LINE,
                                        # not the part -- every part on that line shares it
        self.spec_path = None           # specs/<part>.json, set by load(); drawing values
        self.edge_refs = edge_refs      # (M, N, 2) master outlines at full resolution,
        self.edge_cal = edge_cal        # in one frame -- what edges.py pinpoints cuts against

    # ---- persistence ----
    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {}
        if self.shapes is not None:
            extra["shapes"] = self.shapes
        if self.contours is not None:
            extra["contours"] = self.contours
        if self.edge_refs is not None:
            extra["edge_refs"] = self.edge_refs
        np.savez_compressed(
            path, bank=self.bank, **extra,
            sidecar=np.array(json.dumps({
                "cal": self.cal, "roi": asdict(self.roi),
                "grid": self.grid, "meta": self.meta,
                "normalize": self.normalize, "contrast": self.contrast,
                "shape_cal": self.shape_cal,
                "contour_cal": self.contour_cal, "hole_cal": self.hole_cal,
                "dim_cal": self.dim_cal, "station": self.station,
                "edge_cal": self.edge_cal,
            })),
        )

    @classmethod
    def load(cls, path: Path) -> "Model":
        z = np.load(path, allow_pickle=False)
        side = json.loads(str(z["sidecar"]))
        model = cls(z["bank"], side["cal"], Roi(**side["roi"]), side["grid"],
                   side["meta"], side.get("normalize", False),
                   z["shapes"] if "shapes" in z.files else None,
                   side.get("shape_cal"),
                   z["contours"] if "contours" in z.files else None,
                   side.get("contour_cal"), side.get("hole_cal"),
                   side.get("contrast", False),
                   # absent from every model trained before measurement existed;
                   # those keep working, with the dimension check simply off
                   side.get("dim_cal"), side.get("station"),
                   z["edge_refs"] if "edge_refs" in z.files else None,
                   side.get("edge_cal"))
        from specs import path_for
        model.spec_path = path_for(Path(path).stem)
        return model

    # ---- inference ----
    def score(self, img: Image.Image, fx: FeatureExtractor):
        feats = fx([img])[0]
        d = patch_distances(feats, self.bank)
        if self.contrast:
            d = contrast_map(d)
        return image_score(d), d.reshape(self.grid, self.grid)

    # ---- shape ----
    def shape_score(self, img: Image.Image) -> float | None:
        """How far this outline sits from the good parts, in robust z-units."""
        if self.shapes is None:
            return None
        d = part_descriptors(img)
        return None if d is None else robust_z(d, self.shapes)

    def shape_confidence(self, score: float | None) -> float | None:
        if score is None or not self.shape_cal:
            return None
        lo, hi = self.shape_cal["conf_lo"], self.shape_cal["conf_hi"]
        return _scale_confidence(score, lo, hi)

    # ---- outline ----
    def outline_score(self, img: Image.Image):
        """(deviation, where around the outline as a percentage, worst-region box)."""
        if self.contours is None:
            return None, None, None
        sig, raw = signature(img, whiten=self.contour_cal.get("whiten", True),
                             with_points=True)
        if sig is None:
            return None, None, None
        score, dev, _ = score_against(sig, list(self.contours))
        worst = int(np.argmax(dev))
        # take the run of points around the worst one that are also deviating,
        # so the box covers the whole bad stretch of edge rather than one pixel
        hot = dev >= max(np.percentile(dev, 97), dev[worst] * 0.5)
        idx = np.nonzero(hot)[0]
        near = idx[np.abs(idx - worst) <= len(dev) // 12]
        pts = raw[near if len(near) else [worst]]
        return float(score), int(worst * 100 / len(dev)), _bbox(pts, pad=0.03)

    def outline_confidence(self, score: float | None) -> float | None:
        if score is None or not self.contour_cal:
            return None
        lo, hi = self.contour_cal["conf_lo"], self.contour_cal["conf_hi"]
        return _scale_confidence(score, lo, hi)

    # ---- punched hole ----
    def hole_score(self, img: Image.Image):
        """(how far the hole size sits from normal in sigma, its size ratio).

        Compared as an area ratio against the part, which holds up under camera
        tilt and distance -- both scale the hole and the part together.
        """
        if not self.hole_cal:
            return None, None, None
        m = hole_metrics(img, box_of=img)
        if m is None:
            # Every good part has a hole, so finding none is not "no information"
            # -- it is a part with no hole punched, which is a defect in itself.
            return float("inf"), 0.0, None
        med, sig = self.hole_cal["median"], self.hole_cal["sigma"]
        return (abs(m["area_ratio"] - med) / max(sig, 1e-9), m["area_ratio"],
                m.get("box"))

    def hole_confidence(self, score: float | None) -> float | None:
        if score is None or not self.hole_cal:
            return None
        if not np.isfinite(score):          # no hole found where one is expected
            return 0.05
        lo, hi = self.hole_cal["conf_lo"], self.hole_cal["conf_hi"]
        return _scale_confidence(score, lo, hi)

    # ---- dimensions ----
    # ---- ArUco marker ----
    @property
    def marker(self) -> dict | None:
        return (self.station or {}).get("aruco")

    def find_marker(self, img: Image.Image):
        """The marker's corners in this photo, or None -- found once per scan."""
        if not self.marker:
            return None
        from aruco import detect
        return detect(img, self.marker["id"], self.marker["dict"])

    def clean_photo(self, img: Image.Image, corners) -> Image.Image:
        if corners is None:
            return img
        from aruco import paint_out_in_photo
        return paint_out_in_photo(img, corners)

    def measure(self, img: Image.Image, corners=None, searched: bool = False) -> dict | None:
        """Measure the part and compare every dimension against the masters.

        Answers a question none of the other checks can. Texture scoring
        normalises size away on purpose, so a part built 10% too small matches
        the bank perfectly and passes -- the patches all look right, there are
        just fewer of them. Only measuring catches that.
        """
        from measure import measure_part, prepare, shape_ratios, to_mm  # avoids a cycle

        if not self.dim_cal:
            return None
        unit = self.dim_cal.get("unit", "ratio")
        if unit == "mm" and self.marker and corners is None and not searched:
            corners = self.find_marker(img)       # inspect() has usually looked already
        view, px_per_mm = prepare(img, self.station, corners)
        if unit == "mm" and not px_per_mm:
            # Say so rather than stay silent: a missing table reads as "nothing to
            # report", and a wrong scale would be worse than no numbers at all.
            return {"unit": "mm", "px_per_mm": None, "features": {}, "worst_sigma": 0.0,
                    "n_holes": None, "rectified": False,
                    "error": ("Marker not visible — keep the whole marker and its white "
                              "border in the photo" if self.marker else "No mm scale")}
        m = measure_part(view, self.dim_cal.get("datum_offset"),
                         self.dim_cal.get("vcut_template"))
        if m is None:
            return None

        # "mm" needs a scale -- the marker, or a calibrated station. "ratio" is every
        # length over sqrt(area), which cancels camera distance exactly: it cannot
        # see a part uniformly the wrong size, but catches one of the wrong shape.
        if unit == "mm":
            vals = to_mm(m, px_per_mm)
        else:
            vals = shape_ratios(m)

        # Drawing values from specs/<part>.json win; anything not in the file, or a
        # part with no file, falls back to the golden masters. The file is re-read
        # when it changes, so a corrected tolerance needs no retraining.
        from specs import load as load_spec
        spec, spec_problems = load_spec(self.spec_path) if unit == "mm" else ({}, [])
        if unit != "mm" and self.spec_path is not None and self.spec_path.exists():
            spec_problems = [f"{self.spec_path.name} ignored: this model does not measure "
                             "in mm (train with --aruco-mm)"]

        sens = self.dim_cal.get("sensitivity", 4.0)
        feats = self.dim_cal.get("features", {})
        names = list(feats) + [n for n in spec if n not in feats]
        out, worst = {}, 0.0
        for name in names:
            v = vals.get(name)
            if v is None:
                continue
            ref = feats.get(name, {})
            s_ = spec.get(name.split("/")[0], {})
            # target: drawing nominal (file, then training flag), else masters' average
            target = s_.get("nominal", ref.get("nominal", ref.get("median")))
            tol = s_.get("tol", ref.get("tol"))
            if target is None or (tol is None and "sigma" not in ref):
                continue            # listed in the file but neither measured by the
                                    # masters nor given a tolerance: nothing to judge by
            dev = v - target
            sigma = max(ref.get("sigma", 0.0), abs(target) * 1e-4, 1e-9)
            z = abs(dev) / sigma

            # How far through the allowance this dimension sits. With a drawing
            # tolerance the allowance IS the tolerance; without one it is the
            # masters' own spread times the sensitivity.
            limit = abs(dev) / tol if tol is not None else z / max(sens, 1e-9)
            # the verdict follows the same allowance the table shows
            worst = max(worst, limit * sens)
            out[name] = {
                "value": float(v),
                "master": float(target),
                "physical": float(s_["nominal"]) if "nominal" in s_ else (float(ref["nominal"]) if "nominal" in ref else None),
                "golden_master": float(ref["median"]) if "median" in ref else None,
                "from_spec": "nominal" in s_ or "nominal" in ref,
                "reference": ("drawing" if ("nominal" in s_ or "nominal" in ref)
                              else "masters"),
                "dev": float(dev),
                "dev_pct": float(100 * dev / target) if target else None,
                "sigma": float(z), "tol": tol,
                "limit_pct": float(100 * limit),
                "status": "out" if limit > 1.0 else "watch" if limit > 0.5 else "ok",
            }
        return {"unit": unit, "px_per_mm": px_per_mm, "features": out,
                "worst_sigma": float(worst), "n_holes": m.get("n_holes"),
                "rectified": bool(self.station),
                "spec_file": (self.spec_path.name if self.spec_path is not None
                              and self.spec_path.exists() else None),
                "spec_problems": spec_problems}

    def dimension_confidence(self, meas: dict | None) -> float | None:
        """None when the check is report-only -- the measurements are still
        returned and shown, they just do not get a vote in the verdict."""
        if not meas or not meas["features"] or not self.dim_cal:
            return None
        if not self.dim_cal.get("enforce", False):
            return None
        lo, hi = self.dim_cal.get("conf_lo", 1.0), self.dim_cal.get("conf_hi", 5.0)
        return _scale_confidence(meas["worst_sigma"], lo, hi)

    def confidence(self, score: float) -> float:
        """Map raw anomaly distance -> 0..1 confidence that the part is good."""
        lo, hi = self.cal["conf_lo"], self.cal["conf_hi"]
        return _scale_confidence(score, lo, hi) or 0.05

    @staticmethod
    def verdict(conf: float) -> str:
        if conf >= 0.75:
            return "OK"
        if conf >= 0.51:
            return "REVIEW"
        return "NOT OKAY"

    def surface_regions(self, amap: np.ndarray, tf: dict | None, out_size: int,
                        raw_size: tuple[int, int], sil: Image.Image | None = None,
                        force: bool = False, max_regions: int = 4) -> list[dict]:
        """Every separate anomalous patch of surface, each boxed tightly.

        Replaces a single box round "the hottest 1% of cells", which grouped a
        stain and an unrelated speck into one frame, padded that by 12%, and --
        worst of all -- mapped the grid box's four corners back through the part's
        rotation and took the axis-aligned box of the result, which inflates a box
        on a part lying at 45 degrees by up to 40%.

        Now: the 32x32 map is resampled to the normalised canvas so edges land
        between cells; separate blobs stay separate boxes; each blob is cut at
        half its own peak so the box follows the defect rather than the feature
        extractor's blur around it; and the blob's own pixels are carried back to
        the photo, so rotation cannot inflate anything.

        `force` finds the strongest regions even when none crosses the reject
        limit -- used when the surface check is what failed the part, so there is
        still something to point at.
        """
        from scipy import ndimage

        lo, hi = self.cal["conf_lo"], self.cal["conf_hi"]
        S = out_size
        up = np.asarray(Image.fromarray(amap.astype(np.float32), mode="F")
                        .resize((S, S), Image.BILINEAR), dtype=np.float32)
        if sil is not None:
            # background and letterbox are painted flat grey and scored like any
            # other patch; nothing out there can be a defect ON the part
            inside = ndimage.binary_dilation(np.asarray(sil) > 127, iterations=4)
            up = np.where(inside, up, min(lo, float(up.min())))
        gmax = float(up.max())
        if gmax > hi:
            level = hi
        elif force and gmax > lo:
            level = lo + 0.6 * (gmax - lo)
        else:
            return []

        cell = S / amap.shape[0]
        lab, n = ndimage.label(up > level)
        W, H = raw_size
        out = []
        for i in range(1, n + 1):
            reg = lab == i
            if reg.sum() < 0.5 * cell * cell:            # smaller than half a patch
                continue
            peak = float(up[reg].max())
            if gmax <= hi and peak < lo + 0.8 * (gmax - lo):
                continue                                  # a lesser echo of the real one
            tight = reg & (up >= lo + 0.5 * (peak - lo))
            ys, xs = np.nonzero(tight)
            if len(xs) == 0:
                continue
            pts = np.column_stack([np.concatenate([xs, xs + 1]),
                                   np.concatenate([ys, ys + 1])]).astype(float)
            pts = norm_to_raw(pts, tf) if tf is not None else pts * [W / S, H / S]
            box = _bbox(pts)
            x0, y0 = max(box[0], 0.0), max(box[1], 0.0)
            x1, y1 = min(box[0] + box[2], W), min(box[1] + box[3], H)
            if x1 <= x0 or y1 <= y0:
                continue
            out.append({"box": [x0, y0, x1 - x0, y1 - y0], "kind": "surface",
                        "severity": float((peak - lo) / max(hi - lo, 1e-6)),
                        "source": "surface"})
        out.sort(key=lambda b: -b["severity"])
        return out[:max_regions]

    def surface_box(self, amap: np.ndarray, tf: dict | None, out_size: int,
                    raw_size: tuple[int, int]) -> list[float] | None:
        """The single strongest surface region -- kept for callers wanting one box."""
        r = self.surface_regions(amap, tf, out_size, raw_size, force=True, max_regions=1)
        return r[0]["box"] if r else None

    def edge_defects(self, img: Image.Image) -> list[dict]:
        """Every cut, nick or missing notch on the outline, against the masters."""
        if self.edge_refs is None or not self.edge_cal:
            return []
        from edges import find_edge_defects, outline      # avoids a cycle
        o = outline(img)
        return [] if o is None else find_edge_defects(o, self.edge_refs, self.edge_cal)

    def locate(self, raw, amap, tf, out_size, sil, failed, verdict,
               out_box, hole_box, hole_sig: float | None = None,
               hole_conf: float | None = None, meas: dict | None = None,
               max_boxes: int = 6) -> list[dict]:
        """Every place on the part worth pointing at, most serious first.

        Asks each check where it objects rather than drawing one box for whichever
        check happened to be least happy. On the defective sponge photos that was
        the difference between a box on the punched hole -- the hole check was
        marginally the lowest -- and a box on the visible cut in the edge.
        """
        found = self.edge_defects(raw)
        found += self.surface_regions(amap, tf, out_size, raw.size, sil,
                                      force=(failed == "surface"))

        # Hole / circle check: include if anomalous by size, confidence, or measurements
        hole_added = False
        if self.hole_cal and hole_sig is not None:
            lo, hi = self.hole_cal["conf_lo"], self.hole_cal["conf_hi"]
            if hole_sig > lo or failed == "hole" or (hole_conf is not None and hole_conf < 0.8):
                sev = float(max(1.0, (hole_sig - lo) / max(hi - lo, 1e-6))) if hole_sig > lo else 1.0
                if hole_box is not None:
                    found.append({"box": hole_box, "kind": "hole", "severity": sev,
                                  "source": "hole"})
                    hole_added = True
        elif failed == "hole" and hole_box is not None:
            found.append({"box": hole_box, "kind": "hole", "severity": 1.0,
                          "source": "hole"})
            hole_added = True

        if not hole_added and hole_box is not None and meas:
            hole_feats = [f for k, f in meas.get("features", {}).items()
                          if "hole" in k and f.get("status") in ("out", "watch")]
            if hole_feats:
                worst_sev = max(f["limit_pct"] / 100.0 for f in hole_feats)
                found.append({"box": hole_box, "kind": "hole",
                              "severity": float(worst_sev), "source": "hole"})

        if failed == "outline" and out_box is not None and not any(
                b["source"] == "edge" for b in found):
            # the coarse outline check objected but the fine one found nothing
            # specific; its own worst stretch is still the best pointer there is
            found.append({"box": out_box, "kind": "outline", "severity": 1.0,
                          "source": "outline"})

        # the check that failed the part leads, then each objecting source is represented
        source_failed = "hole" if (failed == "dimension" and meas and any(
            "hole" in k and f.get("status") == "out"
            for k, f in meas.get("features", {}).items())) else failed
        lead_source = _SOURCE_OF.get(source_failed, "")

        found.sort(key=lambda b: -b["severity"])
        kept = []
        # Ensure lead source and other objecting sources get at least one box represented
        for src in [lead_source, "hole", "edge", "surface", "outline"]:
            if not src:
                continue
            for b in found:
                if b["source"] == src and not any(_overlap(b["box"], k["box"]) > 0.6 for k in kept):
                    kept.append(b)
                    break

        # Fill remaining slots by overall defect severity
        for b in found:
            if len(kept) >= max_boxes:
                break
            if not any(_overlap(b["box"], k["box"]) > 0.6 for k in kept):
                kept.append(b)

        return kept[:max_boxes]

    def inspect(self, img: Image.Image, fx: FeatureExtractor):
        """`img` is the RAW photo. Texture scoring wants the part cut out and
        straightened; the outline check must see the original, since normalising
        redraws the very boundary it is trying to measure."""
        photo = img
        corners = self.find_marker(photo)
        # every check below works on the photo with the marker painted out: it is a
        # dark, sharp-edged square, and the part is found as exactly that. Only the
        # measurement goes back to the untouched photo, which needs the marker.
        raw = img = self.clean_photo(photo, corners)
        tf, out_size, sil = None, 320, None
        if self.normalize:
            img, sil, tf = _normalize(img, out_size, want_tf=True)
        score, amap = self.score(img, fx)
        tex_conf = self.confidence(score)

        # Surface and outline are different failure modes: a scuff leaves the
        # outline intact, a missing tab leaves the surface intact. A part has to
        # pass both, so the verdict follows whichever check is less happy.
        out_score, out_where, out_box = self.outline_score(raw)
        out_conf = self.outline_confidence(out_score)
        hole_sig, hole_ratio, hole_box = self.hole_score(raw)
        hole_conf = self.hole_confidence(hole_sig)
        meas = self.measure(photo, corners, searched=True)
        dim_conf = self.dimension_confidence(meas)

        # three independent ways to be wrong; a part has to clear all of them
        conf, failed = tex_conf, "surface"
        for c, name in ((out_conf, "outline"), (hole_conf, "hole")):
            if c is not None and c < conf:
                conf, failed = c, name
        verdict = self.verdict(conf)

        boxes = self.locate(raw, amap, tf, out_size, sil, failed, verdict,
                            out_box, hole_box, hole_sig, hole_conf,
                            meas) if verdict != "OK" else []
        # legacy single box: the strongest, grown until legible on a thumbnail
        box = _min_size(boxes[0]["box"], raw.size, frac=0.11) if boxes else None

        # Confidence saturates at 0.00 for anything past conf_hi, which tells an
        # operator a part is bad but not how bad, and reads as implausible next to
        # a part that is mostly fine. These two say that: how far the worst region
        # is beyond the normal band, and how much of the part is actually affected.
        lo, hi = self.cal["conf_lo"], self.cal["conf_hi"]
        severity = (score - lo) / max(hi - lo, 1e-6)
        affected = float((amap > hi).mean())

        return {"score": score, "confidence": conf, "texture_confidence": tex_conf,
                "severity": float(severity), "affected_frac": affected,
                "outline_score": out_score, "outline_confidence": out_conf,
                "outline_where": out_where, "hole_sigma": hole_sig,
                "hole_ratio": hole_ratio, "hole_confidence": hole_conf,
                "dimension_confidence": dim_conf, "measurements": meas,
                "failed": failed, "defect_box": box, "defect_boxes": boxes,
                "raw_size": list(raw.size), "verdict": verdict, "anomaly_map": amap,
                "clean_photo": raw}
