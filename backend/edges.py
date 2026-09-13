"""
Pinpointing edge defects: every cut, nick, tear or missing notch as its own box.

The surface heat map cannot do this job. On the sponge the real defects are
extra cuts in the edge, and across the defective test photos the anomaly map
peaked at 17-65% of its reject limit without a single cell crossing it -- so a
box drawn round "the hottest patch" was a guess, and on one photo covered most
of the part. The existing outline check is no better placed: it compares at
256px, where a 1.5mm nick is about one pixel, and reports only its single worst
stretch.

This compares the part's outline against the masters' outlines at full
resolution, point by point, and returns every stretch that departs from all of
them. Design notches present on the masters are part of the reference, so they
never flag; only what differs from every good part does.

Three things make that work on real photos:

* ALIGNMENT IS A HOMOGRAPHY. A flat part under a tilted camera is exactly a
  projective warp. An affine fit cannot absorb it, and on tilted good photos it
  strung false boxes all the way round the outline -- 4 of 12 good test photos.

* THE FIT IS TRIMMED. The worst 10% of point pairs are left out of every fit, so
  a real cut cannot drag the alignment toward itself and hide.

* A POINT MUST DIFFER FROM EVERY MASTER. Per point, the distance kept is the
  minimum over all masters, so natural variation that any one good part shows is
  not a defect.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from inspector import segment_part
from measure import _contour, _shoelace, smooth_closed

RES = 1536          # segmentation resolution; a nick is a few pixels at 256
N = 1536            # outline samples; ~8px apart on a 3000px-wide sponge photo
N_COARSE = 256      # samples used only to find the rough pose


# --------------------------------------------------------------------------
# outline
# --------------------------------------------------------------------------
def outline(img: Image.Image) -> dict | None:
    """Evenly spaced outline in photo pixels, plus a scale-free copy."""
    seg = segment_part(img, RES)
    if seg is None:
        return None
    c = _contour(seg, img.size)
    if c is None or len(c) < 64:
        return None
    closed = np.vstack([c, c[:1]])
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))])
    if arc[-1] <= 0:
        return None
    t = np.linspace(0, arc[-1], N, endpoint=False)
    raw = np.column_stack([np.interp(t, arc, closed[:, 0]),
                           np.interp(t, arc, closed[:, 1])])
    # just enough smoothing to take the fibre fuzz off a fabric edge; a real nick
    # spans many samples and survives it
    raw = smooth_closed(raw, 3 / N)

    W, H = img.size
    # where the outline runs along the frame edge it is the photo's border, not the
    # part's, and must never be reported as a cut
    e = max(W, H) / RES * 3.0
    onframe = ((raw[:, 0] < e) | (raw[:, 1] < e) |
               (raw[:, 0] > W - e) | (raw[:, 1] > H - e))
    s = float(np.sqrt(_shoelace(raw)))
    if s <= 0:
        return None
    return {"raw": raw, "norm": (raw - raw.mean(0)) / s, "s": s, "onframe": onframe}


# --------------------------------------------------------------------------
# alignment
# --------------------------------------------------------------------------
def _rot(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _apply(M, p):
    q = np.column_stack([p, np.ones(len(p))]) @ M.T
    return q[:, :2] / q[:, 2:3]


def _similarity(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, sv, vt = np.linalg.svd(b.T @ a)
    D = np.diag([1.0, np.sign(np.linalg.det(u @ vt))])     # a rotation, never a flip
    A = ((sv * np.diag(D)).sum() / max((a ** 2).sum(), 1e-12)) * (u @ D @ vt)
    M = np.eye(3)
    M[:2, :2], M[:2, 2] = A, md - ms @ A.T
    return M


def _affine(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    A = np.linalg.lstsq(src - ms, dst - md, rcond=None)[0].T
    M = np.eye(3)
    M[:2, :2], M[:2, 2] = A, md - ms @ A.T
    return M


def _homography(src, dst):
    """Normalised DLT. Unnormalised DLT on coordinates of this size is badly
    conditioned and wanders on noise."""
    def cond(p):
        m = p.mean(0)
        d = max(np.sqrt(((p - m) ** 2).sum(1)).mean() / np.sqrt(2), 1e-12)
        return np.array([[1 / d, 0, -m[0] / d], [0, 1 / d, -m[1] / d], [0, 0, 1]])
    Ts, Td = cond(src), cond(dst)
    a = np.column_stack([src, np.ones(len(src))]) @ Ts.T
    b = np.column_stack([dst, np.ones(len(dst))]) @ Td.T
    z = np.zeros((len(a), 3))
    A = np.vstack([np.hstack([-a, z, a * b[:, :1]]),
                   np.hstack([z, -a, a * b[:, 1:2]])])
    H = np.linalg.inv(Td) @ np.linalg.svd(A)[2][-1].reshape(3, 3) @ Ts
    return H / H[2, 2]


_FIT = {"s": _similarity, "a": _affine, "h": _homography}


def icp(src, tree, dst, M, schedule: str):
    """Iterative closest point; one letter of `schedule` per iteration.

    Starts rigid and loosens: a homography fitted to bad correspondences will
    happily fold the outline onto itself, so it only gets a say once similarity
    and affine have put every point near its true partner.
    """
    for k in schedule:
        d, j = tree.query(_apply(M, src))
        keep = d <= np.percentile(d, 90)       # a real cut must not pull the fit
        M = _FIT[k](src[keep], dst[j[keep]])
    return M, float(np.median(tree.query(_apply(M, src))[0]))


def rough_pose(src, dst, tree=None):
    """Best similarity pose over twelve starting rotations, on a sparse outline."""
    step = max(len(src) // N_COARSE, 1)
    s, d = src[::step], dst[::max(len(dst) // N_COARSE, 1)]
    t = cKDTree(d)
    best = None
    for th in np.radians(np.arange(0, 360, 30)):
        M, e = icp(s, t, d, _rot(th), "ssssss")
        if best is None or e < best[1]:
            best = (M, e)
    return best[0]


def align(src, dst, tree, M0):
    return icp(src, tree, dst, M0, "sssaaahhhh")


# --------------------------------------------------------------------------
# reference set
# --------------------------------------------------------------------------
def build_refs(outlines: list[dict]):
    """Put every master outline into one common frame, and learn how far good
    outlines normally sit from each other.

    -> (refs (M, N, 2) float32, cal dict) or (None, None)

    Aligning the masters to each other once, here, means a live photo needs only
    ONE rotation search (against the anchor) instead of one per master -- the
    difference between about a second and about six per scan.
    """
    good = [o for o in outlines if o is not None and not o["onframe"].any()]
    if len(good) < 4:
        return None, None

    # anchor on the master closest to all the others, so the frame is typical
    probe = [o["norm"] for o in good]
    trees = [cKDTree(p) for p in probe]
    cost = np.zeros(len(good))
    poses = {}
    for i in range(len(good)):
        for j in range(len(good)):
            if i == j:
                continue
            M = rough_pose(probe[i], probe[j])
            M, e = align(probe[i], probe[j], trees[j], M)
            poses[i, j] = M
            cost[i] += e
    anchor = int(np.argmin(cost))
    refs = [probe[anchor] if i == anchor else _apply(poses[i, anchor], probe[i])
            for i in range(len(good))]

    # Leave-one-out: each master against the rest is exactly what a live good
    # part looks like to the check. Its 99th percentile distance is that part's
    # normal roughness.
    p99 = []
    for i in range(len(refs)):
        others = [r for k, r in enumerate(refs) if k != i]
        d = _nearest_over(refs[i], others)
        p99.append(float(np.percentile(d, 99)))
    # Median, not max: a couple of the masters are tilted enough that even a
    # homography leaves 30-60px of residual, and letting them set the threshold
    # would blind the check to every nick smaller than that.
    base = float(np.median(p99))
    cal = {"thr": 3.0 * base, "base_p99": base, "per_master_p99": p99,
           "anchor": anchor, "n": len(refs), "res": RES, "n_points": N}
    return np.stack(refs).astype(np.float32), cal


def _nearest_over(pts, refs, M0=None):
    """Per point: distance to the nearest point of whichever reference is closest."""
    best = np.full(len(pts), np.inf)
    M = np.eye(3) if M0 is None else M0
    for r in refs:
        t = cKDTree(r)
        Mr, _ = align(pts, r, t, M)
        best = np.minimum(best, t.query(_apply(Mr, pts))[0])
    return best


# --------------------------------------------------------------------------
# localisation
# --------------------------------------------------------------------------
def _runs(flag: np.ndarray, min_len: int, gap: int) -> list[np.ndarray]:
    """Stretches of True around a closed loop, bridging gaps up to `gap` long."""
    n = len(flag)
    if not flag.any():
        return []
    if flag.all():
        return [np.arange(n)]
    start = int(np.argmin(flag))                 # rotate so we begin on a False
    idx = np.nonzero(np.roll(flag, -start))[0]
    groups, cur = [], [idx[0]]
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a <= gap:
            cur.append(b)
        else:
            groups.append(cur)
            cur = [b]
    groups.append(cur)
    return [(np.arange(g[0], g[-1] + 1) + start) % n
            for g in groups if g[-1] - g[0] + 1 >= min_len]


def find_edge_defects(o: dict, refs: np.ndarray, cal: dict,
                      max_boxes: int = 8) -> list[dict]:
    """Every stretch of outline that departs from all the masters.

    Two directions, because they catch different faults:
      * the part has an edge where no master does  -> a cut, tear, burr, extra nick
      * a master has an edge where this part does not -> a notch never cut, a tab
        missing; seen as master points far from this outline, voted back onto it

    Boxes are in ORIGINAL PHOTO PIXELS, [x, y, w, h], tight to the stretch with a
    margin proportional to how deep it goes, so a shallow nick is not lost inside
    an oversized frame and a deep tear is not clipped.
    """
    thr = cal["thr"]
    src = o["norm"]
    M0 = rough_pose(src, refs[cal["anchor"]])

    fwd = np.full(N, np.inf)
    votes = np.zeros(N)
    rdepth = np.zeros(N)
    for r in refs:
        t = cKDTree(r)
        M, _ = align(src, r, t, M0)
        p = _apply(M, src)
        fwd = np.minimum(fwd, t.query(p)[0])
        rd, ri = cKDTree(p).query(r)             # master point -> nearest part point
        far = rd > thr
        hit = np.zeros(N, bool)
        hit[ri[far]] = True
        votes += hit
        deep = np.zeros(N)
        np.maximum.at(deep, ri[far], rd[far])
        rdepth += deep
    rdepth /= np.maximum(votes, 1)               # mean depth among masters that voted
    votes /= len(refs)

    cut = fwd > thr
    # "Missing" needs most masters to agree AND the gap to be real. Agreement
    # alone flagged corners a hair rounder than the masters' -- consistent, so
    # every master voted, but a fraction of a millimetre and not worth a box.
    missing = (votes >= 0.75) & (rdepth >= 2.0 * thr) & ~cut
    flag = (cut | missing) & ~o["onframe"]

    s = o["s"]
    min_len = max(3, int(round(0.004 * N)))      # ~6 samples: a speck is not a cut
    out = []
    for g in _runs(flag, min_len=min_len, gap=4):
        pts = o["raw"][g]
        peak = float(fwd[g].max())
        depth = max(peak if cut[g].any() else float(rdepth[g].max()), thr) * s
        pad = max(0.35 * depth, 0.006 * s)
        x0, y0 = pts.min(0) - pad
        x1, y1 = pts.max(0) + pad
        is_cut = bool(cut[g].any())
        out.append({
            "box": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
            "kind": "cut" if is_cut else "missing",
            # how far past the threshold, 1.0 = just at it
            "severity": float(peak / thr) if is_cut else float(rdepth[g].max() / thr),
            "depth_px": float((peak if is_cut else rdepth[g].max()) * s),
            "length_px": float(np.hypot(*np.diff(pts, axis=0).T).sum()),
            "source": "edge",
        })
    out.sort(key=lambda b: -b["severity"])
    return out[:max_boxes]
