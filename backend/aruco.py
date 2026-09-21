"""
Real millimetres from one ArUco marker in every photo.

A printed square of known size lies beside the part. Its four corners are found
in each photo, which fixes how many pixels make a millimetre IN THAT PHOTO -- so
a camera that is nudged, raised or held by hand still measures correctly, where a
one-time calibration silently goes wrong the moment the camera moves.

    marker : DICT_4X4_50, ID 0, printed 40 mm across the outer black square
             (docs/aruco-marker-DICT_4X4_50-id0-40mm.pdf)

From the corners the photo is warped to a true top-down view at a known number of
pixels per millimetre. That one step sets the scale and removes camera tilt. The
marker is then painted out, because it is a dark, high-contrast square and the
part is found as exactly that: left in, it could be taken for the part.

What one marker cannot do well: correct a strong tilt far from the marker. Its
four corners are close together, so the perspective they imply is extrapolated
across the part. Keep the camera roughly square to the table and the marker close
beside the part. Four markers would fix this if it ever matters.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

DICTIONARY = "DICT_4X4_50"
MARKER_ID = 0
MARKER_MM = 39.0

# A marker smaller than this in the photo has corners too coarse to scale from.
MIN_SIDE_PX = 60


def _cv():
    import cv2                        # imported lazily: only marker stations need it
    return cv2


def _detector(cv2, dictionary: str, refine: bool):
    aruco = cv2.aruco
    d = aruco.getPredefinedDictionary(getattr(aruco, dictionary))
    p = aruco.DetectorParameters()
    p.cornerRefinementMethod = aruco.CORNER_REFINE_APRILTAG if refine else aruco.CORNER_REFINE_NONE
    return aruco.ArucoDetector(d, p)


def _find(det, gray: np.ndarray, marker_id: int):
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return None
    for c, i in zip(corners, ids.ravel()):
        if int(i) == marker_id:
            return c.reshape(4, 2).astype(np.float64)
    return None


def detect(img: Image.Image, marker_id: int = MARKER_ID,
           dictionary: str = DICTIONARY, search_side: int = 1600) -> np.ndarray | None:
    """Corners of the marker in photo pixels, (4, 2) as TL, TR, BR, BL, or None.

    Two passes. The search runs on a copy shrunk to `search_side`: scanning a full
    12 MP frame of textured fabric for the pattern took 1.35 s. The corners are
    then refined at full resolution on just a patch around the marker, so the
    speed-up costs no accuracy.

    Refinement is AprilTag's, chosen by measurement: on a synthetic marker of
    known size it reported the side to within 0.01%, where the default and the
    sub-pixel refinements came in 0.2-0.5% short -- a bias that would shrink every
    measurement on the part by the same amount.
    """
    cv2 = _cv()
    gray = np.asarray(img.convert("L"))
    H, W = gray.shape
    k = min(1.0, search_side / max(H, W))
    small = gray if k == 1.0 else cv2.resize(gray, (round(W * k), round(H * k)),
                                             interpolation=cv2.INTER_AREA)
    rough = _find(_detector(cv2, dictionary, refine=(k == 1.0)), small, marker_id)
    if rough is None:
        return None
    if k == 1.0:
        q = rough
    else:
        rough = rough / k
        side = np.mean([np.linalg.norm(rough[i] - rough[(i + 1) % 4]) for i in range(4)])
        pad = side * 0.8                                  # include the white border
        x0, y0 = np.maximum(rough.min(0) - pad, 0).astype(int)
        x1, y1 = np.minimum(rough.max(0) + pad, [W, H]).astype(int)
        fine = _find(_detector(cv2, dictionary, refine=True), gray[y0:y1, x0:x1], marker_id)
        q = rough if fine is None else fine + [x0, y0]
    side = np.mean([np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)])
    return q if side >= MIN_SIDE_PX else None


def corner_angle_error(q: np.ndarray) -> float:
    """Largest departure of the marker's corners from 90 degrees -- the camera tilt
    as the marker sees it. Under about 3 degrees is square enough."""
    worst = 0.0
    for k in range(4):
        u, v = q[(k + 1) % 4] - q[k], q[(k - 1) % 4] - q[k]
        ang = np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)))
        worst = max(worst, abs(ang - 90.0))
    return float(worst)


def rectify(img: Image.Image, marker_mm: float = MARKER_MM, marker_id: int = MARKER_ID,
            dictionary: str = DICTIONARY, corners: np.ndarray | None = None,
            max_side: int = 6000):
    """-> (top-down view with the marker painted out, px_per_mm, info) or None.

    Pass `corners` when the marker has already been found, so a scan detects it
    once. The output keeps roughly the photo's own resolution: px_per_mm is taken
    from how big the marker already is, so nothing is blown up or thrown away.
    """
    cv2 = _cv()
    q = detect(img, marker_id, dictionary) if corners is None else corners
    if q is None:
        return None

    side_px = float(np.mean([np.linalg.norm(q[k] - q[(k + 1) % 4]) for k in range(4)]))
    ppmm = side_px / marker_mm
    s = marker_mm * ppmm
    dst = np.array([[0, 0], [s, 0], [s, s], [0, s]], dtype=np.float64)
    H = cv2.getPerspectiveTransform(q.astype(np.float32), dst.astype(np.float32)).astype(np.float64)

    # frame the whole photo in the warped view, then shift it on-canvas
    W, Hh = img.size
    frame = np.array([[0, 0], [W, 0], [W, Hh], [0, Hh]], dtype=np.float64)
    fw = cv2.perspectiveTransform(frame.reshape(-1, 1, 2), H).reshape(-1, 2)
    lo, hi = fw.min(0), fw.max(0)
    size = np.minimum(hi - lo, max_side)
    T = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]], dtype=np.float64)
    M = T @ H
    rgb = np.asarray(img.convert("RGB"))
    view = cv2.warpPerspective(rgb, M, (int(size[0]), int(size[1])),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    mk = cv2.perspectiveTransform(q.reshape(-1, 1, 2), M).reshape(-1, 2)
    view = paint_out(view, mk)
    info = {"marker_side_px": side_px, "tilt_deg": corner_angle_error(q)}
    return Image.fromarray(view), float(ppmm), info


def paint_out(rgb: np.ndarray, quad: np.ndarray, margin: float = 0.30) -> np.ndarray:
    """Fill the marker and its white margin with the surrounding background.

    The fill colour is the median of a ring just outside the marker's quiet zone,
    so it blends with whatever the part is lying on.
    """
    cv2 = _cv()
    c = quad.mean(0)
    grown = c + (quad - c) * (1 + 2 * margin)
    ring = c + (quad - c) * (1 + 2 * margin + 0.35)
    mask_in = np.zeros(rgb.shape[:2], np.uint8)
    mask_ring = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask_in, grown.round().astype(np.int32), 1)
    cv2.fillConvexPoly(mask_ring, ring.round().astype(np.int32), 1)
    ring_px = rgb[(mask_ring == 1) & (mask_in == 0)]
    fill = np.median(ring_px, axis=0) if len(ring_px) else np.array([255, 255, 255])
    out = rgb.copy()
    out[mask_in == 1] = fill.astype(np.uint8)
    return out


def paint_out_in_photo(img: Image.Image, corners: np.ndarray | None) -> Image.Image:
    """The original photo with the marker painted out, for the checks that work on
    the photo as taken (surface, outline, hole, defect boxes). Unchanged without
    a marker."""
    if corners is None:
        return img
    return Image.fromarray(paint_out(np.asarray(img.convert("RGB")), corners))


def marker_image(side_px: int = 1000, marker_id: int = MARKER_ID,
                 dictionary: str = DICTIONARY) -> Image.Image:
    """The marker itself, for printing."""
    cv2 = _cv()
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    return Image.fromarray(cv2.aruco.generateImageMarker(d, marker_id, side_px))
