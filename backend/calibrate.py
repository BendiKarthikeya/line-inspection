"""
Station calibration from ONE photo of a sheet of paper.

    python calibrate.py --image ../data/calib/station1.jpg --out ../models/_station1.json

Put a sheet of A4 flat where the parts will sit, with nothing on it, and take
one photo with the camera exactly as it will be during inspection. That single
photo fixes two things at once:

  * SCALE. A4 is 210 x 297 mm by definition, so no ruler, no caliper and no
    typed part dimension is needed. The paper is the reference.

  * TILT. A camera that is not square to the table applies a projective
    distortion: one end of the part images larger than the other, and a punched
    round hole comes out as an ellipse. That is not rotation and no amount of
    aligning or rotating the image undoes it. Four corners of a known rectangle
    are exactly enough to solve for it and warp it away.

The result is a property of the STATION, not of the part -- every part that line
ever runs uses the same file. Re-shoot it only if the camera moves.

Nothing about this belongs in an inspection frame. Ruled paper under the part
would wreck both halves of the detector: segment_part finds the part as the
largest high-contrast blob and ruled paper is high-contrast everywhere, and the
patch bank would learn the grid as normal texture, so a part set down 2cm to the
left would read as anomalous.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.measure import approximate_polygon, find_contours

from inspector import load_image, segment_part

DETECT_RES = 1024


def find_sheet(img: Image.Image) -> np.ndarray | None:
    """The four corners of the paper, in original photo pixels, clockwise."""
    mask = segment_part(img, DETECT_RES)
    if mask is None:
        return None
    loops = find_contours(np.pad(mask.astype(float), 1), 0.5)
    if not loops:
        return None
    c = (max(loops, key=len) - 1)[:, ::-1]              # -> x, y
    W, H = img.size
    c = np.column_stack([c[:, 0] * W / DETECT_RES, c[:, 1] * H / DETECT_RES])

    # Loosen the straightness tolerance until the outline collapses to exactly
    # four corners. A sheet of paper is a quadrilateral; anything else in frame
    # will not reduce to one, which is the check as well as the detection.
    span = np.hypot(*(c.max(0) - c.min(0)))
    for tol in np.linspace(0.005, 0.08, 40) * span:
        poly = approximate_polygon(np.vstack([c, c[:1]]), tolerance=tol)[:-1]
        if len(poly) == 4:
            return order_corners(poly)
        if len(poly) < 4:
            return None
    return None


def order_corners(p: np.ndarray) -> np.ndarray:
    """Clockwise from the top-left, so the mapping is not a mirror or a quarter turn."""
    c = p[np.argsort(np.arctan2(*(p - p.mean(0)).T[::-1]))]
    start = int(np.argmin(c.sum(axis=1)))              # smallest x+y is top-left
    c = np.roll(c, -start, axis=0)
    # arctan2 ordering runs anticlockwise in image coordinates (y down); flip it
    u, v = c[1] - c[0], c[2] - c[1]
    if u[0] * v[1] - u[1] * v[0] < 0:          # numpy 2 dropped the 2-D cross
        c = c[[0, 3, 2, 1]]
    return c


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 mapping src -> dst from four point pairs (DLT, solved by SVD)."""
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.array(A, dtype=float))
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    q = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return q[:, :2] / q[:, 2:3]


def rectify(img: Image.Image, H: np.ndarray, out_size: tuple[int, int]) -> Image.Image:
    """Warp a photo into the calibrated overhead view.

    PIL's PERSPECTIVE transform wants the INVERSE map (output pixel -> input
    pixel), which is what it samples along; passing H itself silently produces a
    warp in the wrong direction.
    """
    Hi = np.linalg.inv(H)
    Hi = Hi / Hi[2, 2]
    return img.transform(out_size, Image.PERSPECTIVE, Hi.flatten()[:8],
                         resample=Image.BICUBIC, fillcolor=(255, 255, 255))


def assign_sides(corners: np.ndarray, w_mm: float, h_mm: float):
    """Which real side is which image side -> (along-top mm, along-right mm)."""
    side_a = np.hypot(*(corners[1] - corners[0]))       # top edge
    side_b = np.hypot(*(corners[2] - corners[1]))       # right edge
    return (w_mm, h_mm) if (side_a >= side_b) == (w_mm >= h_mm) else (h_mm, w_mm)


def obliquity(corners: np.ndarray, ww: float, hh: float) -> float:
    """How unevenly the sheet is foreshortened. 1.0 is square-on.

    Two edges of a known rectangle imply two independent px/mm figures. Square-on
    they agree; the more they disagree, the more the camera is looking across the
    table rather than down at it, and the less any single scale means.
    """
    a = np.hypot(*(corners[1] - corners[0])) / ww
    b = np.hypot(*(corners[2] - corners[1])) / hh
    return float(max(a, b) / max(min(a, b), 1e-9))


def build(img: Image.Image, corners: np.ndarray, w_mm: float, h_mm: float,
          px_per_mm: float, margin: float = 0.15):
    """-> (H, out_size, px_per_mm), the rectified view covering sheet + margin.

    The output is deliberately NOT the whole warped photo. Under a steep tilt the
    far half of the frame stretches enormously, and a canvas sized to hold it
    leaves the part occupying a couple of percent of the pixels -- below the area
    floor in segment_part, so the part stops being found at all. Framing on the
    sheet keeps the part a healthy fraction of the view; `margin` is what a part
    overhanging the paper is allowed.
    """
    # Which way round is the sheet lying? Decided by which pair of sides images
    # longer, which assumes the camera is roughly overhead. Four corners alone
    # cannot settle it otherwise: swapping the destination's width and height is
    # an affine change that the homography absorbs, leaving the perspective terms
    # identical, so there is nothing in the fit to prefer one over the other. Only
    # a genuinely oblique camera breaks the assumption, and `skew` below reports
    # when the view is heading that way.
    W, H_px = img.size
    ww, hh = assign_sides(corners, w_mm, h_mm)

    dst = np.array([[0, 0], [ww, 0], [ww, hh], [0, hh]], float) * px_per_mm
    H = homography(corners, dst)

    # clip the margin to what the photo actually covers -- no point warping in
    # region the camera never saw
    fr = apply_h(H, np.array([[0, 0], [W, 0], [W, H_px], [0, H_px]], float))
    mx, my = ww * px_per_mm * margin, hh * px_per_mm * margin
    lo = np.maximum([-mx, -my], fr.min(0))
    hi = np.minimum([ww * px_per_mm + mx, hh * px_per_mm + my], fr.max(0))
    span = np.clip(hi - lo, 16, 6000)                   # cap runaway warps
    T = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]], float)
    return T @ H, (int(span[0]), int(span[1])), px_per_mm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="one photo of the blank sheet")
    ap.add_argument("--out", required=True, help="calibration JSON to write")
    ap.add_argument("--width-mm", type=float, default=210.0, help="A4 short side")
    ap.add_argument("--height-mm", type=float, default=297.0, help="A4 long side")
    ap.add_argument("--px-per-mm", type=float, default=8.0,
                    help="resolution of the rectified view")
    ap.add_argument("--preview", help="write a rectified preview image here")
    a = ap.parse_args()

    img = load_image(Path(a.image))
    corners = find_sheet(img)
    if corners is None:
        raise SystemExit(
            "Could not find a four-cornered sheet in that photo.\n"
            "  The sheet must be the largest object, fully inside the frame,\n"
            "  flat, unobstructed, and clearly brighter than the table.")

    H, out_size, ppmm = build(img, corners, a.width_mm, a.height_mm, a.px_per_mm)

    # How square the camera is: the sheet's corners should be 90 degrees. Any
    # departure is the tilt this calibration is about to remove -- worth printing,
    # because a large one also means the part was imaged at a large tilt.
    angs = []
    for i in range(4):
        u = corners[(i + 1) % 4] - corners[i]
        v = corners[(i - 1) % 4] - corners[i]
        angs.append(np.degrees(np.arccos(
            np.clip(u @ v / (np.hypot(*u) * np.hypot(*v)), -1, 1))))
    tilt = float(max(abs(np.array(angs) - 90)))

    data = {"homography": H.tolist(), "out_size": list(out_size), "px_per_mm": ppmm,
            # the rectified view is uniform, so mm across its width is just its
            # width over px_per_mm -- the fallback for any path that skips the warp
            "mm_per_frame_width": float(out_size[0] / ppmm),
            "sheet_mm": [a.width_mm, a.height_mm],
            "corners": corners.tolist(), "corner_error_deg": round(tilt, 2),
            "source": f"{a.width_mm:g}x{a.height_mm:g}mm sheet in {Path(a.image).name}",
            "created": time.strftime("%Y-%m-%d %H:%M")}

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(data, indent=2))

    note = ("good" if tilt < 3 else
            "camera is noticeably tilted -- the warp corrects it, but a tilted "
            "camera also foreshortens the part, so square it up if you can")
    ob = obliquity(corners, *assign_sides(corners, a.width_mm, a.height_mm))
    print(f"Sheet found at {corners.round(0).tolist()}")
    print(f"Corner error:  {tilt:.1f} deg from square ({note})")
    print(f"Foreshortening: {ob:.2f}x between the sheet's two axes "
          f"({'fine' if ob < 1.15 else 'high'})")
    if ob > 1.35:
        print("  WARNING: at this angle the two sides of the sheet image at very\n"
              "  different scales. Which side the calibration takes as the long one\n"
              "  is inferred from apparent length, and that inference is no longer\n"
              "  safe. Re-shoot with the camera closer to square-on.")
    print(f"Rectified:     {out_size[0]}x{out_size[1]} px at {ppmm:g} px/mm "
          f"({1000 / ppmm / 1000:.4f} mm/px)")
    print(f"Saved {a.out}")

    if a.preview:
        rectify(img, H, out_size).save(a.preview)
        print(f"Preview {a.preview}")


if __name__ == "__main__":
    main()
