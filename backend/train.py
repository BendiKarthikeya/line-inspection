"""
Build a reference bank for one part from GOOD images only.

    python train.py --part seat-cover --images ../data/master/seat-cover

Prints a self-consistency report: every master image is scored against the
*other* master images (leave-one-out). They are all genuinely good, so they
should all come back OK. If they don't, the master set is too small or too
inconsistent to calibrate -- that is a data problem, not a threshold problem.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

from inspector import (VALID_EXT, FeatureExtractor, Model, Roi, contrast_map,
                       image_score, load_image, part_descriptors, patch_distances,
                       robust_z, score_against, signature, hole_metrics)

MIN_TO_RUN, MIN_RECOMMENDED = 4, 20


def collect(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*")
                  if p.suffix.lower() in VALID_EXT and not p.name.startswith("."))


def _recalibrate(model, folder: Path, fx, roi, args):
    """Reset the surface and outline bands from real good parts scored the way a
    live part is scored -- against the whole bank, not a bank with a hole in it.

    The hole check is left alone: it never used leave-one-out, so it carries no
    such bias.
    """
    paths = collect(folder)
    if len(paths) < MIN_TO_RUN:
        print(f"Calibration: only {len(paths)} photos in {folder} -- skipped.")
        return

    surf, out = [], []
    for path in paths:
        img = load_image(path, roi)
        r = model.inspect(img, fx)
        surf.append(r["score"])
        if r["outline_score"] is not None:
            out.append(r["outline_score"])

    def band(vals, name, cal):
        v = np.array(vals)
        lo = float(np.median(v))
        hi = lo + args.sensitivity * max(float(v.max()) - lo, 1e-4)
        cal["conf_lo"], cal["conf_hi"] = lo, hi
        worst = 1.0 - (v.max() - lo) / (hi - lo)
        print(f"  {name:8s} {v.min():.4f}-{v.max():.4f} over {len(v)} good parts "
              f"-> conf_lo={lo:.4f} conf_hi={hi:.4f}  (worst good part scores "
              f"{worst:.2f} confidence)")

    print(f"\nRecalibrated on {len(paths)} held-out good photos from {folder}:")
    band(surf, "surface", model.cal)
    if out and model.contour_cal:
        band(out, "outline", model.contour_cal)
    print("  Those photos are now a calibration set, not an unbiased test set --")
    print("  keep some good photos aside, or shoot more, to measure false alarms.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, help="part id, e.g. seat-cover")
    ap.add_argument("--images", required=True, help="folder of good/master images")
    ap.add_argument("--out", default="../models", help="where to write <part>.npz")
    ap.add_argument("--roi", default=None,
                    help="crop as fractions x,y,w,h of the frame, e.g. 0.15,0.1,0.7,0.8")
    ap.add_argument("--calibrate-ok", default=None,
                    help="folder of held-out GOOD photos to set the thresholds from. "
                         "Strongly recommended: leave-one-out over a small master set "
                         "is pessimistic (a master stripped of its own nearest "
                         "neighbour scores far worse than any real query does), which "
                         "leaves the bands too wide and under-flags real defects")
    ap.add_argument("--no-hole", action="store_true",
                    help="skip the punched-hole size check")
    ap.add_argument("--no-outline", action="store_true",
                    help="skip the outline (cuts and curves) check")
    ap.add_argument("--square-on", action="store_true",
                    help="camera is always square-on: keep the part's proportions in "
                         "the outline check instead of absorbing camera tilt")
    ap.add_argument("--shape-check", action="store_true",
                    help="also compare the part outline (fill, aspect, raggedness). "
                         "Only useful when the outline itself can be defective AND the "
                         "photos are consistent enough -- verify with evaluate.py first, "
                         "it causes heavy false alarms otherwise")
    ap.add_argument("--augment", action="store_true",
                    help="add rotated/mirrored copies of each master image to the bank, "
                         "so orientation differences stop reading as defects")
    ap.add_argument("--contrast", action="store_true",
                    help="score each patch against the photo's own typical distance "
                         "instead of in absolute terms. Cancels a uniform shift from "
                         "lighting or camera distance, so a small local defect is not "
                         "outscored by a clean part shot in worse light. Use for small "
                         "marks under uncontrolled lighting; not for defects that "
                         "cover much of the part, which move the median themselves")
    ap.add_argument("--normalize", action="store_true",
                    help="cut the part out of the background, straighten and rescale it "
                         "(use for handheld shots; unnecessary with a fixed camera)")
    ap.add_argument("--sensitivity", type=float, default=4.0,
                    help="lower = stricter. 4.0 means ~95%% of normal variation passes as OK")
    ap.add_argument("--bank-size", type=int, default=8000,
                    help="patches kept in the saved bank (subsampled)")
    args = ap.parse_args()

    roi = Roi(*[float(v) for v in args.roi.split(",")]) if args.roi else Roi()
    paths = collect(Path(args.images))
    if len(paths) < MIN_TO_RUN:
        raise SystemExit(f"Need at least {MIN_TO_RUN} master images, found {len(paths)}.")
    print(f"Found {len(paths)} master images for '{args.part}'.")
    if len(paths) < MIN_RECOMMENDED:
        print(f"  WARNING: fewer than {MIN_RECOMMENDED} images. The pipeline will run "
              f"end-to-end, but treat verdicts as a smoke test until you have more.")

    fx = FeatureExtractor()
    t0 = time.time()

    def variants(im):
        if not args.augment:
            return [im]
        out = []
        for base in (im, im.transpose(Image.FLIP_LEFT_RIGHT)):
            out += [base.rotate(a, expand=True, fillcolor=(128, 128, 128))
                    for a in (0, 90, 180, 270)]
        return out

    per_image, sils, sigs, holes = [], [], [], []
    for n, path in enumerate(paths):
        im = load_image(path, roi, args.normalize)
        per_image.append(fx(variants(im)))          # (K, P, D)
        if args.normalize and args.shape_check:
            sils.append(part_descriptors(load_image(path, roi)))
        if not args.no_outline:
            sigs.append(signature(load_image(path, roi), whiten=not args.square_on))
        if not args.no_hole:
            holes.append(hole_metrics(load_image(path, roi)))
        print(f"  embedded {n + 1}/{len(paths)}", end="\r")
    n_var = per_image[0].shape[0]
    feats = np.stack(per_image)                     # (N, K, P, D)
    n_img, _, n_patch, dim = feats.shape
    print(f"\nFeatures: {n_img} images x {n_var} variant(s) x {n_patch} patches "
          f"x {dim} dims ({time.time() - t0:.1f}s)")

    # ---- leave-one-out calibration -------------------------------------
    flat = feats.reshape(-1, dim)
    per_img_patches = n_var * n_patch
    loo = []
    for i in range(n_img):
        # drop every variant of image i, or it would match its own rotation
        mask = np.ones(n_img * per_img_patches, dtype=bool)
        mask[i * per_img_patches:(i + 1) * per_img_patches] = False
        d = patch_distances(feats[i, 0], flat[mask])
        loo.append(image_score(contrast_map(d) if args.contrast else d))
        print(f"  leave-one-out {i + 1}/{n_img}", end="\r")
    loo = np.array(loo)

    lo = float(np.percentile(loo, 50))
    spread = max(float(np.percentile(loo, 95) - lo), 0.02)
    hi = lo + args.sensitivity * spread
    cal = {"conf_lo": lo, "conf_hi": hi,
           "loo_min": float(loo.min()), "loo_max": float(loo.max()),
           "loo_mean": float(loo.mean()), "sensitivity": args.sensitivity}
    print(f"\nCalibration: normal anomaly distance {loo.min():.4f}–{loo.max():.4f} "
          f"(median {lo:.4f}) -> conf_lo={lo:.4f} conf_hi={hi:.4f}")

    # ---- outline calibration (cuts and curves) -------------------------
    contours, contour_cal = None, None
    good_sigs = [x for x in sigs if x is not None]
    if len(good_sigs) >= MIN_TO_RUN:
        contours = np.stack(good_sigs)
        c_loo = np.array([score_against(sig, [r for j, r in enumerate(contours) if j != i])[0]
                          for i, sig in enumerate(contours)])
        # Anchor on the tight middle of the distribution, not the max: with few
        # master images a couple of them have no close neighbour and score high
        # for that reason alone, which would blunt the check.
        q1, q3 = np.percentile(c_loo, [25, 75])
        contour_cal = {"conf_lo": float(q1),
                       "conf_hi": float(q1 + args.sensitivity * max(q3 - q1, 0.005)),
                       "loo_min": float(c_loo.min()), "loo_max": float(c_loo.max()),
                       "whiten": not args.square_on}
        flags = (100 * (c_loo > q1 + 0.25 * (contour_cal["conf_hi"] - q1)).mean())
        print(f"Outline:     good parts deviate {c_loo.min():.4f}–{c_loo.max():.4f} "
              f"-> conf_lo={q1:.4f} conf_hi={contour_cal['conf_hi']:.4f} "
              f"({flags:.0f}% of masters would flag)")
    elif not args.no_outline:
        print("Outline:     could not trace enough contours -- outline check disabled.")

    # ---- punched-hole calibration --------------------------------------
    hole_cal = None
    hr = np.array([h["area_ratio"] for h in holes if h is not None])
    if len(hr) >= MIN_TO_RUN:
        med = float(np.median(hr))
        # IQR-based spread: robust to a stray contaminated part, but unlike MAD
        # it does not inflate on a small, evenly-spread sample like this one
        q1, q3 = np.percentile(hr, [25, 75])
        sigma = max(float((q3 - q1) / 1.349), med * 0.01)
        hole_cal = {"median": med, "sigma": sigma,
                    "conf_lo": 1.0, "conf_hi": 1.0 + args.sensitivity,
                    "n": int(len(hr))}
        # a hole's area goes as diameter squared, so report the limit in diameter
        lim = (np.sqrt(1 + args.sensitivity * sigma / med) - 1) * 100
        print(f"Hole:        size {med:.5f} of part area (+/- {sigma / med:.1%}) "
              f"across {len(hr)} parts -> flags a diameter change over ~{lim:.0f}%")
    elif not args.no_hole:
        print(f"Hole:        found in only {len(hr)} parts -- hole check disabled.")

    # ---- legacy descriptor check (opt-in) ------------------------------
    shapes, shape_cal = None, None
    good_sils = [x for x in sils if x is not None]
    if len(good_sils) >= MIN_TO_RUN:
        shapes = np.stack(good_sils)
        sh_loo = np.array([robust_z(d, np.delete(shapes, i, axis=0))
                           for i, d in enumerate(shapes)])
        # every good part must clear the outline check comfortably, so anchor the
        # band on the worst of them rather than on a percentile
        s_lo = float(np.median(sh_loo))
        s_hi = s_lo + max(float(sh_loo.max()) - s_lo, 0.5) * 2.0
        shape_cal = {"conf_lo": s_lo, "conf_hi": s_hi,
                     "loo_min": float(sh_loo.min()), "loo_max": float(sh_loo.max())}
        print(f"Outline:     good parts sit {sh_loo.min():.2f}–{sh_loo.max():.2f} z "
              f"from each other -> conf_lo={s_lo:.2f} conf_hi={s_hi:.2f}")
    elif args.shape_check:
        print("Outline:     could not segment enough parts -- outline check disabled.")

    # ---- save (bank subsampled to keep inference fast) ------------------
    rng = np.random.default_rng(0)
    keep = (rng.choice(len(flat), args.bank_size, replace=False)
            if len(flat) > args.bank_size else np.arange(len(flat)))
    model = Model(bank=np.ascontiguousarray(flat[keep]), cal=cal, roi=roi,
                  grid=fx.grid, normalize=args.normalize,
                  contrast=args.contrast, shapes=shapes, shape_cal=shape_cal,
                  contours=contours, contour_cal=contour_cal, hole_cal=hole_cal,
                  meta={"part": args.part, "n_master": n_img, "augment": args.augment,
                        "normalize": args.normalize, "contrast": args.contrast,
                        "trained": time.strftime("%Y-%m-%d %H:%M"),
                        "source": str(Path(args.images).resolve())})
    if args.calibrate_ok:
        _recalibrate(model, Path(args.calibrate_ok), fx, roi, args)

    out = Path(args.out) / f"{args.part}.npz"
    model.save(out)
    print(f"Saved {out}  (bank {model.bank.shape[0]} patches)")

    # ---- self-consistency report ---------------------------------------
    print(f"\n{'file':38s} {'distance':>9s} {'conf':>6s} {'verdict':>10s}")
    counts = {"OK": 0, "REVIEW": 0, "NOT OKAY": 0}
    for p, s in zip(paths, loo):
        c = model.confidence(s)
        v = model.verdict(c)
        counts[v] += 1
        print(f"{p.name[:38]:38s} {s:9.4f} {c:6.2f} {v:>10s}")
    print("\nSelf-check (every one of these IS a good part):")
    for k, n in counts.items():
        print(f"  {k:9s}: {n}/{n_img}")
    rate = counts["OK"] / n_img
    if rate < 0.7:
        print(f"\n  Only {rate:.0%} of your own good images pass as OK against each other.\n"
              "  Add more varied good images (different units, lighting, angle) before\n"
              "  trusting live results. Do not just raise --sensitivity to hide this.")
    else:
        print(f"\n  {rate:.0%} pass. Reasonable for a first pass -- now validate with "
              "evaluate.py on held-out good AND defective images.")


if __name__ == "__main__":
    main()
