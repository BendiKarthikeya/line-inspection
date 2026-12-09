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
                       image_score, load_image, normalize_part, part_descriptors,
                       patch_distances, robust_z, score_against, signature,
                       hole_metrics)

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


def _dimensions(paths, roi, args):
    """Measure every master and learn the normal band for each dimension.

    -> (dim_cal, station) or (None, None) if measurement is off or impossible.

    The scale is fixed HERE, once, from the masters as a group -- and then never
    recomputed. Scaling each part by its own length at inference would make every
    part measure its nominal size by construction, and no size fault could ever
    be detected again.
    """
    if args.no_measure:
        return None, None
    from measure import (FEATURES, MAX_VCUT_PTS, concavity_clusters, measure_part, prepare,
                         redatum, revcut, shape_ratios, station_from_calibration,
                         station_from_known, to_mm)

    if args.aruco_mm:
        station = {"aruco": {"size_mm": args.aruco_mm, "id": args.aruco_id,
                             "dict": args.aruco_dict},
                   "source": f"ArUco {args.aruco_dict} id {args.aruco_id}, "
                             f"{args.aruco_mm:g} mm, in every photo"}
    else:
        station = station_from_calibration(args.station) if args.station else None
    rows, no_marker, tilts = [], [], []
    for path in paths:
        img = load_image(path, roi)
        if args.aruco_mm:
            from aruco import detect, corner_angle_error
            q = detect(img, args.aruco_id, args.aruco_dict)
            if q is None:
                # a master without a visible marker has no mm scale; leaving it out
                # is safer than guessing one
                no_marker.append(path.name)
                continue
            tilts.append(corner_angle_error(q))
            view, ppmm = prepare(img, station, q)
        else:
            view, ppmm = prepare(img, station)
        m = measure_part(view)
        if m is not None:
            rows.append((m, view.size[0], ppmm))
    if args.aruco_mm:
        print(f"\nMarker:      found in {len(paths) - len(no_marker)} of {len(paths)} masters"
              + (f", camera tilt up to {max(tilts):.1f} deg" if tilts else ""))
        for name in no_marker:
            print(f"  no marker in {name} -- left out of the measurements")
        if tilts and max(tilts) > 3:
            print("  tilt over 3 deg: square the camera up to the table for best mm accuracy")
    if len(rows) < MIN_TO_RUN:
        print(f"Dimensions:  measured only {len(rows)} masters -- check disabled.")
        return None, None

    # scale from a typed reference dimension, if nothing better was given
    if station is None and args.ref_mm:
        px = float(np.median([m[args.ref_feature] for m, _, _ in rows]))
        w = int(np.median([w for _, w, _ in rows]))
        station = station_from_known(args.ref_feature, args.ref_mm, px, w, len(rows))
        rows = [(m, w, w / station["mm_per_frame_width"]) for m, w, _ in rows]

    # Settle the datum first, then re-measure against it. The first pass has to
    # guess (longest edge), and on a part with two comparable straight edges that
    # guess lands 90 degrees out on a few masters -- folding those into the band
    # would widen it enough to wave a genuinely wrong-sized part through.
    offs = [m["datum_offset"] for m, _, _ in rows if "datum_offset" in m]
    datum_offset = float(np.median(offs)) if len(offs) >= MIN_TO_RUN else None
    if datum_offset is not None:
        for m, _, _ in rows:
            redatum(m, datum_offset)

    # Settle the V-cuts the same way, and for the same reason: which concavities
    # are cuts, and what each is called, can only be decided once every master has
    # been measured. The first pass numbered them by strength, which swaps two
    # cuts between photos and averages two different pairs into one number.
    cands = concavity_clusters([m for m, _, _ in rows])
    vcut_template = None
    if cands:
        print(f"\nV-cuts:      {len(cands)} concavities the masters agree on")
        for n, c in enumerate(cands, 1):
            print(f"  [{n}] {c['angle']:6.1f} deg   depth {c['height']:.4f}"
                  f"   seen in {c['seen']} of {len(rows)}")
        pick = list(range(1, len(cands) + 1))
        if args.vcuts:
            pick = [int(v) for v in args.vcuts.replace(",", " ").split()]
            bad = [v for v in pick if not 1 <= v <= len(cands)]
            if bad:
                raise SystemExit(f"--vcuts {bad} : only [1..{len(cands)}] were found")
        if len(pick) > MAX_VCUT_PTS:
            print(f"  keeping the first {MAX_VCUT_PTS} -- that is the ceiling")
            pick = pick[:MAX_VCUT_PTS]
        vcut_template = [cands[v - 1]["angle"] for v in pick]
        print("  measuring " + ("all of them" if not args.vcuts
                                else "[" + " ".join(str(v) for v in pick) + "]")
              + f" -> V1..V{len(vcut_template)}, "
              f"{len(vcut_template) * (len(vcut_template) - 1) // 2} pair distances")
        if not args.vcuts and len(cands) > 2:
            print("  not every concavity is a V-cut -- use --vcuts to pick the ones "
                  "the drawing calls out")
        for m, _, _ in rows:
            revcut(m, vcut_template)

    unit = "mm" if rows[0][2] else "ratio"
    per = [to_mm(m, ppmm) if unit == "mm" else shape_ratios(m) for m, _, ppmm in rows]

    def parse(pairs):
        out = {}
        for spec in pairs or []:
            k, _, v = spec.partition("=")
            out[k.strip()] = float(v)
        return out

    tol, nominal = parse(args.tol), parse(args.nominal)

    feats, dropped, unmatched = {}, [], set()
    for name in per[0]:
        v = np.array([p[name] for p in per if name in p], dtype=float)
        if len(v) < MIN_TO_RUN or not np.isfinite(v).all():
            continue
        med = float(np.median(v))
        q1, q3 = np.percentile(v, [25, 75])
        # IQR-based, like the hole band: robust to one contaminated master, and
        # unlike MAD it does not inflate on a small evenly-spread sample
        sigma = max(float((q3 - q1) / 1.349), abs(med) * 0.002)

        # A feature whose own normal spread is this wide is not measuring the
        # part, it is measuring noise: at 4 sigma it would take an ~80% change to
        # flag, which is not a measurement. The Airbag is the case in point -- it
        # has no punched hole, so its "hole" figures come off printed artwork and
        # land at 25% and 159%. Carrying those would only pad the operator's table
        # with numbers that mean nothing.
        rel = abs(sigma / med) if med else float("inf")
        if rel > 0.20:
            dropped.append((name, rel))
            continue

        feats[name] = {"median": med, "sigma": sigma, "n": int(len(v))}
        # Match the bare feature name too. Without a scale the keys carry a
        # "/sqrtA" suffix, so a perfectly reasonable --tol hole_d=0.4 would match
        # nothing at all and be silently ignored -- the worst way for a tolerance
        # to fail, since the table then shows a band the operator never set.
        base = name.split("/")[0]
        for src, key in ((tol, "tol"), (nominal, "nominal")):
            if name in src:
                feats[name][key] = src[name]
            elif base in src:
                if unit == "mm":
                    feats[name][key] = src[base]
                else:
                    unmatched.add(base)

    # How many of the masters would this band reject? They are all good parts, so
    # any of them failing is the band calling a good part the wrong size. Widening
    # it to make that go away would just blind the check -- the honest reading is
    # that the photos disagree about the part's size more than a real defect
    # would, which is a capture problem and cannot be fixed here. So measure it,
    # say so, and report dimensions without letting them condemn a part until the
    # master set can actually support that.
    worst = []
    for p in per:
        z = [abs(p[n] - r["median"]) / r["sigma"] for n, r in feats.items() if n in p]
        worst.append(max(z) if z else 0.0)
    reject = float(np.mean(np.array(worst) > args.sensitivity))
    enforce = bool(args.enforce_dimensions or reject <= 0.10)

    dim_cal = {"unit": unit, "features": feats, "datum_offset": datum_offset,
               "vcut_template": vcut_template,
               "conf_lo": 1.0, "conf_hi": 1.0 + args.sensitivity,
               "sensitivity": args.sensitivity, "enforce": enforce,
               "master_reject": reject,
               "scale_source": station["source"] if station else None}

    print(f"\nDimensions:  {len(rows)} masters measured"
          f"{'' if station else ' (NO SCALE -- shape only, sizes are relative)'}")
    if station:
        print(f"  scale: {station['source']}")
    print(f"  {'feature':18s} {'median':>12} {'sigma':>9} {'+/-':>8} {'tol':>8}")
    for name, r in feats.items():
        # circularity and roundness are ratios; tagging them "mm" would be a lie
        kind = FEATURES.get(name.split("/")[0], ("none",))[0]
        u = "" if unit != "mm" else {"len": " mm", "area": " mm2"}.get(kind, "")
        t = f"{r['tol']:8.3f}" if "tol" in r else f"{'learned':>8}"
        print(f"  {name:18s} {r['median']:9.3f}{u:<3} "
              f"{r['sigma']:9.4f} {100 * r['sigma'] / max(abs(r['median']), 1e-9):7.1f}% {t}")
    for name, rel in dropped:
        print(f"  {name:18s} dropped -- varies {rel:.0%} across the masters, "
              f"too noisy to measure")
    for base in sorted(unmatched):
        print(f"  --tol {base} IGNORED: this model has no scale, so its dimensions "
              f"are\n      ratios, not millimetres. Calibrate with --station or "
              f"--ref-mm first.")
    known = {n.split("/")[0] for n in feats} | set(feats)
    for base in sorted((set(tol) | set(nominal)) - known - unmatched):
        print(f"  --tol/--nominal {base} IGNORED: no such measured feature.")

    # A supplied nominal is also a check on the masters. If every feature sits off
    # by the same percentage the scale is wrong and the parts are fine; if one
    # feature is off on its own, the parts really are drifting and the "golden"
    # masters are not golden. Nothing else can tell those two apart.
    from specs import load as load_spec, path_for
    spec_file = path_for(args.part)
    file_spec, spec_problems = load_spec(spec_file)
    if file_spec and unit != "mm":
        print(f"\n  {spec_file.name} ignored: drawing values are mm, and this model "
              "measures proportions.\n  Train with --aruco-mm to use it.")
        file_spec = {}
    for msg in spec_problems:
        print(f"  spec problem: {msg}")
    # drawing target per dimension: the spec file wins over --nominal
    drawing = {n: r["nominal"] for n, r in feats.items() if "nominal" in r}
    drawing.update({n: v["nominal"] for n, v in file_spec.items()
                    if "nominal" in v and n in feats})
    if file_spec:
        missing = [n for n in ("datum_h", "datum_w", "hole_d") if n in feats and n not in file_spec]
        print(f"\n  {spec_file.name}: applied at inspection for {', '.join(file_spec) or 'nothing'}"
              + (f"; {', '.join(missing)} use the masters' average" if missing else ""))
    elif unit == "mm":
        print(f"\n  No {spec_file.name}: every dimension uses the masters' average. "
              f"Add specs/{args.part}.json\n  with drawing values when QA has them "
              "-- no retraining needed.")
    if drawing:
        print("\n  masters vs drawing:")
        offs = []
        for n, nominal in drawing.items():
            med = feats[n]["median"]
            off = 100 * (med - nominal) / nominal
            offs.append(off)
            print(f"    {n:18s} masters {med:9.3f}  drawing {nominal:9.3f}"
                  f"  {off:+6.1f}%")
        if len(offs) > 1 and max(offs) - min(offs) < 1.0 and abs(np.mean(offs)) > 1.0:
            print(f"    All off by about {np.mean(offs):+.1f}% together -- that is a "
                  f"SCALE error, not\n    a part problem. Re-check the calibration "
                  f"before touching the process.")
    if unit == "ratio":
        print("  Pass --station (from calibrate.py) or --ref-mm to measure in "
              "millimetres.")
    if enforce:
        print(f"  Dimension check ENFORCED ({reject:.0%} of masters would flag).")
    else:
        print(f"\n  Dimension check is REPORT-ONLY: {reject:.0%} of the master photos\n"
              "  fall outside their own band, so enforcing it would fail good parts.\n"
              "  Measurements are still shown on every scan; they just cannot\n"
              "  condemn a part yet. The cause is capture, not code -- the photos\n"
              "  disagree about the part's size. Fix the camera (fixed height,\n"
              "  square to the table, part fully in frame), reshoot the masters,\n"
              "  and retrain; this switches itself back on. --enforce-dimensions\n"
              "  overrides, at the cost of failing good parts.")
    return dim_cal, station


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
    ap.add_argument("--aruco-mm", type=float, default=None,
                    help="measure in mm from an ArUco marker in every photo: the printed "
                         "size of its outer black square, measured with a ruler, e.g. "
                         "40.0. Works even if the camera moves. Takes priority over "
                         "--station and --ref-mm")
    ap.add_argument("--aruco-id", type=int, default=0, help="marker ID to look for")
    ap.add_argument("--aruco-dict", default="DICT_4X4_50", help="ArUco dictionary")
    ap.add_argument("--station", default=None,
                    help="camera calibration JSON from calibrate.py. Gives every "
                         "measurement in real millimetres and squares up a tilted "
                         "view. One per LINE, shared by every part that line runs")
    ap.add_argument("--ref-mm", type=float, default=None,
                    help="scale without a calibration photo: the true size, in mm, "
                         "of --ref-feature on a master part. Fixes scale but NOT "
                         "camera tilt")
    ap.add_argument("--ref-feature", default="feret_max",
                    help="which dimension --ref-mm refers to (default: the part's "
                         "longest width across)")
    ap.add_argument("--tol", action="append", default=None, metavar="FEATURE=MM",
                    help="drawing tolerance, e.g. --tol feret_max=1.5. Repeatable. "
                         "Anything not given is judged against the masters' own spread")
    ap.add_argument("--nominal", action="append", default=None, metavar="FEATURE=MM",
                    help="the drawing's target size, e.g. --nominal hole_d=15.0. "
                         "Repeatable. Overrides the masters' average as the value to "
                         "measure against -- use it when QA gives you real numbers, so "
                         "a batch of slightly undersize masters stops being 'correct'")
    ap.add_argument("--no-measure", action="store_true",
                    help="skip dimensional measurement entirely")
    ap.add_argument("--vcuts", default=None, metavar="N,N,...",
                    help="which of the concavities training lists are V-cuts, "
                         "by their printed number (e.g. --vcuts 2,3,4,5). They "
                         "become V1..Vn in the order given, and every pair "
                         "distance between them is measured. Default: all of "
                         "them, which will include any dent the masters share.")
    ap.add_argument("--enforce-dimensions", action="store_true",
                    help="let the dimension check fail parts even when the masters "
                         "themselves do not fit its band. Normally it turns itself "
                         "off in that case and only reports")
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

    def clean(path):
        """The photo as the checks must see it: with the marker painted out, exactly
        as inspect() does at run time. Train on one and inspect on the other and the
        surface bank would learn a marker-shaped patch as normal."""
        im = load_image(path, roi)
        if args.aruco_mm:
            from aruco import detect, paint_out_in_photo
            im = paint_out_in_photo(im, detect(im, args.aruco_id, args.aruco_dict))
        return im

    per_image, sils, sigs, holes = [], [], [], []
    for n, path in enumerate(paths):
        base = clean(path)
        im = normalize_part(base) if args.normalize else base
        per_image.append(fx(variants(im)))          # (K, P, D)
        if args.normalize and args.shape_check:
            sils.append(part_descriptors(base))
        if not args.no_outline:
            sigs.append(signature(base, whiten=not args.square_on))
        if not args.no_hole:
            holes.append(hole_metrics(base))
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

    # ---- dimensional calibration ---------------------------------------
    dim_cal, station = _dimensions(paths, roi, args)

    # ---- edge localisation (where exactly a cut is) ---------------------
    edge_refs, edge_cal = None, None
    if not args.no_outline:
        from edges import build_refs, outline
        t1 = time.time()
        edge_refs, edge_cal = build_refs([outline(clean(p)) for p in paths])
        if edge_cal:
            print(f"Edge boxes:  {edge_cal['n']} master outlines at full resolution; "
                  f"normal roughness {edge_cal['base_p99']:.4f}, flags past "
                  f"{edge_cal['thr']:.4f} of part size ({time.time() - t1:.0f}s)")
            loose = [i for i, v in enumerate(edge_cal["per_master_p99"])
                     if v > 3 * edge_cal["base_p99"]]
            if loose:
                print(f"  {len(loose)} master(s) sit well off the others -- usually a "
                      "tilted shot. Harmless here (a point must differ from EVERY\n"
                      "  master to flag), but reshooting them square-on tightens the "
                      "boxes.")
        else:
            print("Edge boxes:  fewer than 4 masters fully inside the frame -- "
                  "cuts will not be pinpointed.")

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
                  dim_cal=dim_cal, station=station,
                  edge_refs=edge_refs, edge_cal=edge_cal,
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
