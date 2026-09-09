"""
Outline inspection: are the cuts and curves right?

Compares the part's contour against the good parts and reports both a score and
*where* on the outline it deviates. Built to survive the camera moving:

  distance   the contour is rescaled to unit size
  rotation   the best cyclic alignment is searched for
  tilt       the shape is affine-whitened, which absorbs the foreshortening a
             moderately angled camera introduces

What it deliberately does NOT absorb is local contour error -- a nick, a short
cut, a curve with the wrong radius -- which is the thing being looked for.

    python shapecheck.py --part Black-sponge-good \
        --images ../data/master/Black-sponge-good \
        --ok ../data/test/ok/Black-sponge --ng ../data/test/ng/Black-sponge
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from inspector import (load_image, score_against, signature)

def collect(folder: Path):
    from train import collect as c
    return c(folder)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="master (good) images")
    ap.add_argument("--ok", default=None, help="held-out good images")
    ap.add_argument("--ng", default=None, help="known-defective images")
    ap.add_argument("--part", default=None)
    ap.add_argument("--keep-proportions", action="store_true",
                    help="skip affine whitening: catches parts cut to the wrong "
                         "proportions, but then the camera must stay square-on")
    ap.add_argument("--mirror", action="store_true",
                    help="also allow a mirrored match (turn OFF to catch wrong-hand parts)")
    args = ap.parse_args()

    def sigs(folder):
        out = []
        for p in collect(Path(folder)):
            s = signature(load_image(p), whiten=not args.keep_proportions)
            if s is None:
                print(f"  could not segment {p.name}")
            else:
                out.append((p, s))
        return out

    master = sigs(args.images)
    print(f"{len(master)} master contours\n")

    loo = []
    for i, (p, s) in enumerate(master):
        refs = [t for j, (_, t) in enumerate(master) if j != i]
        sc, _, _ = score_against(s, refs, args.mirror)
        loo.append(sc)
        print(f"  {p.name[:38]:38s} {sc:.4f}")
    loo = np.array(loo)
    print(f"\nGood-to-good outline deviation: {loo.min():.4f}–{loo.max():.4f} "
          f"(median {np.median(loo):.4f})")
    ceiling = loo.max()

    refs = [s for _, s in master]
    for label, folder in (("OK (held out)", args.ok), ("NG", args.ng)):
        if not folder:
            continue
        print(f"\n--- {label} ---")
        for p, s in sigs(folder):
            sc, dev, mir = score_against(s, refs, args.mirror)
            flag = "FLAGGED" if sc > ceiling else "passes"
            worst = int(np.argmax(dev)) * 100 // len(dev)
            print(f"  {p.name[:34]:34s} {sc:.4f}  {flag:8s} "
                  f"worst at {worst:>3d}% around the outline"
                  + ("  [mirrored match]" if mir else ""))


if __name__ == "__main__":
    main()
