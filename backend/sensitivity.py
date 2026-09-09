"""
What size of defect can this model actually catch? Answers it without needing
a single defective part.

    python sensitivity.py --part oneside-sponge-good --images ../data/master/oneside-sponge-good

Synthetic defects of known size and contrast are painted onto each of your own
good photos, and each photo is scored against a bank built from the OTHER
photos. The result is a detection limit: the smallest defect that reliably
clears the normal band.

This measures the DETECTOR, not your parts. It cannot tell you whether real
defects look like these marks -- only real defective photos can do that. Treat
it as a spec sheet ("catches marks down to ~N% of part width"), not as proof.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from inspector import (FeatureExtractor, Model, image_score, load_image,
                       patch_distances)
from train import collect

SIZES = [0.03, 0.06, 0.10, 0.15, 0.22, 0.30]        # defect width as fraction of the part


def defects(img: Image.Image, frac: float) -> dict[str, Image.Image]:
    """Paint one defect of each kind, sized relative to the part, at the centre."""
    W, H = img.size
    r = max(int(min(W, H) * frac / 2), 1)
    cx, cy = W // 2, H // 2
    out = {}
    for name, draw in {
        "light mark / thread": lambda d: d.line(
            [cx - r * 3, cy, cx + r * 3, cy + r], fill=(235, 235, 235),
            width=max(r, 1)),
        "dark stain": lambda d: d.ellipse(
            [cx - r, cy - r, cx + r, cy + r], fill=(20, 20, 25)),
        "oil / discolour": lambda d: d.ellipse(
            [cx - r, cy - r, cx + r, cy + r], fill=(120, 100, 55)),
        "cut / exposed foam": lambda d: d.ellipse(
            [cx - r, cy - r, cx + r, cy + r], fill=(205, 195, 180)),
    }.items():
        im = img.copy()
        draw(ImageDraw.Draw(im))
        out[name] = im.filter(ImageFilter.GaussianBlur(0.8))
    return out


def variants(im: Image.Image, augment: bool) -> list[Image.Image]:
    if not augment:
        return [im]
    out = []
    for base in (im, im.transpose(Image.FLIP_LEFT_RIGHT)):
        out += [base.rotate(a, expand=True, fillcolor=(128, 128, 128))
                for a in (0, 90, 180, 270)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True)
    ap.add_argument("--images", required=True, help="the master (good) image folder")
    ap.add_argument("--models", default="../models")
    args = ap.parse_args()

    model = Model.load(Path(args.models) / f"{args.part}.npz")
    augment = bool(model.meta.get("augment"))
    ceiling = model.cal["loo_max"]
    fx = FeatureExtractor()

    paths = collect(Path(args.images))
    print(f"{len(paths)} good images · normal band tops out at {ceiling:.4f}")
    print("A defect counts as caught only if it scores above that.\n")

    imgs = [load_image(p, model.roi, model.normalize) for p in paths]
    banks = [fx(variants(im, augment)).reshape(-1, model.bank.shape[1]) for im in imgs]

    kinds = list(defects(imgs[0], 0.05).keys())
    grid = {k: {s: 0 for s in SIZES} for k in kinds}

    for i, im in enumerate(imgs):
        bank = np.concatenate([b for j, b in enumerate(banks) if j != i])
        for s in SIZES:
            for kind, dimg in defects(im, s).items():
                score = image_score(patch_distances(fx([dimg])[0], bank))
                grid[kind][s] += int(score > ceiling)
        print(f"  probed {i + 1}/{len(imgs)} images", end="\r")

    n = len(imgs)
    print(f"\n{'defect type':22s}" + "".join(f"{int(s * 100):>6d}%" for s in SIZES))
    print(f"{'':22s}" + "".join(f"{'':>7s}" for _ in SIZES))
    for kind in kinds:
        row = "".join(f"{grid[kind][s]}/{n:<4d}" for s in SIZES)
        print(f"{kind:22s}{row}")
    print("\n(caught / total, at defect width as a percentage of part width)")

    print("\nDetection limit — smallest size caught on every image, and on every")
    print("size above it (a row that only passes at one size is noise, not detection):")
    for kind in kinds:
        limit = None
        for idx, s in enumerate(SIZES):
            if all(grid[kind][bigger] == n for bigger in SIZES[idx:]):
                limit = s
                break
        if limit is not None:
            print(f"  {kind:22s} {int(limit * 100)}% of part width")
        else:
            best = max(grid[kind].values())
            print(f"  {kind:22s} NOT reliably caught at any size tested "
                  f"(best {best}/{n}) — too low-contrast for this setup")
    print("\nAnything smaller than these limits will pass as OK. Narrow the normal band\n"
          "(fixed camera, fixed lighting) to push the limits down.")


if __name__ == "__main__":
    main()
