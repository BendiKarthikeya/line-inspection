"""
Score a trained part against held-out images you have labelled yourself.

    python evaluate.py --part seat-cover --ok ../data/test/ok --ng ../data/test/ng

The NG folder is optional but the numbers mean very little without it: with
good images only you can measure false alarms, never missed defects.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from inspector import FeatureExtractor, Model, load_image
from train import collect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True)
    ap.add_argument("--ok", required=True, help="folder of known-GOOD held-out images")
    ap.add_argument("--ng", default=None, help="folder of known-DEFECTIVE images")
    ap.add_argument("--models", default="../models")
    args = ap.parse_args()

    model = Model.load(Path(args.models) / f"{args.part}.npz")
    fx = FeatureExtractor()

    rows = [(p, "OK") for p in collect(Path(args.ok))]
    if args.ng:
        rows += [(p, "NG") for p in collect(Path(args.ng))]
    if not rows:
        raise SystemExit("No test images found.")

    print(f"{'file':30s} {'true':>5s} {'surface':>8s} {'outline':>8s} "
          f"{'conf':>6s} {'predicted':>10s}  failed")
    recs = []
    for path, true in rows:
        r = model.inspect(load_image(path, model.roi), fx)
        recs.append((path, true, r["score"], r["confidence"], r["verdict"]))
        oc = r.get("outline_confidence")
        print(f"{path.name[:30]:30s} {true:>5s} {r['texture_confidence']:8.2f} "
              f"{'--' if oc is None else f'{oc:.2f}':>8s} "
              f"{r['confidence']:6.2f} {r['verdict']:>10s}  "
              f"{r['failed'] if r['verdict'] != 'OK' else ''}")

    preds = ["OK", "REVIEW", "NOT OKAY"]
    print(f"\nConfusion matrix (rows = actual)\n{'':6s}" + "".join(f"{p:>10s}" for p in preds))
    for true in ["OK", "NG"]:
        cells = [sum(1 for r in recs if r[1] == true and r[4] == p) for p in preds]
        if sum(cells) or true == "OK":
            print(f"{true:6s}" + "".join(f"{c:10d}" for c in cells))

    n_ok = sum(1 for r in recs if r[1] == "OK")
    n_ng = sum(1 for r in recs if r[1] == "NG")
    print("\nKey rates:")
    if n_ok:
        passed = sum(1 for r in recs if r[1] == "OK" and r[4] == "OK")
        print(f"  Good parts correctly passed:   {passed}/{n_ok} ({passed / n_ok:.0%})"
              "   <- false alarms stop the line")
    if n_ng:
        caught = sum(1 for r in recs if r[1] == "NG" and r[4] != "OK")
        missed = n_ng - caught
        print(f"  Defects caught:                {caught}/{n_ng} ({caught / n_ng:.0%})")
        print(f"  Defects MISSED (passed as OK): {missed}/{n_ng} ({missed / n_ng:.0%})"
              "   <- watch this one most closely")

        # separation must be judged on the confidence that actually decides the
        # verdict, not on one of the two underlying checks
        ok_c = np.array([r[3] for r in recs if r[1] == "OK"])
        ng_c = np.array([r[3] for r in recs if r[1] == "NG"])
        if len(ok_c) and len(ng_c):
            sep = ok_c.min() - ng_c.max()
            print(f"\n  Good confidence min {ok_c.min():.2f} | "
                  f"Defect confidence max {ng_c.max():.2f} | margin {sep:+.2f}")
            if sep > 0:
                print(f"  Classes fully separate -- any cut between {ng_c.max():.2f} and "
                      f"{ok_c.min():.2f} splits them cleanly.")
            else:
                print("  Classes overlap -- no threshold separates them. Improve the "
                      "capture (tighter ROI, fixed lighting) or add master images.")


if __name__ == "__main__":
    main()
