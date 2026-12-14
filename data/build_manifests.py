#!/usr/bin/env python3
"""Create the question manifest of a benchmark from its official annotation file.

    python data/build_manifests.py --bed mme_realworld_rs --data-root datasets
    python data/build_manifests.py --bed lrs_vqa
    python data/build_manifests.py --bed lrs_gro --output data/manifests/my_gro.json

The manifest is written to data/manifests/<bed>.json.  Only question ids,
image file names, questions and answers are copied — never images — so the
output follows the licence of its benchmark.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from geojev.data import BED_ROOTS, build_manifest  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bed", choices=sorted(BED_ROOTS), required=True)
    ap.add_argument("--data-root", default="datasets")
    ap.add_argument("--output")
    args = ap.parse_args(argv)

    records = build_manifest(args.bed, args.data_root)
    output = args.output or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "manifests", f"{args.bed}.json")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    print(f"{args.bed}: {len(records)} questions written to {output}")


if __name__ == "__main__":
    main()
