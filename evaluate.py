#!/usr/bin/env python3
"""Score the answers of a run.

    python evaluate.py --results outputs/mme/results.jsonl

Multiple-choice benchmarks (MME-RealWorld-RS) are scored by exact letter
match; free-form benchmarks (LRS-VQA, LRS-GRO) with the matching protocol of
the paper: normalised exact match, number equivalence for counting questions
and WordNet synonyms.  The benchmark is read from the run's config.json
unless --bed is given.  The summary is printed and written to score.json
next to the results file.
"""
import argparse
import json
import os

from geojev.data import MULTIPLE_CHOICE_BEDS
from geojev.evaluation import score_free_form, score_multiple_choice


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="results.jsonl of a run")
    ap.add_argument("--output", help="where to write the summary (default: score.json "
                                     "next to the results file)")
    ap.add_argument("--bed", help="benchmark (default: from the run's config.json)")
    args = ap.parse_args(argv)

    with open(args.results, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    bed = args.bed
    if bed is None:
        cfg = os.path.join(os.path.dirname(os.path.abspath(args.results)), "config.json")
        if os.path.exists(cfg):
            with open(cfg, encoding="utf-8") as f:
                bed = json.load(f).get("bed")
    if bed is None:
        ap.error("could not tell the benchmark; pass --bed")

    multiple_choice = bed in MULTIPLE_CHOICE_BEDS
    summary = score_multiple_choice(records) if multiple_choice \
        else score_free_form(records)
    summary["results"] = os.path.abspath(args.results)
    summary["bed"] = bed

    print(f"{bed}: {summary['n']} scored questions, {summary['n_correct']} correct")
    print(f"  OA (overall) = {summary['OA']:.2f} %")
    print(f"  AA (macro over categories) = {summary['AA']:.2f} %")
    print(f"  {'category':<28}{'n':>7}{'acc (%)':>10}")
    for cat, s in sorted(summary["per_category"].items()):
        print(f"  {cat:<28}{s['n']:>7}{s['acc']:>10.2f}")
    if "match_types" in summary:
        print(f"  match types: {summary['match_types']}")
    if "per_type" in summary:
        print(f"  {'question type':<28}{'n':>7}{'acc (%)':>10}")
        for qtype, s in sorted(summary["per_type"].items()):
            print(f"  {qtype:<28}{s['n']:>7}{s['acc']:>10.2f}")
        print(f"  macro over question types = {summary['type_macro']:.2f} %")

    output = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.results)), "score.json")
    with open(output, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(f"summary written to {output}")


if __name__ == "__main__":
    main()
