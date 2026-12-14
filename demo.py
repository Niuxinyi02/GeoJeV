#!/usr/bin/env python3
"""Answer one question about one image.

    python demo.py --image huge.jpg --question "What colour is the roof of the largest building?"
    python demo.py --image huge.jpg --question "..." --choice "(A) Yellow" --choice "(B) Blue"

The evidence canvas, the answer and the full search trace are written to
--outdir, together with every image the JeV model saw (grid overlays) when
--save-intermediate is given.
"""
import argparse
import json
import os

from geojev.backbones import ANSWER_MODELS, DEFAULT_JEV_MODEL, build_answerer
from geojev.search import EVIDENCE_OUTLETS


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--question", required=True)
    ap.add_argument("--choice", action="append", default=[],
                    help="answer option, e.g. '(A) Yellow'; repeatable")
    ap.add_argument("--outdir", default="demo_out")
    ap.add_argument("--jev-model", default=DEFAULT_JEV_MODEL)
    ap.add_argument("--answer-model", choices=sorted(ANSWER_MODELS), default="qwen3")
    ap.add_argument("--answer-model-path")
    ap.add_argument("--evidence-outlet", choices=EVIDENCE_OUTLETS, default="retained")
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--max-step", type=int, default=10)
    ap.add_argument("--branch-cap", type=int, default=6)
    ap.add_argument("--depth-limit", type=int, default=3)
    ap.add_argument("--delta", type=int, default=224)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--save-intermediate", action="store_true",
                    help="also store every image the JeV model saw")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.outdir, exist_ok=True)

    text = args.question
    if args.choice:
        text += "\nAnswer choices:\n" + "\n".join(args.choice)
    model = build_answerer(
        args.answer_model, jev_model=args.jev_model,
        answer_model_path=args.answer_model_path,
        max_new_tokens=args.max_new_tokens, temperature=args.temperature,
        max_step=args.max_step, depth_limit=args.depth_limit,
        branch_cap=args.branch_cap, delta=args.delta,
        evidence_outlet=args.evidence_outlet,
        intermediate_dir=(os.path.join(args.outdir, "intermediate")
                          if args.save_intermediate else None))

    message = [dict(type="image", value=args.image),
               dict(type="text", value=text)]
    message = model.zoom_search(message)
    model.last_canvas.save(os.path.join(args.outdir, "canvas.png"))
    answer = model.answer(message)

    with open(os.path.join(args.outdir, "answer.txt"), "w", encoding="utf-8") as f:
        f.write((answer or "") + "\n")
    with open(os.path.join(args.outdir, "trace.json"), "w", encoding="utf-8") as f:
        json.dump({"question": args.question, "image": args.image,
                   "answer": answer, "search_stats": model.search_stats,
                   "jev_stats": model.scorer.stats, "events": model.trace},
                  f, indent=1)
    print(f"JeV evaluations: {model.scorer.stats['expansions']}, "
          f"evidence regions: {model.search_stats.get('final_tiles')}")
    print(f"answer: {answer}")
    print(f"written to {args.outdir}/ (canvas.png, answer.txt, trace.json)")


if __name__ == "__main__":
    main()
