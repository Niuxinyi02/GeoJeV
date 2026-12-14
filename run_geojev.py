#!/usr/bin/env python3
"""Run GeoJeV on a benchmark.

    python run_geojev.py --bed mme_realworld_rs --data-root datasets
    python run_geojev.py --manifest data/manifests/lrs_gro.json --limit 5
    python run_geojev.py --bed lrs_vqa --limit 50 --answer-model llava_ov

Everything about one run is stored in its output directory:

    config.json     all settings (checked when the run is resumed)
    results.jsonl   one record per question (answer, timing, search statistics)
    traces/         per-question search trace: JeV inputs, expansions, evidence
    canvases/       the evidence canvas of every question (with --save-canvas)

Multiple-choice questions are scored inline; free-form benchmarks (LRS-VQA,
LRS-GRO) are scored afterwards with `evaluate.py`.
"""
import argparse
import datetime
import json
import os
import re
import sys
import time
import traceback

from geojev.backbones import ANSWER_MODELS, DEFAULT_JEV_MODEL, build_answerer
from geojev.data import (BED_ROOTS, infer_bed, load_manifest, question_text)
from geojev.search import EVIDENCE_OUTLETS


def parse_choice(text):
    """Letter of the chosen option in a multiple-choice answer (or None)."""
    if not text:
        return None
    m = re.search(r"\(([A-E])\)", text) or re.search(r"\(([A-H])\)", text)
    if m:
        return m.group(1)
    m = re.search(r"\b([A-H])\b", text)
    return m.group(1) if m else None


def safe_name(question_id):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in question_id)[:120]


def load_done(outdir):
    """Question ids already present in <outdir>/results.jsonl."""
    path = os.path.join(outdir, "results.jsonl")
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)["question_id"] for line in f if line.strip()}


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bed", choices=sorted(BED_ROOTS),
                    help="benchmark; without --manifest its manifest is read from "
                         "data/manifests/<bed>.json")
    ap.add_argument("--manifest",
                    help="manifest file; its benchmark is taken from --bed or from the "
                         "file name (e.g. subset_lrs_gro.json)")
    ap.add_argument("--data-root", default="datasets",
                    help="directory holding the downloaded benchmarks (default: datasets)")
    ap.add_argument("--ids", help="restrict the manifest to the question ids in this file")
    ap.add_argument("--limit", type=int, help="use only the first N questions")
    ap.add_argument("--jev-model", default=DEFAULT_JEV_MODEL,
                    help="frozen JeV decision model: directory or Hugging Face id")
    ap.add_argument("--answer-model", choices=sorted(ANSWER_MODELS), default="qwen3",
                    help="answering MLLM (default: qwen3)")
    ap.add_argument("--answer-model-path",
                    help="answering model directory or Hugging Face id "
                         "(default: the official id of --answer-model)")
    ap.add_argument("--evidence-outlet", choices=EVIDENCE_OUTLETS, default="retained",
                    help="'retained' = selection rule of the paper (default); "
                         "'sigmoid' = alternative merge gate")
    ap.add_argument("--temperature", type=float, default=2.0, help="T of the 9-way softmax")
    ap.add_argument("--max-step", type=int, default=10, help="decision budget M")
    ap.add_argument("--branch-cap", type=int, default=6, help="branch cap K")
    ap.add_argument("--depth-limit", type=int, default=3, help="maximum depth L")
    ap.add_argument("--delta", type=int, default=224, help="minimum cell edge in pixels")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--outdir", help="output directory (default: outputs/<bed>_..._<time>)")
    ap.add_argument("--resume", action="store_true",
                    help="continue an existing --outdir, skipping finished questions")
    ap.add_argument("--save-canvas", action="store_true",
                    help="store the evidence canvas of every question (JPEG, quality 95)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if not args.bed and not args.manifest:
        sys.exit("pass --bed (a full benchmark) or --manifest (a manifest file)")
    manifest = args.manifest or os.path.join("data", "manifests", f"{args.bed}.json")
    bed = args.bed or infer_bed(manifest)
    if bed is None:
        sys.exit(f"could not tell the benchmark from the name of {manifest}; pass --bed")
    if not os.path.exists(manifest):
        sys.exit(f"manifest not found: {manifest}\n"
                 f"create it with: python data/build_manifests.py --bed {bed} "
                 f"--data-root {args.data_root}")
    samples = load_manifest(manifest, bed, args.data_root, args.limit, args.ids)

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    outdir = args.outdir or os.path.join(
        "outputs", f"{bed}_{args.answer_model}_{args.evidence_outlet}_{stamp}")
    os.makedirs(outdir, exist_ok=True)

    config = {
        "bed": bed, "manifest": os.path.abspath(manifest),
        "jev_model": args.jev_model, "answer_model": args.answer_model,
        "answer_model_path": args.answer_model_path
        or ANSWER_MODELS[args.answer_model][1],
        "evidence_outlet": args.evidence_outlet,
        "temperature": args.temperature, "max_step": args.max_step,
        "branch_cap": args.branch_cap, "depth_limit": args.depth_limit,
        "delta": args.delta, "max_new_tokens": args.max_new_tokens}
    cfg_path = os.path.join(outdir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            old = json.load(f)
        if old != config:
            differing = sorted(k for k in config if old.get(k) != config[k])
            sys.exit(f"{outdir} was produced with different settings ({differing}); "
                     f"use a new --outdir")
        if not args.resume and load_done(outdir):
            sys.exit(f"{outdir} already holds results; pass --resume to continue it "
                     f"or choose another --outdir")
    else:
        write_json(cfg_path, config)

    done = load_done(outdir) if args.resume else set()
    todo = [s for s in samples if s["question_id"] not in done]
    print(f"[GeoJeV] bed={bed} questions={len(samples)} todo={len(todo)} "
          f"outlet={args.evidence_outlet} outdir={outdir}", flush=True)
    if not todo:
        return

    model = build_answerer(
        args.answer_model, jev_model=args.jev_model,
        answer_model_path=config["answer_model_path"],
        max_new_tokens=args.max_new_tokens, temperature=args.temperature,
        max_step=args.max_step, depth_limit=args.depth_limit,
        branch_cap=args.branch_cap, delta=args.delta,
        evidence_outlet=args.evidence_outlet)
    trace_dir = os.path.join(outdir, "traces")
    os.makedirs(trace_dir, exist_ok=True)

    res_path = os.path.join(outdir, "results.jsonl")
    for i, rec in enumerate(todo, 1):
        message = [dict(type="image", value=rec["image_path"]),
                   dict(type="text", value=question_text(rec))]
        model._current_category = rec.get("category")
        t0 = time.time()
        t1 = t2 = None
        status, answer, canvas_rel = "ok", None, None
        try:
            message = model.zoom_search(message)
            t1 = time.time()
            if args.save_canvas and model.last_canvas is not None:
                os.makedirs(os.path.join(outdir, "canvases"), exist_ok=True)
                canvas_rel = f"canvases/{safe_name(rec['question_id'])}.jpg"
                model.last_canvas.convert("RGB").save(
                    os.path.join(outdir, canvas_rel), "JPEG", quality=95)
            answer = model.answer(message)
            t2 = time.time()
        except Exception as exc:  # noqa: BLE001 - one question must not stop the run
            traceback.print_exc()
            status = f"error: {exc}"
            t2 = t2 or time.time()

        has_choices = bool(rec.get("choices"))
        letter = parse_choice(answer) if has_choices else None
        canvas_s = float(model._last_canvas_seconds or 0.0)
        jev_stats = dict(model.scorer.stats)
        for k, v in model.scorer.stats.items():
            model.scorer.stats[k] = type(v)()
        out = {
            "question_id": rec["question_id"], "category": rec["category"],
            "image_id": model._current_image_name, "bed": bed,
            "ground_truth": rec["ground_truth"], "answer": answer,
            "parsed_choice": letter,
            "predicted_answer": None if has_choices else (answer or "").strip()[:200],
            "correct": (letter == rec["ground_truth"]) if has_choices else None,
            "status": status,
            "seconds_total": round(time.time() - t0, 2),
            "seconds_search": round((t1 - t0) - canvas_s, 2) if t1 is not None else None,
            "seconds_canvas": round(canvas_s, 2) if canvas_s else None,
            "seconds_answer": round(t2 - t1, 2) if (t1 is not None and t2 is not None)
            else None,
            "canvas": canvas_rel, "search_stats": dict(model.search_stats),
            "jev_stats": jev_stats,
            "evidence_outlet": args.evidence_outlet,
            "answer_model": args.answer_model}
        if rec.get("type"):
            out["type"] = rec["type"]
        write_json(os.path.join(trace_dir, safe_name(rec["question_id"]) + ".json"), {
            "question_id": rec["question_id"], "image_id": model._current_image_name,
            "category": rec.get("category"), "events": model.trace})
        with open(res_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        print(f"[{i}/{len(todo)}] {rec['question_id']} {out['seconds_total']}s "
              f"forwards={jev_stats.get('expansions')} tiles="
              f"{out['search_stats'].get('final_tiles')} "
              f"correct={out['correct']} {status if status != 'ok' else ''}",
              flush=True)

    with open(res_path, encoding="utf-8") as f:
        results = [json.loads(line) for line in f if line.strip()]
    scored = [r["correct"] for r in results if r["status"] == "ok" and r["correct"] is not None]
    if scored:
        print(f"DONE n={len(results)} accuracy={sum(scored) / len(scored):.3f}", flush=True)
    else:
        print(f"DONE n={len(results)} (free-form answers: run evaluate.py)", flush=True)


if __name__ == "__main__":
    main()
