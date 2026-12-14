"""Question manifests: which images and questions a run evaluates.

A manifest is a JSON list with one record per question:

    {
      "question_id": "perception/remote_sensing/color/0001",
      "image": "remote_sensing/03553_Toronto.png",   # relative to the benchmark root
      "question": "What color is the roof ... ?",
      "choices": ["(A) Yellow", "(B) Blue", ...],      # or null for free-form benchmarks
      "ground_truth": "D",
      "category": "color",
      "type": "global"                                  # LRS-GRO only
    }

`data/build_manifests.py` creates the full manifests from the official
annotation files of the three benchmarks.
"""
import json
import os
from typing import List, Optional

# benchmark -> directory under --data-root that holds its images
BED_ROOTS = {
    "mme_realworld_rs": "MME-RealWorld-RS",
    "lrs_vqa": "LRS-VQA",
    "lrs_gro": "LRS-VQA",          # LRS-GRO uses the LRS-VQA image pool
}
MULTIPLE_CHOICE_BEDS = ("mme_realworld_rs",)
REQUIRED_FIELDS = ("question_id", "image", "question", "ground_truth", "category")

FREE_FORM_SUFFIX = "\nAnswer the question using a single word or phrase."


def infer_bed(manifest_path: str) -> Optional[str]:
    """Benchmark named by a manifest file name (e.g. `subset_lrs_gro.json`)."""
    stem = os.path.splitext(os.path.basename(manifest_path))[0]
    for bed in BED_ROOTS:
        if bed in stem:
            return bed
    return None


def load_manifest(path: str, bed: str, data_root: str = "datasets",
                  limit: Optional[int] = None,
                  ids_file: Optional[str] = None) -> List[dict]:
    """Load a manifest, resolve image paths and optionally restrict it.

    Each returned record gets two extra keys: `bed` and `image_path`
    (an absolute path).
    """
    if bed not in BED_ROOTS:
        raise ValueError(f"unknown bed {bed!r}; expected one of {sorted(BED_ROOTS)}")
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path}: a manifest must be a non-empty JSON list")
    for i, r in enumerate(records):
        missing = [k for k in REQUIRED_FIELDS if k not in r]
        if missing:
            raise ValueError(f"{path}: record {i} lacks {missing}")
    if ids_file:
        with open(ids_file, encoding="utf-8") as f:
            wanted = {line.strip() for line in f if line.strip()}
        keep = [r for r in records if r["question_id"] in wanted]
        missing = len(wanted) - len(keep)
        if missing:
            raise ValueError(f"{ids_file}: {missing} ids are not in {path}")
        order = {qid: i for i, qid in enumerate(wanted)}
        keep.sort(key=lambda r: order[r["question_id"]])
        records = keep
    if limit is not None:
        records = records[:limit]
    root = os.path.join(data_root, BED_ROOTS[bed])
    out = []
    for r in records:
        r = dict(r)
        r["bed"] = bed
        r["image_path"] = r["image"] if os.path.isabs(r["image"]) \
            else os.path.join(root, r["image"])
        if r.get("choices") is not None and not r["choices"]:
            r["choices"] = None
        out.append(r)
    return out


def question_text(record: dict) -> str:
    """The text the models see: the question, plus the answer options if any."""
    choices = record.get("choices")
    if choices:
        return f"{record['question']}\nAnswer choices:\n" + "\n".join(choices)
    return record["question"]


def build_manifest(bed: str, data_root: str = "datasets") -> List[dict]:
    """Create the full manifest of a benchmark from its official annotation file."""
    records = []
    if bed == "mme_realworld_rs":
        path = os.path.join(data_root, "MME-RealWorld-RS",
                            "remote_sensing_annotations.json")
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        for a in rows:
            records.append({
                "question_id": a["Question_id"], "image": a["Image"],
                "question": a["Text"], "choices": list(a["Answer choices"]),
                "ground_truth": a["Ground truth"], "category": a["Category"]})
    elif bed == "lrs_vqa":
        path = os.path.join(data_root, "LRS-VQA", "LRS_VQA_merged.jsonl")
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    a = json.loads(line)
                    records.append({
                        "question_id": a["question_id"], "image": a["image"],
                        "question": a["text"], "choices": None,
                        "ground_truth": a["ground_truth"],
                        "category": a["category"]})
    elif bed == "lrs_gro":
        path = os.path.join(data_root, "LRS-GRO", "test.jsonl")
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                a = json.loads(line)
                records.append({
                    "question_id": a["question_id"],
                    "image": "LRS_VQA/image/" + a["image_name"],
                    # same answering convention as LRS-VQA
                    "question": a["question"].rstrip() + FREE_FORM_SUFFIX,
                    "choices": None, "ground_truth": a["ground_truth"],
                    "category": a["category"], "type": a["type"]})
    else:
        raise ValueError(f"unknown bed {bed!r}; expected one of {sorted(BED_ROOTS)}")
    return records
