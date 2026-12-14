"""JeV spatial decision scorer.

At every search step GeoJeV needs a probability distribution over the nine
cells of a 3x3 grid laid over the current region.  The distribution is read
from a frozen JeV decision model with a *single* forward pass:

    region crop  ->  yellow 3x3 grid lines drawn on it (no text labels)
                 ->  JeV 9-way "which region next?" prompt
                 ->  logits of the letter tokens A..I at the decision position
                 ->  softmax(logits / T)

The model is never asked to generate anything; only its next-token logits are
read, so one evaluation costs one forward pass.
"""
import os
import time

import torch
from PIL import Image, ImageDraw

from .jev_schema import SYSTEM_PROMPT, prepare_prompts, safe_json

LETTERS = "ABCDEFGHI"
REGION_NAMES = ["top-left", "top-center", "top-right",
                "middle-left", "center", "middle-right",
                "bottom-left", "bottom-center", "bottom-right"]

DECISION_DESC_SPATIAL = (
    "The image is mentally divided into a 3x3 grid of equal regions: "
    "top-left, top-center, top-right, middle-left, center, middle-right, "
    "bottom-left, bottom-center, bottom-right. "
    "Which region contains the visual information most useful "
    "for continuing the search for the evidence needed to answer the "
    "user's question?\n\nSelect the region that should be examined next. "
    "Focus on the target object, reference object, required attribute, "
    "spatial relation, counting evidence, or contextual evidence relevant "
    "to the question. Do not answer the original question."
)


def render_grid_only(parent):
    """Draw yellow 3x3 grid lines on a copy of the region crop (no labels)."""
    W, H = parent.size
    gw, gh = W // 3, H // 3
    img = parent.copy()
    dr = ImageDraw.Draw(img)
    lw = max(3, min(W, H) // 400)
    for i in range(1, 3):
        dr.line([(gw * i, 0), (gw * i, H)], fill=(255, 255, 0), width=lw)
        dr.line([(0, gh * i), (W, gh * i)], fill=(255, 255, 0), width=lw)
    return img


def branch_user_text(question):
    """User turn of the 9-way decision prompt (JSON schema + question)."""
    choices = [{"code": L, "value": rn,
                "description": f"The {rn} ninth of the image."}
               for L, rn in zip(LETTERS, REGION_NAMES)]
    field = {"name": "decision", "description": DECISION_DESC_SPATIAL,
             "choices": choices}
    return safe_json({"context": question, "schema": [field]}) \
        + "\n\nRequested field: " + safe_json("decision")


#: Image preprocessing of the JeV model as used for the results of the paper:
#: 16 px patches merged 2 x 2, images of 65,536-16,777,216 pixels.
JEV_PREPROCESSOR_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "jev_preprocessor_config.json")


def _has_file(model_path, filename):
    """Whether a model directory or Hub repository holds ``filename``."""
    if os.path.isdir(model_path):
        return os.path.isfile(os.path.join(model_path, filename))
    from transformers.utils import cached_file
    return cached_file(model_path, filename,
                       _raise_exceptions_for_missing_entries=False) is not None


def load_jev_processor(model_path):
    """Tokenizer, image preprocessing and chat template of the JeV model.

    Everything is read from ``model_path`` (a directory or a Hugging Face id),
    as by ``AutoProcessor.from_pretrained``.  The Hub repository of the model
    ships no ``preprocessor_config.json``, so when the model location has
    neither that file nor a ``processor_config.json``, the image processor is
    built from ``JEV_PREPROCESSOR_CONFIG`` instead.
    """
    from transformers import AutoProcessor
    try:
        return AutoProcessor.from_pretrained(model_path)
    except OSError:
        # Only a missing configuration is replaced; any other error (network,
        # unreadable file) is reported as it is.
        if any(_has_file(model_path, name)
               for name in ("preprocessor_config.json", "processor_config.json")):
            raise

    from transformers import (AutoImageProcessor, AutoTokenizer, Qwen3VLProcessor,
                              Qwen3VLVideoProcessor)
    image_processor = AutoImageProcessor.from_pretrained(JEV_PREPROCESSOR_CONFIG)
    video_processor = Qwen3VLVideoProcessor.from_pretrained(JEV_PREPROCESSOR_CONFIG)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    processor_dict, _ = Qwen3VLProcessor.get_processor_dict(model_path)
    return Qwen3VLProcessor(image_processor=image_processor, tokenizer=tokenizer,
                            video_processor=video_processor, **processor_dict)


class JeVSpatialScorer:
    """One multimodal forward per expansion -> 9 region logits/probabilities."""

    def __init__(self, model_path, temperature=2.0):
        self.model_path = model_path
        self.temperature = temperature
        self._model = None
        self._processor = None
        self.stats = {"expansions": 0, "seconds": 0.0,
                      "t_render": 0.0, "t_processor": 0.0, "t_forward": 0.0}

    def load(self):
        if self._model is not None:
            return
        from transformers import AutoModelForMultimodalLM
        print(f"[GeoJeV] loading decision model from {self.model_path} ...",
              flush=True)
        self._processor = load_jev_processor(self.model_path)
        self._model = AutoModelForMultimodalLM.from_pretrained(
            self.model_path, dtype=torch.bfloat16, device_map="auto")
        self._model.eval()
        tok = self._processor.tokenizer
        schema = {"decision": {
            "type": "enum", "description": DECISION_DESC_SPATIAL,
            "choices": list(REGION_NAMES),
            "choice_descriptions": {rn: rn for rn in REGION_NAMES}}}
        prep = prepare_prompts(tok, "placeholder", schema,
                               max_input_tokens=100000)
        self._cand_ids = prep.candidate_ids[0]
        assert len(self._cand_ids) == 9 and len(set(self._cand_ids)) == 9, \
            "the decision model must map A..I to 9 distinct tokens"
        self._cand = torch.tensor(self._cand_ids)
        print(f"[GeoJeV] decision model loaded. candidate ids={self._cand_ids}",
              flush=True)

    @torch.inference_mode()
    def score(self, parent_img, question):
        """parent_img: unmodified RGB crop of the region being expanded.

        Returns {letter: {"logit": float, "prob": float}} for letters A..I in
        grid-scan order (top-left first).
        """
        self.load()
        t0 = time.time()
        img = render_grid_only(parent_img)
        t_render = time.time() - t0

        convs = [[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": branch_user_text(question)}]},
        ]]
        t0 = time.time()
        inputs = self._processor.apply_chat_template(
            convs, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt", padding=True,
            enable_thinking=False)
        inputs = {k: (v.to(self._model.device) if hasattr(v, "to") else v)
                  for k, v in inputs.items()}
        t_proc = time.time() - t0

        pos = int(inputs["attention_mask"][0].sum().item()) - 1
        t0 = time.time()
        outputs = self._model(**inputs, use_cache=False,
                              logits_to_keep=torch.tensor(
                                  [pos], device=self._model.device))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_fwd = time.time() - t0

        row = outputs.logits[0, 0, self._cand.to(outputs.logits.device)]
        row = row.float()
        probs = torch.softmax(row / self.temperature, dim=0)
        out = {L: {"logit": float(l), "prob": float(p)}
               for L, l, p in zip(LETTERS, row.cpu().tolist(),
                                  probs.cpu().tolist())}
        self.stats["expansions"] += 1
        self.stats["seconds"] += time.time() - t0 + t_render + t_proc
        self.stats["t_render"] += t_render
        self.stats["t_processor"] += t_proc
        self.stats["t_forward"] += t_fwd
        del outputs, inputs
        return out


# Name kept for readers of the research code; same class.
SFBranchScorer = JeVSpatialScorer
