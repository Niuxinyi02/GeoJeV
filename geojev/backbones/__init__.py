"""Frozen MLLMs that answer the question from the evidence canvas.

Both backbones subclass :class:`geojev.search.GeoJeVSearch`, so one object
both runs the search and produces the final answer.
"""
from .qwen3_vl import Qwen3VLAnswerer
from .llava_ov import LLaVAOneVisionAnswerer

# name -> (class, default Hugging Face model id)
ANSWER_MODELS = {
    "qwen3": (Qwen3VLAnswerer, "Qwen/Qwen3-VL-8B-Instruct"),
    "llava_ov": (LLaVAOneVisionAnswerer, "llava-hf/llava-onevision-qwen2-7b-ov-hf"),
}

DEFAULT_JEV_MODEL = "metask-ai/metask-jev-4b-policy-mix"


def build_answerer(answer_model, jev_model=DEFAULT_JEV_MODEL,
                   answer_model_path=None, max_new_tokens=1024, **search_kwargs):
    """Create the search + answer object for one answering backbone.

    `jev_model` and `answer_model_path` accept a local directory or a
    Hugging Face model id.  `search_kwargs` are forwarded to GeoJeVSearch.
    """
    if answer_model not in ANSWER_MODELS:
        raise ValueError(f"answer_model must be one of {sorted(ANSWER_MODELS)}, "
                         f"got {answer_model!r}")
    cls, default_path = ANSWER_MODELS[answer_model]
    return cls(jev_model=jev_model,
               answer_model_path=answer_model_path or default_path,
               max_new_tokens=max_new_tokens, **search_kwargs)


__all__ = ["ANSWER_MODELS", "DEFAULT_JEV_MODEL", "LLaVAOneVisionAnswerer",
           "Qwen3VLAnswerer", "build_answerer"]
