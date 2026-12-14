"""Qwen3-VL-8B-Instruct answerer (the paper's main backbone)."""
import torch
from PIL import Image

from ..search import GeoJeVSearch


class Qwen3VLAnswerer(GeoJeVSearch):
    def __init__(self, jev_model, answer_model_path, max_new_tokens=1024,
                 **search_kwargs):
        super().__init__(jev_model, **search_kwargs)
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        print(f"[GeoJeV] loading answer model {answer_model_path} ...", flush=True)
        self.processor = AutoProcessor.from_pretrained(answer_model_path)
        self.tokenizer = self.processor.tokenizer
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            answer_model_path, torch_dtype=torch.bfloat16, device_map="auto")
        self.max_new_tokens = max_new_tokens
        self.model.eval()
        print("[GeoJeV] answer model loaded.", flush=True)

    def answer(self, message):
        """One greedy decoding pass over the canvas and the question.

        The content list interleaves text and image objects and is tokenised
        by ``apply_chat_template`` (the processor needs the vision
        placeholders inside the templated text).  Canvases of very large
        images can exceed the memory of a 32 GB card; in that case the image
        is downsampled and the pass is retried.
        """
        opened = [m["value"] if isinstance(m["value"], Image.Image)
                  else Image.open(m["value"]).convert("RGB")
                  for m in message if m["type"] != "text"]
        for scale in (1.0, 0.5, 0.25):
            content, ii = [], 0
            for m in message:
                if m["type"] == "text":
                    content.append({"type": "text", "text": m["value"]})
                    continue
                im = opened[ii]
                ii += 1
                if scale != 1.0:
                    im = im.resize((max(1, int(im.width * scale)),
                                    max(1, int(im.height * scale))),
                                   Image.BILINEAR)
                content.append({"type": "image", "image": im})
            convs = [[{"role": "user", "content": content}]]
            try:
                inputs = self.processor.apply_chat_template(
                    convs, add_generation_prompt=True, tokenize=True,
                    return_dict=True, return_tensors="pt", padding=True)
                inputs = {k: (v.to(self.model.device) if hasattr(v, "to") else v)
                          for k, v in inputs.items()}
                with torch.inference_mode():
                    out = self.model.generate(
                        **inputs, max_new_tokens=self.max_new_tokens,
                        do_sample=False)
                if scale != 1.0:
                    print(f"[GeoJeV] out-of-memory fallback: image scale "
                          f"{scale}", flush=True)
                return self.tokenizer.decode(
                    out[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True).strip()
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                torch.cuda.empty_cache()
                print(f"[GeoJeV] out of memory at scale {scale}, retrying "
                      f"smaller", flush=True)
        return None
