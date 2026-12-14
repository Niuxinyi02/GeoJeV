"""LLaVA-OneVision-7B (HF checkpoint) answerer."""
import torch
from PIL import Image

from ..search import GeoJeVSearch


class LLaVAOneVisionAnswerer(GeoJeVSearch):
    def __init__(self, jev_model, answer_model_path, max_new_tokens=1024,
                 **search_kwargs):
        super().__init__(jev_model, **search_kwargs)
        from transformers import (AutoProcessor,
                                  LlavaOnevisionForConditionalGeneration)
        print(f"[GeoJeV] loading answer model {answer_model_path} ...", flush=True)
        self.processor = AutoProcessor.from_pretrained(answer_model_path)
        self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            answer_model_path, dtype=torch.bfloat16, device_map="auto",
            attn_implementation="sdpa")
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        print("[GeoJeV] answer model loaded.", flush=True)

    @torch.no_grad()
    def answer(self, message):
        """One greedy decoding pass over the canvas and the question."""
        content, images = "", []
        for m in message:
            if m["type"] == "text":
                content += m["value"]
            else:
                images.append(m["value"] if isinstance(m["value"], Image.Image)
                              else Image.open(m["value"]).convert("RGB"))
                content += "<image>\n"
        conv = [{"role": "user", "content": [{"type": "text", "text": content}]}]
        prompt = self.processor.apply_chat_template(
            conv, add_generation_prompt=True)
        inputs = self.processor(images=images, text=prompt,
                                return_tensors="pt").to(self.model.device,
                                                        torch.bfloat16)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                  do_sample=False)
        return self.processor.decode(
            out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
