"""Tier 3: Pluggable Vision-Language Model (VLM) Horror Critic for GPU / Colab / API runs.

Mirrors the clean protocol of ``cosmic_engine/studio/critic_vision_local.py`` while
specializing the rubric for alien morphology, arachnid dread, and visceral horror.
All ML dependencies are lazily imported so CPU-only hosts import cleanly.
"""
from __future__ import annotations

import json
import re
from typing import Optional
import numpy as np

from ..anatomy.metrics import MorphologyReport
from ..anatomy.primitives import BioformScene
from .base import HorrorCritic, HorrorScore


DEFAULT_VLM_MODEL = "Qwen/Qwen2-VL-2B-Instruct"

HORROR_CRITIC_PROMPT = """You are an art director and evolutionary critic selecting the most terrifying,
viscerally unsettling, genuinely non-terrestrial alien bioforms (especially alien heptamorphoids
and creatures that trigger the human Arachnid reaction).

Score the rendered creature image strictly on six axes from 0 to 10:
- arachnid_dread: visceral spider/arthropod revulsion, predatory splayed stance, sharp hooks/setae
- alien_unfamiliarity: genuinely non-terrestrial anatomy (e.g. 7-fold/chiral symmetry, clustered eyes)
- organic_believability: looks grown and alive rather than a rigid geometric toy or stick figure
- predatory_silhouette: dramatic readable silhouette, grounded limbs, menacing posture
- visceral_detail: wet chitin, dermal pores, segmented armor plates, glossy ocelli, webbed joints
- artifact_penalty: 0 = completely clean anatomy; 10 = severe broken/floating/awkward flagpole artifacts

Return ONLY a JSON object with keys:
{"arachnid_dread": float, "alien_unfamiliarity": float, "organic_believability": float,
 "predatory_silhouette": float, "visceral_detail": float, "artifact_penalty": float,
 "notes": "one concise sentence"}"""


def parse_vlm_horror_json(raw_text: str, critic_name: str = "vlm_horror") -> HorrorScore:
    """Parse a VLM JSON response block (tolerant of markdown fences) into a ``HorrorScore``."""
    match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in VLM response: {raw_text[:200]!r}")
    data = json.loads(match.group(0))

    keys = (
        "arachnid_dread",
        "alien_unfamiliarity",
        "organic_believability",
        "predatory_silhouette",
        "visceral_detail",
        "artifact_penalty",
    )
    # Detect whether the model responded on a 0..10 scale or 0..1 scale consistently across all axes
    is_ten_scale = any(float(data.get(k, 0.0)) > 1.0 for k in keys)

    def _norm(key: str, default: float = 5.0) -> float:
        val = float(data.get(key, default))
        return float(np.clip(val / 10.0 if is_ten_scale else val, 0.0, 1.0))

    dread = _norm("arachnid_dread")
    alien = _norm("alien_unfamiliarity")
    organic = _norm("organic_believability")
    stance = _norm("predatory_silhouette")
    detail = _norm("visceral_detail")
    penalty = _norm("artifact_penalty", default=0.0)

    raw_total = 0.30 * dread + 0.20 * alien + 0.16 * organic + 0.18 * stance + 0.16 * detail
    total = float(np.clip(raw_total * (1.0 - 0.70 * penalty), 0.0, 1.0))

    return HorrorScore(
        total=total,
        arachnid_dread=dread,
        silhouette_spikiness=stance,
        uncanny_asymmetry=alien,
        predatory_stance=0.5 * stance + 0.5 * organic,
        visceral_detail=detail,
        artifact_penalty=penalty,
        critic_name=critic_name,
        notes=str(data.get("notes", "")),
    )


class VLMHorrorCritic(HorrorCritic):
    """Local HuggingFace VLM horror critic (GPU-recommended; lazily loaded)."""

    def __init__(self, model_name: str = DEFAULT_VLM_MODEL, device: str = "auto") -> None:
        self.model_name = model_name
        self.device = device
        self.name = f"vlm:{model_name}"
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError(
                "VLMHorrorCritic requires `torch` and `transformers` (and a GPU is strongly recommended)."
            ) from exc

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self._processor = AutoProcessor.from_pretrained(self.model_name)
        self._model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
            device_map=self.device,
        )

    def score(
        self,
        scene: BioformScene,
        image: Optional[np.ndarray] = None,
        report: Optional[MorphologyReport] = None,
    ) -> HorrorScore:
        if image is None:
            raise ValueError("VLMHorrorCritic requires a rendered RGB image.")
        self._ensure_loaded()
        from PIL import Image

        pil_img = Image.fromarray(image, mode="RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": HORROR_CRITIC_PROMPT},
                ],
            }
        ]
        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(text=[text], images=[pil_img], padding=True, return_tensors="pt")
        inputs = inputs.to(self._model.device)
        output_ids = self._model.generate(**inputs, max_new_tokens=220)
        trimmed = output_ids[:, inputs.input_ids.shape[1] :]
        decoded = self._processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        return parse_vlm_horror_json(decoded, critic_name=self.name)
