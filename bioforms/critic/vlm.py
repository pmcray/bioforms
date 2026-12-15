"""Tier 3 & Hybrid Local Vision-Language Model (VLM) Horror Critic for GPU / Colab runs.

Designed for zero-API-cost local inference on Google Colab (T4 16GB / L4 / A100) using
HuggingFace VLMs such as ``Qwen/Qwen2.5-VL-7B-Instruct`` in 4-bit NF4 quantization.
All ML dependencies are lazily imported so CPU-only hosts import cleanly.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Sequence
import numpy as np
from PIL import Image

from ..anatomy.metrics import MorphologyReport, analyze_bioform
from ..anatomy.primitives import BioformScene
from .base import HorrorCritic, HorrorScore
from .contact_sheet import SelectionDecision
from .silhouette import SilhouetteHorrorCritic


DEFAULT_VLM_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"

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


CONTACT_SHEET_CURATOR_PROMPT = """You are an evolutionary art director curating Generation {generation:02d} of an alien bioform breeding campaign.
Inspect the labeled contact sheet image and the Tier-1 morphological telemetry below.

Your goal: select the top {select_k} MOST TERRIFYING, genuinely alien, anatomically believable bioforms to breed the next generation, while preserving morphological diversity across body plans (stalker, scolopendra, ocellar_crown, weaver) and vetoing any broken, floating, flagpole, or bland specimens.

Candidates (Tier-1 telemetry):
{telemetry_table}

Return ONLY a JSON object with these exact keys:
{{
  "selected_ids": ["ID1", "ID2", ...],
  "vetoed_ids": ["ID_BAD1", ...],
  "scores_override": {{"ID1": 9.4, "ID2": 9.1}},
  "rationale": "1-2 concise sentences explaining why the selected organisms are the most horrifying and why any vetoed ones were rejected."
}}

Rules:
- Choose exact candidate IDs from the table above (e.g., G{generation:02d}_00).
- Put the single most horrifying specimen first in selected_ids.
- scores_override values may be 0-10 or 0-1 for the specimens you want to boost or penalize visually.
- Do not include vetoed_ids inside selected_ids."""


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Extract and parse the first valid JSON object from a model response."""
    cleaned = raw_text.strip()
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return json.loads(fence.group(1))

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in VLM response: {raw_text[:200]!r}")
    return json.loads(match.group(0))


def parse_vlm_horror_json(raw_text: str, critic_name: str = "vlm_horror") -> HorrorScore:
    """Parse a VLM JSON response block (tolerant of markdown fences) into a ``HorrorScore``."""
    data = _extract_json_object(raw_text)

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


def parse_contact_sheet_selection_json(
    raw_text: str,
    generation: int,
    valid_ids: Sequence[str],
    reviewer: str = "local_vlm_curator",
) -> SelectionDecision:
    """Parse a VLM contact-sheet curation JSON block into a validated ``SelectionDecision``."""
    data = _extract_json_object(raw_text)
    valid_set = set(valid_ids)
    upper_map = {vid.upper(): vid for vid in valid_ids}

    def _canonical(raw_id: Any) -> Optional[str]:
        s = str(raw_id).strip()
        if s in valid_set:
            return s
        return upper_map.get(s.upper())

    vetoed: List[str] = []
    for item in data.get("vetoed_ids", []) or []:
        cid = _canonical(item)
        if cid and cid not in vetoed:
            vetoed.append(cid)
    veto_set = set(vetoed)

    selected: List[str] = []
    for item in data.get("selected_ids", []) or []:
        cid = _canonical(item)
        if cid and cid not in veto_set and cid not in selected:
            selected.append(cid)

    raw_overrides = data.get("scores_override", {}) or {}
    parsed_overrides: Dict[str, float] = {}
    if isinstance(raw_overrides, dict):
        numeric_vals: Dict[str, float] = {}
        for k, v in raw_overrides.items():
            cid = _canonical(k)
            if cid is None:
                continue
            try:
                numeric_vals[cid] = float(v)
            except (TypeError, ValueError):
                continue
        is_ten = any(v > 1.0 for v in numeric_vals.values())
        for cid, val in numeric_vals.items():
            parsed_overrides[cid] = float(np.clip(val / 10.0 if is_ten else val, 0.0, 1.0))

    rationale = str(data.get("rationale", "")).strip()
    return SelectionDecision(
        generation=generation,
        selected_ids=selected,
        vetoed_ids=vetoed,
        scores_override=parsed_overrides,
        rationale=rationale,
        reviewer=reviewer,
    )


def compose_multiview_pair(stance_img: np.ndarray, portrait_img: np.ndarray, gap: int = 6) -> np.ndarray:
    """Combine a 3/4 stance render and close-up predator portrait side-by-side for VLM inspection."""
    h1, w1, _ = stance_img.shape
    h2, w2, _ = portrait_img.shape
    target_h = max(h1, h2)
    p1 = Image.fromarray(stance_img, mode="RGB")
    p2 = Image.fromarray(portrait_img, mode="RGB")
    if h1 != target_h:
        p1 = p1.resize((int(round(w1 * target_h / h1)), target_h), Image.Resampling.BILINEAR)
    if h2 != target_h:
        p2 = p2.resize((int(round(w2 * target_h / h2)), target_h), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (p1.width + gap + p2.width, target_h), color=(14, 16, 22))
    canvas.paste(p1, (0, 0))
    canvas.paste(p2, (p1.width + gap, 0))
    return np.asarray(canvas, dtype=np.uint8)


class VLMHorrorCritic(HorrorCritic):
    """Local HuggingFace VLM horror critic (Colab GPU-optimized, 4-bit NF4 ready, lazily loaded).

    Exposes ``generate_text()`` so a single loaded local VLM instance can power:
    - per-specimen visual scoring (``score``)
    - generation contact-sheet curation (``curate_contact_sheet``)
    - structural L-system grammar polishing (``StructuralGrammarPolisher``)
    without duplicating GPU VRAM.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_VLM_MODEL,
        device: str = "auto",
        load_in_4bit: Optional[bool] = None,
        max_new_tokens: int = 256,
        fallback_critic: Optional[HorrorCritic] = None,
        generate_fn: Optional[Callable[[str, Optional[List[Image.Image]], int], str]] = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = int(max_new_tokens)
        self.fallback_critic = fallback_critic if fallback_critic is not None else SilhouetteHorrorCritic()
        self._generate_fn = generate_fn
        self.name = f"vlm:{model_name}"
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        if self._generate_fn is not None or self._model is not None:
            return
        try:
            import torch
            import transformers
            from transformers import AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "VLMHorrorCritic requires `torch` and `transformers`. "
                "Install with: pip install -e '.[vlm]'"
            ) from exc

        has_cuda = torch.cuda.is_available()
        compute_dtype = (
            torch.bfloat16
            if (has_cuda and torch.cuda.is_bf16_supported())
            else (torch.float16 if has_cuda else torch.float32)
        )

        use_4bit = self.load_in_4bit
        if use_4bit is None:
            # Default to 4-bit NF4 on CUDA when bitsandbytes is available (fits 7B VLMs on Colab T4 16GB)
            if has_cuda:
                try:
                    import bitsandbytes  # noqa: F401
                    use_4bit = True
                except ImportError:
                    use_4bit = False
            else:
                use_4bit = False

        load_kwargs: Dict[str, Any] = {"device_map": self.device if has_cuda else None}
        if use_4bit and has_cuda:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
        else:
            load_kwargs["torch_dtype"] = compute_dtype

        # Drop None values (e.g. device_map=None on CPU)
        load_kwargs = {k: v for k, v in load_kwargs.items() if v is not None}

        # Cap vision token budget for large contact sheets so 7B VLMs stay safely within Colab T4 16GB VRAM
        try:
            self._processor = AutoProcessor.from_pretrained(
                self.model_name,
                min_pixels=256 * 28 * 28,
                max_pixels=1280 * 28 * 28,
            )
        except TypeError:
            self._processor = AutoProcessor.from_pretrained(self.model_name)

        # Prefer modern AutoModelForImageTextToText (supports Qwen2.5-VL, Qwen2-VL, etc.)
        model_cls = getattr(transformers, "AutoModelForImageTextToText", None)
        if model_cls is None:
            model_cls = getattr(transformers, "Qwen2_5_VLForConditionalGeneration", None)
        if model_cls is None:
            model_cls = getattr(transformers, "Qwen2VLForConditionalGeneration", None)
        if model_cls is None:
            raise RuntimeError("Installed `transformers` version lacks Qwen-VL / AutoModelForImageTextToText support.")

        self._model = model_cls.from_pretrained(self.model_name, **load_kwargs)
        self._model.eval()

    def generate_text(
        self,
        prompt: str,
        images: Optional[Sequence[Image.Image]] = None,
        max_new_tokens: Optional[int] = None,
    ) -> str:
        """Run deterministic greedy local generation with zero or more PIL images."""
        img_list = list(images) if images else None
        tok_limit = int(max_new_tokens if max_new_tokens is not None else self.max_new_tokens)

        if self._generate_fn is not None:
            return self._generate_fn(prompt, img_list, tok_limit)

        self._ensure_loaded()
        import torch

        content: List[Dict[str, Any]] = []
        if img_list:
            for pil_img in img_list:
                content.append({"type": "image", "image": pil_img})
        content.append({"type": "text", "text": prompt})

        messages = [{"role": "user", "content": content}]
        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if img_list:
            inputs = self._processor(text=[text], images=img_list, padding=True, return_tensors="pt")
        else:
            inputs = self._processor(text=[text], padding=True, return_tensors="pt")
        inputs = inputs.to(self._model.device)

        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=tok_limit,
                do_sample=False,
            )
        trimmed = output_ids[:, inputs.input_ids.shape[1] :]
        decoded = self._processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        if torch.cuda.is_available():
            del inputs, output_ids, trimmed
            torch.cuda.empty_cache()
        return decoded

    def score(
        self,
        scene: BioformScene,
        image: Optional[np.ndarray] = None,
        report: Optional[MorphologyReport] = None,
    ) -> HorrorScore:
        if image is None:
            raise ValueError("VLMHorrorCritic requires a rendered RGB image.")
        pil_img = Image.fromarray(image, mode="RGB")
        try:
            decoded = self.generate_text(HORROR_CRITIC_PROMPT, images=[pil_img], max_new_tokens=self.max_new_tokens)
            return parse_vlm_horror_json(decoded, critic_name=self.name)
        except Exception as exc:
            if self.fallback_critic is not None:
                fb = self.fallback_critic.score(scene, image=image, report=report)
                fb.notes = f"[vlm_fallback:{exc.__class__.__name__}] {fb.notes}"
                return fb
            raise

    def curate_contact_sheet(
        self,
        generation: int,
        sheet_path: str | Path,
        candidates: Sequence[Dict[str, Any]],
        select_k: int = 4,
    ) -> SelectionDecision:
        """Inspect a generation contact sheet PNG + Tier-1 telemetry and return a ``SelectionDecision``."""
        valid_ids = [str(c["lineage_id"]) for c in candidates]
        lines = []
        for c in candidates:
            lines.append(
                f"- {c['lineage_id']}: bauplan={c.get('bauplan', '?')}, "
                f"turing={c.get('turing_preset', '?')}, "
                f"tier1={float(c.get('fitness', 0.0)):.3f}, "
                f"arachnid={float(c.get('arachnid_index', 0.0)):.2f}, "
                f"hept={float(c.get('heptamerous_score', 0.0)):.2f}, "
                f"pen={float(c.get('artifact_penalty', 0.0)):.2f}"
            )
        prompt = CONTACT_SHEET_CURATOR_PROMPT.format(
            generation=generation,
            select_k=select_k,
            telemetry_table="\n".join(lines),
        )
        pil_sheet = Image.open(Path(sheet_path)).convert("RGB")
        raw = self.generate_text(prompt, images=[pil_sheet], max_new_tokens=360)
        return parse_contact_sheet_selection_json(
            raw,
            generation=generation,
            valid_ids=valid_ids,
            reviewer=self.name,
        )


class HybridHorrorCritic(HorrorCritic):
    """Per-specimen hybrid critic blending Tier-1 geometric/silhouette checks with local VLM visual taste."""

    def __init__(
        self,
        vlm_critic: VLMHorrorCritic,
        silhouette_critic: Optional[SilhouetteHorrorCritic] = None,
        vlm_weight: float = 0.60,
    ) -> None:
        self.vlm_critic = vlm_critic
        self.silhouette_critic = silhouette_critic or SilhouetteHorrorCritic()
        self.vlm_weight = float(np.clip(vlm_weight, 0.0, 1.0))
        self.name = f"hybrid({self.silhouette_critic.name}+{self.vlm_critic.name})"

    def score(
        self,
        scene: BioformScene,
        image: Optional[np.ndarray] = None,
        report: Optional[MorphologyReport] = None,
    ) -> HorrorScore:
        rep = report if report is not None else analyze_bioform(scene)
        t1 = self.silhouette_critic.score(scene, image=image, report=rep)
        if image is None:
            return t1
        t3 = self.vlm_critic.score(scene, image=image, report=rep)
        w = self.vlm_weight
        inv = 1.0 - w
        # Keep the stricter artifact penalty so neither 3D flagpoles nor visual artifacts sneak through
        pen = max(t1.artifact_penalty, t3.artifact_penalty)
        blended_total = float(np.clip((inv * t1.total + w * t3.total) * (1.0 - 0.25 * max(pen - min(t1.artifact_penalty, t3.artifact_penalty), 0.0)), 0.0, 1.0))
        return HorrorScore(
            total=blended_total,
            arachnid_dread=inv * t1.arachnid_dread + w * t3.arachnid_dread,
            silhouette_spikiness=inv * t1.silhouette_spikiness + w * t3.silhouette_spikiness,
            uncanny_asymmetry=inv * t1.uncanny_asymmetry + w * t3.uncanny_asymmetry,
            predatory_stance=inv * t1.predatory_stance + w * t3.predatory_stance,
            visceral_detail=inv * t1.visceral_detail + w * t3.visceral_detail,
            artifact_penalty=pen,
            critic_name=self.name,
            notes=f"T1={t1.total:.2f} VLM={t3.total:.2f} | {t3.notes}".strip(),
        )


class HybridCampaignCurator:
    """Hybrid Tier-1 + Contact-Sheet Local VLM curator for ``EvolutionCampaign``.

    Modes:
    - ``"hybrid_vlm"`` (default): Tier-1 scores every specimen; the local VLM visually inspects
      the generation contact sheet to select/veto/override scores, and final parent ranking blends
      VLM preference with Tier-1 geometric rigor while enforcing bauplan diversity.
    - ``"contact_vlm"``: Trusts the local VLM's contact-sheet ``selected_ids`` order directly
      (backfilling from top non-vetoed Tier-1 specimens only if fewer than ``select_k`` are returned).
    - ``"tier1"``: Deterministic CPU-only selection using Tier-1 ``SilhouetteHorrorCritic`` with
      bauplan diversity and automatic artifact vetoing.
    """

    def __init__(
        self,
        mode: str = "hybrid_vlm",
        vlm_critic: Optional[VLMHorrorCritic] = None,
        select_k: int = 4,
        vlm_weight: float = 0.55,
    ) -> None:
        if mode not in ("hybrid_vlm", "contact_vlm", "tier1"):
            raise ValueError(f"Unsupported curator mode: {mode!r}")
        self.mode = mode
        self.vlm_critic = vlm_critic
        self.select_k = int(max(select_k, 1))
        self.vlm_weight = float(np.clip(vlm_weight, 0.0, 1.0))

    def select(
        self,
        generation: int,
        sheet_path: str | Path,
        specimens: Sequence[Any],
    ) -> SelectionDecision:
        """Produce an auditable ``SelectionDecision`` for ``generation``."""
        if not specimens:
            raise ValueError("Cannot curate an empty generation.")

        cand_dicts = [
            {
                "lineage_id": s.lineage_id,
                "bauplan": s.genome.bauplan,
                "turing_preset": s.genome.turing_preset,
                "fitness": float(s.fitness),
                "arachnid_index": float(s.report.arachnid_index),
                "heptamerous_score": float(s.report.heptamerous_score),
                "artifact_penalty": float(s.horror_score.artifact_penalty) if s.horror_score else 0.0,
            }
            for s in specimens
        ]
        by_id = {s.lineage_id: s for s in specimens}
        k = min(self.select_k, len(specimens))

        if self.mode == "tier1" or self.vlm_critic is None:
            return self._select_tier1_diverse(generation, specimens, k, reviewer="tier1_silhouette_curator")

        try:
            raw_dec = self.vlm_critic.curate_contact_sheet(
                generation=generation,
                sheet_path=sheet_path,
                candidates=cand_dicts,
                select_k=k,
            )
        except Exception as exc:
            fb = self._select_tier1_diverse(generation, specimens, k, reviewer=f"tier1_fallback:{exc.__class__.__name__}")
            fb.rationale = f"[vlm_curator_fallback:{exc.__class__.__name__}] {fb.rationale}"
            return fb

        veto_set = set(raw_dec.vetoed_ids)
        # Never allow all specimens to be vetoed
        if len(veto_set) >= len(specimens):
            veto_set.clear()

        if self.mode == "contact_vlm":
            selected = [sid for sid in raw_dec.selected_ids if sid in by_id and sid not in veto_set][:k]
            if len(selected) < k:
                for s in sorted(specimens, key=lambda x: x.fitness, reverse=True):
                    if len(selected) >= k:
                        break
                    if s.lineage_id not in selected and s.lineage_id not in veto_set:
                        selected.append(s.lineage_id)
            return SelectionDecision(
                generation=generation,
                selected_ids=selected,
                vetoed_ids=sorted(veto_set),
                scores_override=dict(raw_dec.scores_override),
                rationale=raw_dec.rationale or "Contact-sheet local VLM selection.",
                reviewer=raw_dec.reviewer,
            )

        # mode == "hybrid_vlm": blend Tier-1 geometric score with VLM contact-sheet ranks & overrides
        blended_scores: Dict[str, float] = {}
        rank_bonus = {
            sid: 0.92 - 0.06 * idx for idx, sid in enumerate(raw_dec.selected_ids)
        }
        for s in specimens:
            sid = s.lineage_id
            t1_score = float(s.fitness)
            if sid in veto_set:
                blended_scores[sid] = t1_score * 0.25
                continue
            vlm_signal = raw_dec.scores_override.get(sid, rank_bonus.get(sid, t1_score * 0.85))
            blended_scores[sid] = float(
                np.clip((1.0 - self.vlm_weight) * t1_score + self.vlm_weight * vlm_signal, 0.0, 1.0)
            )

        # Pick top-k non-vetoed with gentle bauplan diversity preservation
        non_vetoed = [s for s in specimens if s.lineage_id not in veto_set]
        ranked = sorted(non_vetoed, key=lambda s: blended_scores[s.lineage_id], reverse=True)

        selected: List[str] = []
        seen_bauplans = set()
        # First pass: prefer distinct bauplans among strong candidates
        for s in ranked:
            if len(selected) >= k:
                break
            bp = s.genome.bauplan
            if bp not in seen_bauplans or len(selected) < 2:
                selected.append(s.lineage_id)
                seen_bauplans.add(bp)
        # Second pass: backfill remaining slots purely by blended score
        for s in ranked:
            if len(selected) >= k:
                break
            if s.lineage_id not in selected:
                selected.append(s.lineage_id)

        return SelectionDecision(
            generation=generation,
            selected_ids=selected,
            vetoed_ids=sorted(veto_set),
            scores_override={sid: round(blended_scores[sid], 4) for sid in selected},
            rationale=raw_dec.rationale or "Hybrid Tier-1 + local VLM contact-sheet selection.",
            reviewer=f"hybrid({raw_dec.reviewer})",
        )

    @staticmethod
    def _select_tier1_diverse(
        generation: int,
        specimens: Sequence[Any],
        k: int,
        reviewer: str,
    ) -> SelectionDecision:
        ranked = sorted(specimens, key=lambda s: s.fitness, reverse=True)
        vetoed = [
            s.lineage_id
            for s in ranked
            if s.horror_score is not None and s.horror_score.artifact_penalty >= 0.45
        ]
        if len(vetoed) >= len(specimens):
            vetoed = []
        veto_set = set(vetoed)
        pool = [s for s in ranked if s.lineage_id not in veto_set]

        selected: List[str] = []
        seen_bp = set()
        for s in pool:
            if len(selected) >= k:
                break
            if s.genome.bauplan not in seen_bp:
                selected.append(s.lineage_id)
                seen_bp.add(s.genome.bauplan)
        for s in pool:
            if len(selected) >= k:
                break
            if s.lineage_id not in selected:
                selected.append(s.lineage_id)

        return SelectionDecision(
            generation=generation,
            selected_ids=selected,
            vetoed_ids=vetoed,
            rationale=f"Tier-1 silhouette/posture selection across {len(seen_bp)} bauplans.",
            reviewer=reviewer,
        )
