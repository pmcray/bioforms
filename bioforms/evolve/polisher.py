"""Local LLM Champion Structural Grammar Polisher.

Keeps parametric ``BioformGenome`` breeding cleanly intact while allowing a shared local
LLM/VLM (such as ``Qwen/Qwen2.5-VL-7B-Instruct`` via ``VLMHorrorCritic.generate_text``)
to propose genuine *structural* L-system mutations to top champion `.l` grammars
(e.g., bifurcating raptorial claws, asymmetric cephalic tendrils, dorsal spine crests,
extra trypophobic pore clusters, or webbed thoracic struts).

Every proposed grammar passes through a strict deterministic validation sandbox:
1. Safe `.l` extraction & parse (`parse_lsystem`)
2. Bounded L-system derivation (capped iterations + symbol budget)
3. 3D turtle interpretation + primitive budget + finite bounding span check
4. Rendering + Horror Critic scoring (must beat parent & pass artifact threshold)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image

from ..anatomy.metrics import MorphologyReport, analyze_bioform
from ..anatomy.primitives import BioformScene
from ..critic.base import HorrorCritic, HorrorScore
from ..critic.silhouette import SilhouetteHorrorCritic
from ..critic.vlm import VLMHorrorCritic
from ..lsystem.parser import parse_lsystem
from ..lsystem.rewriter import LSystemRewriter
from ..lsystem.turtle import BioformTurtle
from ..render.raymarch import CameraConfig, render_bioform, save_png


STRUCTURAL_POLISHER_PROMPT = """You are an alien bioform morphologist and L-system engineer.
Below is a champion alien bioform `.l` grammar along with its current Horror Critic telemetry.
Your task is to propose ONE bold, anatomically coherent STRUCTURAL L-system mutation that makes
this organism MORE terrifying, more genuinely non-terrestrial, and richer in silhouette/visceral
detail WITHOUT breaking its grounded crouched posture or causing floating/flagpole artifacts.

Available Bioforms L-system symbols & directives:
- Directives: default_iter = 2..3, plant_feet = 1, auto_webbing = 1, web_thickness = 0.014..0.024,
  turing_preset = labyrinth_carapace | trypo_pores | venom_warning | leopard_chitin,
  smooth_k = 0.045..0.078, chitin_rib_freq = 18..30, chitin_rib_amp = 0.012..0.024
- Turtle commands: F(l), f(l), +(a), -(a), &(a), ^(a), /(a), \\(a), [, ]
- Anatomy primitives:
  - @C(len, r0, r1) : tapered chitinous segment
  - @J(r)           : swollen joint condyle
  - @O(rx, ry, rz)  : oriented carapace ellipsoid
  - @P(n, w, step, arch) : shingled thoracic/abdominal armor plates
  - @H(len, r, curve)    : curved serrated hooked mandible / sickle claw
  - @S(n, len, angle[, r]) : radial whorl of sensory spines/setae
  - @E(n, r, spread)     : cluster of obsidian ocelli (eyes)
  - @T(n, r, spread)     : negative-SDF trypophobic dermal pore cluster
  - @W(span, thickness)  : translucent fleshy joint web membrane
  - @M(mat_id)           : material (0=chitin, 1=carapace, 2=membrane, 3=ocellus, 4=claw, 5=biolum)
  - @K(phase, amp, axis) : kinematic joint binding
  - @G(group_id)         : limb group ID for foot-planting IK

Parent ID: {parent_id}
Parent Horror Score: {parent_fitness:.3f} (Arachnid={arachnid:.2f}, Hept={hept:.2f})
Critic Notes: {critic_notes}
Mutation Goal Hint: {mutation_hint}

Parent `.l` Grammar:
```lsystem
{parent_grammar}
```

Requirements:
- Keep `plant_feet = 1` and `default_iter <= 3` so limbs remain grounded and fast to evaluate.
- Keep balanced brackets `[` and `]`, valid production rules (`LHS -> RHS`), and an `axiom:` line.
- Make a meaningful structural improvement (e.g., split/bifurcated raptorial tarsus claws, extra
  asymmetric dorsal spine ridge, secondary cephalic pedipalps, deeper clustered carapace pores,
  or webbed thoracic struts)—do not just tweak a single number trivially.
- Return the complete modified `.l` grammar inside a single ```lsystem ... ``` fenced block,
  preceded by one short line starting with `MUTATION:` describing what you changed."""


DEFAULT_MUTATION_HINTS: Tuple[str, ...] = (
    "Add asymmetric bifurcated raptorial sickle claws (@H) and sensory spine whorls (@S) on the lead hunting limbs.",
    "Carve a secondary dorsal cluster of negative-SDF trypophobic dermal pores (@T) framed by shingled armor plates (@P) and extra ocelli (@E).",
    "Add menacing forward cephalic pedipalps with hooked mandibles (@H) and stretched translucent joint membranes (@W).",
    "Introduce chiral limb asymmetry with subtle bioluminescent joint accents (@M(5)) and barbed tarsal spurs.",
)


@dataclass
class PolishedMutant:
    """Validated structural `.l` grammar mutant derived from a champion specimen."""

    mutant_id: str
    parent_id: str
    parent_fitness: float
    mutant_fitness: float
    improved: bool
    mutation_notes: str
    grammar_text: str
    report: Dict[str, Any]
    horror_score: Dict[str, Any]
    grammar_path: Optional[str] = None
    image_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def extract_lsystem_block(raw_text: str) -> Tuple[str, str]:
    """Extract ``(grammar_text, mutation_notes)`` from an LLM response."""
    notes = ""
    for line in raw_text.splitlines():
        stripped = line.strip()
        if stripped.upper().startswith("MUTATION:"):
            notes = stripped.split(":", 1)[1].strip()
            break

    fence = re.search(
        r"```(?:lsystem|l|text|txt)?\s*\n(.*?)```",
        raw_text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence:
        grammar = fence.group(1).strip()
        return grammar, notes

    # Fallback: take everything starting from the first comment/#define/axiom line
    lines = raw_text.splitlines()
    start_idx = None
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("#") or s.startswith("axiom:") or "=" in s:
            start_idx = idx
            break
    if start_idx is not None:
        return "\n".join(lines[start_idx:]).strip(), notes

    return raw_text.strip(), notes


def validate_and_score_grammar(
    grammar_text: str,
    name: str,
    seed: int = 42,
    critic: Optional[HorrorCritic] = None,
    camera: Optional[CameraConfig] = None,
    max_iterations: int = 4,
    max_symbols: int = 12000,
    max_primitives: int = 900,
    max_artifact_penalty: float = 0.35,
) -> Tuple[BioformScene, MorphologyReport, HorrorScore, np.ndarray]:
    """Deterministically sandbox-parse, rewrite, interpret, render, and score an L-system grammar.

    Raises ``ValueError`` if the grammar is syntactically invalid, blows up in symbol/primitive
    count, produces degenerate/non-finite geometry, or exceeds ``max_artifact_penalty``.
    """
    if "axiom:" not in grammar_text:
        raise ValueError("Proposed grammar is missing an `axiom:` declaration.")

    axiom, rules, ctx = parse_lsystem(grammar_text)
    if not axiom:
        raise ValueError("Proposed grammar has an empty axiom.")

    iters = int(ctx.get("default_iter", 3))
    if iters < 0 or iters > max_iterations:
        iters = max(0, min(iters, max_iterations))

    rewriter = LSystemRewriter(rules, ctx, seed=seed)
    derived = [s.copy() for s in axiom]
    for _ in range(iters):
        derived = rewriter.rewrite_once(derived)
        if len(derived) > max_symbols:
            raise ValueError(f"Grammar derivation exceeded symbol budget ({len(derived)} > {max_symbols}).")

    # Quick bracket balance check so malformed LLM output doesn't silently truncate limbs
    depth = 0
    for sym in derived:
        if sym.char == "[":
            depth += 1
        elif sym.char == "]":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced closing bracket `]` in derived L-system.")
    if depth != 0:
        raise ValueError(f"Unbalanced brackets in derived L-system (net depth {depth}).")

    pipe_flag = bool(int(float(ctx.get("use_pipe_model", 0))))
    scene = BioformTurtle().interpret(derived, context=ctx, name=name, use_pipe_model=pipe_flag)

    n_prims = (
        len(scene.capsules)
        + len(scene.ellipsoids)
        + len(scene.joints)
        + len(scene.ocelli)
        + len(scene.pores)
        + len(scene.membranes)
    )
    if len(scene.capsules) + len(scene.ellipsoids) < 3:
        raise ValueError("Proposed grammar produced trivial/empty anatomy (< 3 structural primitives).")
    if n_prims > max_primitives:
        raise ValueError(f"Proposed grammar exceeded primitive budget ({n_prims} > {max_primitives}).")

    bmin, bmax = scene.bounds()
    if not (np.all(np.isfinite(bmin)) and np.all(np.isfinite(bmax))):
        raise ValueError("Proposed grammar produced non-finite 3D coordinates.")
    span = float(np.max(bmax - bmin))
    if span < 1.2 or span > 20.0:
        raise ValueError(f"Proposed grammar bounding span out of bounds ({span:.2f}).")

    report = analyze_bioform(scene)
    cam = camera or CameraConfig(width=192, height=192, max_steps=56, lighting_preset="predator_horror")
    img = render_bioform(scene, camera=cam)

    active_critic = critic or SilhouetteHorrorCritic()
    h_score = active_critic.score(scene, image=img, report=report)
    if h_score.artifact_penalty > max_artifact_penalty:
        raise ValueError(
            f"Proposed mutant rejected by artifact gate (penalty={h_score.artifact_penalty:.2f} > {max_artifact_penalty:.2f})."
        )

    return scene, report, h_score, img


class StructuralGrammarPolisher:
    """Champion Structural Polisher powered by a shared local LLM/VLM (or injected callable).

    Reuses ``VLMHorrorCritic.generate_text`` when given a ``VLMHorrorCritic`` instance so no
    extra GPU memory is consumed on Colab.
    """

    def __init__(
        self,
        vlm_critic: Optional[VLMHorrorCritic] = None,
        score_critic: Optional[HorrorCritic] = None,
        propose_fn: Optional[Callable[[str, Optional[List[Image.Image]]], str]] = None,
        max_new_tokens: int = 900,
        backend: str = "auto",
        thumb_size: int = 192,
    ) -> None:
        if vlm_critic is None and propose_fn is None:
            raise ValueError("StructuralGrammarPolisher requires either `vlm_critic` or `propose_fn`.")
        self.vlm_critic = vlm_critic
        self.score_critic = score_critic or SilhouetteHorrorCritic()
        self._propose_fn = propose_fn
        self.max_new_tokens = int(max_new_tokens)
        self.backend = backend
        self.thumb_size = int(thumb_size)

    def _propose_raw(self, prompt: str, parent_image: Optional[np.ndarray]) -> str:
        imgs = [Image.fromarray(parent_image, mode="RGB")] if parent_image is not None else None
        if self._propose_fn is not None:
            return self._propose_fn(prompt, imgs)
        assert self.vlm_critic is not None
        return self.vlm_critic.generate_text(prompt, images=imgs, max_new_tokens=self.max_new_tokens)

    def polish_champion(
        self,
        parent_id: str,
        parent_grammar: str,
        parent_report: MorphologyReport,
        parent_score: HorrorScore,
        out_dir: str | Path,
        parent_image: Optional[np.ndarray] = None,
        attempts: int = 2,
        seed: int = 42,
        keep_only_improved: bool = True,
    ) -> Tuple[List[PolishedMutant], List[Dict[str, Any]]]:
        """Generate up to ``attempts`` validated structural `.l` mutants of one champion.

        Returns ``(accepted_mutants, audit_log_entries)``.
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        cam = CameraConfig(
            width=self.thumb_size,
            height=self.thumb_size,
            azimuth_deg=30.0,
            elevation_deg=24.0,
            max_steps=56,
            lighting_preset="predator_horror",
            backend=self.backend,
        )

        accepted: List[PolishedMutant] = []
        audit_entries: List[Dict[str, Any]] = []

        for k in range(max(attempts, 1)):
            hint = DEFAULT_MUTATION_HINTS[(seed + k) % len(DEFAULT_MUTATION_HINTS)]
            prompt = STRUCTURAL_POLISHER_PROMPT.format(
                parent_id=parent_id,
                parent_fitness=parent_score.total,
                arachnid=parent_report.arachnid_index,
                hept=parent_report.heptamerous_score,
                critic_notes=parent_score.notes or "None",
                mutation_hint=hint,
                parent_grammar=parent_grammar.strip(),
            )
            mutant_id = f"{parent_id}_mut{k + 1:02d}"

            try:
                raw_response = self._propose_raw(prompt, parent_image)
                grammar_text, notes = extract_lsystem_block(raw_response)
                _, rep, h_score, img = validate_and_score_grammar(
                    grammar_text,
                    name=mutant_id,
                    seed=seed + k + 1,
                    critic=self.score_critic,
                    camera=cam,
                )
            except Exception as exc:
                audit_entries.append(
                    {
                        "mutant_id": mutant_id,
                        "parent_id": parent_id,
                        "status": "rejected_validation",
                        "reason": str(exc),
                    }
                )
                continue

            improved = h_score.total > parent_score.total + 1e-4
            entry: Dict[str, Any] = {
                "mutant_id": mutant_id,
                "parent_id": parent_id,
                "parent_fitness": float(parent_score.total),
                "mutant_fitness": float(h_score.total),
                "improved": improved,
                "mutation_notes": notes,
            }

            if keep_only_improved and not improved:
                entry["status"] = "rejected_not_improved"
                audit_entries.append(entry)
                continue

            g_path = out / f"{mutant_id}.l"
            img_path = out / f"{mutant_id}.png"
            g_path.write_text(grammar_text + "\n", encoding="utf-8")
            save_png(img, img_path)

            mutant = PolishedMutant(
                mutant_id=mutant_id,
                parent_id=parent_id,
                parent_fitness=float(parent_score.total),
                mutant_fitness=float(h_score.total),
                improved=improved,
                mutation_notes=notes,
                grammar_text=grammar_text,
                report=rep.to_dict(),
                horror_score=h_score.to_dict(),
                grammar_path=str(g_path),
                image_path=str(img_path),
            )
            accepted.append(mutant)
            entry["status"] = "accepted"
            entry["grammar_path"] = str(g_path)
            entry["image_path"] = str(img_path)
            audit_entries.append(entry)

        # Persist/append audit log
        log_path = out / "polish_log.json"
        existing: List[Dict[str, Any]] = []
        if log_path.exists():
            try:
                existing = json.loads(log_path.read_text(encoding="utf-8"))
            except Exception:
                existing = []
        existing.extend(audit_entries)
        log_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        return accepted, audit_entries
