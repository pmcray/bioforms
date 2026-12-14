"""Deterministic & critic-driven evolutionary breeder for exotic alien bioforms.

Supports both:
1. Fast batch evolution (``evolve_bioforms``) driven by morphology or a ``HorrorCritic``.
2. Step-by-step visual contact-sheet campaign (``EvolutionCampaign``) where each
   generation renders a labeled contact sheet, a multimodal critic/agent visually
   selects the most horrifying parents & vetoes artifacts, and the next generation
   is bred from those selections with bauplan diversity preservation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from ..lsystem import LSystemRewriter, parse_lsystem
from ..lsystem.turtle import BioformTurtle
from ..anatomy.metrics import MorphologyReport, analyze_bioform
from ..anatomy.primitives import BioformScene
from ..critic.base import HorrorCritic, HorrorScore
from ..critic.contact_sheet import SelectionDecision, render_contact_sheet, save_selection_decision
from ..critic.silhouette import SilhouetteHorrorCritic
from ..render.raymarch import CameraConfig, render_bioform
from .genome import BAUPLANS, BioformGenome


@dataclass
class EvolvedSpecimen:
    lineage_id: str
    generation: int
    genome: BioformGenome
    report: MorphologyReport
    fitness: float
    horror_score: Optional[HorrorScore] = None


def compile_genome_to_scene(genome: BioformGenome, name: str = "evolved", seed: int = 42) -> BioformScene:
    grammar_str = genome.to_lsystem(name=name)
    axiom, rules, ctx = parse_lsystem(grammar_str)
    iters = int(ctx.get("default_iter", 3))
    derived = LSystemRewriter(rules, ctx, seed=seed).rewrite(axiom, iterations=iters)
    return BioformTurtle().interpret(derived, context=ctx, name=name)


def evaluate_genome(
    genome: BioformGenome,
    lineage_id: str = "specimen",
    generation: int = 0,
    seed: int = 42,
    prefer_heptamerous: bool = True,
    critic: Optional[HorrorCritic] = None,
    render_for_critic: bool = False,
    thumb_size: int = 160,
) -> EvolvedSpecimen:
    """Compile genome -> L-system -> 3D BioformScene and score its alien/horror fitness."""
    scene = compile_genome_to_scene(genome, name=lineage_id, seed=seed)
    report = analyze_bioform(scene)

    if critic is not None:
        img = None
        if render_for_critic:
            cam = CameraConfig(
                width=thumb_size,
                height=thumb_size,
                azimuth_deg=30.0,
                elevation_deg=24.0,
                max_steps=56,
                lighting_preset="predator_horror",
            )
            img = render_bioform(scene, camera=cam)
        h_score = critic.score(scene, image=img, report=report)
        return EvolvedSpecimen(
            lineage_id=lineage_id,
            generation=generation,
            genome=genome,
            report=report,
            fitness=h_score.total,
            horror_score=h_score,
        )

    # Fast morphology-only fallback fitness
    bmin, bmax = scene.bounds()
    span = float(np.max(bmax - bmin))
    sanity = 1.0 if 2.0 <= span <= 14.0 else max(0.2, 1.0 - abs(span - 7.0) * 0.08)

    plate_score = min(genome.abdomen_plates / 6.0, 1.0)
    raptorial_bonus = 1.0 if genome.raptorial_leg >= 0 else 0.45
    chiral_bonus = float(np.clip(genome.chiral_twist_deg / 12.0, 0.2, 1.0))
    predator_score = 0.4 * plate_score + 0.35 * raptorial_bonus + 0.25 * chiral_bonus

    hept_weight = 0.26 if prefer_heptamerous else 0.08
    arach_weight = 0.50 if prefer_heptamerous else 0.68

    fitness = float(
        sanity
        * (
            arach_weight * report.arachnid_index
            + hept_weight * report.heptamerous_score
            + 0.16 * predator_score
            + 0.08 * min(report.sharp_joint_count / 14.0, 1.0)
        )
    )
    return EvolvedSpecimen(
        lineage_id=lineage_id,
        generation=generation,
        genome=genome,
        report=report,
        fitness=fitness,
    )


def _select_diverse_elites(
    candidates: List[EvolvedSpecimen],
    top_k: int,
    min_dist: float = 0.55,
) -> List[EvolvedSpecimen]:
    """Greedily pick highest-fitness specimens while enforcing morphological & bauplan diversity."""
    ranked = sorted(candidates, key=lambda s: s.fitness, reverse=True)
    selected: List[EvolvedSpecimen] = []
    sel_vecs: List[np.ndarray] = []

    for spec in ranked:
        if len(selected) >= top_k:
            break
        v = spec.genome.feature_vector()
        if all(float(np.linalg.norm(v - sv)) >= min_dist for sv in sel_vecs):
            selected.append(spec)
            sel_vecs.append(v)

    if len(selected) < top_k:
        used_ids = {s.lineage_id for s in selected}
        for spec in ranked:
            if len(selected) >= top_k:
                break
            if spec.lineage_id not in used_ids:
                selected.append(spec)
                used_ids.add(spec.lineage_id)

    return selected


def evolve_bioforms(
    generations: int = 8,
    pop_size: int = 16,
    elite_count: int = 4,
    seed: int = 42,
    prefer_heptamerous: bool = True,
    critic: Optional[HorrorCritic] = None,
    render_for_critic: bool = False,
) -> Tuple[List[EvolvedSpecimen], List[Dict[str, float]]]:
    """Run deterministic evolutionary search for diverse, horrifying alien bioforms."""
    rng = np.random.default_rng(seed)
    population = [
        BioformGenome.random(rng, prefer_heptamerous=prefer_heptamerous, bauplan=BAUPLANS[i % len(BAUPLANS)])
        for i in range(pop_size)
    ]

    archive: List[EvolvedSpecimen] = []
    history: List[Dict[str, float]] = []

    for gen in range(generations):
        evaluated = [
            evaluate_genome(
                g,
                lineage_id=f"gen{gen:02d}_ind{idx:02d}",
                generation=gen,
                seed=seed + gen * 100 + idx,
                prefer_heptamerous=prefer_heptamerous,
                critic=critic,
                render_for_critic=render_for_critic,
            )
            for idx, g in enumerate(population)
        ]
        archive.extend(evaluated)
        evaluated.sort(key=lambda s: s.fitness, reverse=True)

        best = evaluated[0]
        history.append(
            {
                "generation": float(gen),
                "best_fitness": best.fitness,
                "mean_fitness": float(np.mean([s.fitness for s in evaluated])),
                "best_arachnid_index": best.report.arachnid_index,
                "best_heptamerous": best.report.heptamerous_score,
            }
        )

        if gen == generations - 1:
            break

        parents = _select_diverse_elites(evaluated, top_k=max(elite_count, 2), min_dist=0.45)
        next_pop: List[BioformGenome] = [p.genome for p in parents[:elite_count]]

        while len(next_pop) < pop_size:
            if rng.random() < 0.15:
                next_pop.append(BioformGenome.random(rng, prefer_heptamerous=prefer_heptamerous))
            else:
                pa = evaluated[int(rng.integers(0, max(pop_size // 2, 2)))].genome
                pb = evaluated[int(rng.integers(0, max(pop_size // 2, 2)))].genome
                child = BioformGenome.crossover(pa, pb, rng).mutate(rng, rate=0.35, strength=0.22)
                next_pop.append(child)

        population = next_pop

    elites = _select_diverse_elites(archive, top_k=elite_count, min_dist=0.60)
    return elites, history


def save_evolved_elites(
    elites: List[EvolvedSpecimen],
    history: List[Dict[str, float]],
    out_dir: str | Path,
) -> List[Path]:
    """Write top evolved bioforms as standalone `.l` grammars plus a JSON summary log."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved_grammars: List[Path] = []

    manifest = {"history": history, "elites": []}
    for rank, spec in enumerate(elites, start=1):
        stem = f"evolved_{rank:02d}_{spec.lineage_id}"
        g_path = out / f"{stem}.l"
        g_path.write_text(spec.genome.to_lsystem(name=stem), encoding="utf-8")
        saved_grammars.append(g_path)
        manifest["elites"].append(
            {
                "rank": rank,
                "lineage_id": spec.lineage_id,
                "generation": spec.generation,
                "fitness": spec.fitness,
                "bauplan": spec.genome.bauplan,
                "grammar_file": str(g_path),
                "report": spec.report.to_dict(),
                "horror_score": spec.horror_score.to_dict() if spec.horror_score else None,
                "genome": spec.genome.to_dict(),
            }
        )

    (out / "evolution_log.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return saved_grammars


class EvolutionCampaign:
    """Persistent, resumable, contact-sheet-driven evolutionary breeding campaign.

    Workflow per generation:
    1. ``render_generation(gen)`` compiles all candidates, renders horror thumbnails,
       runs Tier-1 ``SilhouetteHorrorCritic``, saves metadata, and writes
       ``gen_XX_sheet.png``.
    2. A human or multimodal agent visually inspects ``gen_XX_sheet.png`` and calls
       ``apply_selection_and_breed(gen, SelectionDecision(...))`` to select the
       most horrifying parents, veto artifacts, and breed generation ``gen + 1``.
    """

    def __init__(
        self,
        campaign_dir: str | Path,
        pop_size: int = 12,
        seed: int = 2026,
        thumb_size: int = 192,
        critic: Optional[HorrorCritic] = None,
    ) -> None:
        self.dir = Path(campaign_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.pop_size = int(pop_size)
        self.seed = int(seed)
        self.thumb_size = int(thumb_size)
        self.critic = critic or SilhouetteHorrorCritic()

    def _gen_dir(self, gen: int) -> Path:
        d = self.dir / f"gen_{gen:02d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def initialize_gen0(self) -> List[BioformGenome]:
        rng = np.random.default_rng(self.seed)
        # Balanced initial seeding across all 4 alien baupläne
        pop = [
            BioformGenome.random(rng, prefer_heptamerous=True, bauplan=BAUPLANS[i % len(BAUPLANS)])
            for i in range(self.pop_size)
        ]
        self._save_population(0, pop)
        return pop

    def _save_population(self, gen: int, pop: List[BioformGenome]) -> None:
        gdir = self._gen_dir(gen)
        (gdir / "population.json").write_text(
            json.dumps([g.to_dict() for g in pop], indent=2),
            encoding="utf-8",
        )

    def load_population(self, gen: int) -> List[BioformGenome]:
        p_file = self._gen_dir(gen) / "population.json"
        if not p_file.exists():
            if gen == 0:
                return self.initialize_gen0()
            raise FileNotFoundError(f"Population for generation {gen} not found at {p_file}")
        raw = json.loads(p_file.read_text(encoding="utf-8"))
        return [BioformGenome.from_dict(item) for item in raw]

    def render_generation(self, gen: int) -> Tuple[Path, List[EvolvedSpecimen]]:
        """Compile, render thumbnails, Tier-1 score, and emit ``gen_XX_sheet.png``."""
        pop = self.load_population(gen)
        gdir = self._gen_dir(gen)
        specs: List[EvolvedSpecimen] = []
        sheet_items = []

        cam = CameraConfig(
            width=self.thumb_size,
            height=self.thumb_size,
            azimuth_deg=30.0,
            elevation_deg=24.0,
            max_steps=56,
            lighting_preset="predator_horror",
        )

        for idx, genome in enumerate(pop):
            lid = f"G{gen:02d}_{idx:02d}"
            l_text = genome.to_lsystem(name=lid)
            (gdir / f"{lid}.l").write_text(l_text, encoding="utf-8")

            scene = compile_genome_to_scene(genome, name=lid, seed=self.seed + gen * 100 + idx)
            report = analyze_bioform(scene)
            img = render_bioform(scene, camera=cam)
            h_score = self.critic.score(scene, image=img, report=report)

            spec = EvolvedSpecimen(
                lineage_id=lid,
                generation=gen,
                genome=genome,
                report=report,
                fitness=h_score.total,
                horror_score=h_score,
            )
            specs.append(spec)
            subtitle = f"{genome.bauplan[:8]} H={h_score.total:.2f} A={report.arachnid_index:.2f} {genome.turing_preset[:7]}"
            sheet_items.append((lid, img, subtitle))

        # Highlight top 4 Tier-1 candidates in the contact sheet header/border
        top_t1 = [s.lineage_id for s in sorted(specs, key=lambda x: x.fitness, reverse=True)[:4]]
        sheet_path = self.dir / f"gen_{gen:02d}_sheet.png"
        render_contact_sheet(
            sheet_items,
            sheet_path,
            cols=4,
            title=f"Generation {gen:02d} — {self.pop_size} Candidates (Tier-1 Top 4 highlighted)",
            highlight_ids=top_t1,
        )

        # Persist full generation telemetry
        (gdir / "metrics.json").write_text(
            json.dumps(
                [
                    {
                        "lineage_id": s.lineage_id,
                        "generation": s.generation,
                        "fitness": s.fitness,
                        "bauplan": s.genome.bauplan,
                        "turing_preset": s.genome.turing_preset,
                        "report": s.report.to_dict(),
                        "horror_score": s.horror_score.to_dict() if s.horror_score else None,
                    }
                    for s in specs
                ],
                indent=2,
            ),
            encoding="utf-8",
        )
        return sheet_path, specs

    def apply_selection_and_breed(
        self,
        gen: int,
        decision: SelectionDecision,
        mutation_rate: float = 0.36,
        mutation_strength: float = 0.22,
    ) -> List[BioformGenome]:
        """Record the visual critic's selection and breed generation ``gen + 1``."""
        pop = self.load_population(gen)
        id_to_genome = {f"G{gen:02d}_{idx:02d}": g for idx, g in enumerate(pop)}

        save_selection_decision(decision, self._gen_dir(gen) / "review.json")

        selected_genomes = [id_to_genome[sid] for sid in decision.selected_ids if sid in id_to_genome]
        if not selected_genomes:
            raise ValueError("SelectionDecision must name at least one valid lineage_id from this generation.")

        rng = np.random.default_rng(self.seed + (gen + 1) * 7919)
        next_pop: List[BioformGenome] = []

        # 1. Elitism: carry top 2 visually selected parents directly so horror quality never regresses
        for g in selected_genomes[: min(2, len(selected_genomes))]:
            next_pop.append(g)

        # 2. Mutated clones of all visually selected parents (fine-tuning terrifying traits)
        for g in selected_genomes:
            if len(next_pop) < self.pop_size:
                next_pop.append(g.mutate(rng, rate=mutation_rate * 0.85, strength=mutation_strength * 0.85))

        # 3. Cross-bred & mutated hybrids from selected parents + 1-2 fresh wildcard immigrants
        wildcards = 1 if self.pop_size >= 8 else 0
        while len(next_pop) < self.pop_size - wildcards:
            pa = selected_genomes[int(rng.integers(0, len(selected_genomes)))]
            pb = selected_genomes[int(rng.integers(0, len(selected_genomes)))]
            child = BioformGenome.crossover(pa, pb, rng).mutate(rng, rate=mutation_rate, strength=mutation_strength)
            next_pop.append(child)

        while len(next_pop) < self.pop_size:
            bp = BAUPLANS[int(rng.integers(0, len(BAUPLANS)))]
            next_pop.append(BioformGenome.random(rng, prefer_heptamerous=True, bauplan=bp))

        self._save_population(gen + 1, next_pop)
        return next_pop
