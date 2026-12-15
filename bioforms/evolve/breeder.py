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
from ..critic.contact_sheet import SelectionDecision, load_selection_decision, render_contact_sheet, save_selection_decision
from ..critic.silhouette import SilhouetteHorrorCritic
from ..critic.vlm import HybridCampaignCurator
from ..render.export import export_sdf_obj
from ..render.raymarch import CameraConfig, render_animation_mp4, render_bioform, save_png
from .genome import BAUPLANS, BioformGenome
from .polisher import PolishedMutant, StructuralGrammarPolisher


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
    backend: str = "auto",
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
                backend=backend,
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
    backend: str = "auto",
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
                backend=backend,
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
        backend: str = "auto",
    ) -> None:
        self.dir = Path(campaign_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.pop_size = int(pop_size)
        self.seed = int(seed)
        self.thumb_size = int(thumb_size)
        self.critic = critic or SilhouetteHorrorCritic()
        self.backend = backend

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
            backend=self.backend,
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

    def load_generation_specimens(self, gen: int) -> List[EvolvedSpecimen]:
        """Reconstruct ``EvolvedSpecimen`` objects from persisted ``population.json`` + ``metrics.json``."""
        pop = self.load_population(gen)
        m_file = self._gen_dir(gen) / "metrics.json"
        if not m_file.exists():
            raise FileNotFoundError(f"Metrics for generation {gen} not found at {m_file}")
        raw_metrics = json.loads(m_file.read_text(encoding="utf-8"))
        specs: List[EvolvedSpecimen] = []
        for idx, (genome, item) in enumerate(zip(pop, raw_metrics)):
            rep_d = item["report"]
            rep = MorphologyReport(**rep_d)
            hs_d = item.get("horror_score")
            hs = HorrorScore(**hs_d) if hs_d else None
            specs.append(
                EvolvedSpecimen(
                    lineage_id=item.get("lineage_id", f"G{gen:02d}_{idx:02d}"),
                    generation=int(item.get("generation", gen)),
                    genome=genome,
                    report=rep,
                    fitness=float(item["fitness"]),
                    horror_score=hs,
                )
            )
        return specs

    def resume_point(self, target_generations: int) -> Tuple[int, str]:
        """Inspect persisted checkpoints and return ``(next_gen, stage)`` where stage is ``'render'``, ``'curate'``, or ``'done'``."""
        for gen in range(target_generations):
            gdir = self.dir / f"gen_{gen:02d}"
            sheet = self.dir / f"gen_{gen:02d}_sheet.png"
            has_metrics = (gdir / "metrics.json").exists() and sheet.exists()
            has_review = (gdir / "review.json").exists()
            has_next_pop = (self.dir / f"gen_{gen + 1:02d}" / "population.json").exists()

            if not has_metrics:
                return gen, "render"
            if gen < target_generations - 1:
                if not (has_review and has_next_pop):
                    return gen, "curate"
            else:
                if not has_review:
                    return gen, "curate"
        return target_generations, "done"

    def _update_history(self, gen: int, specs: List[EvolvedSpecimen], decision: SelectionDecision) -> List[Dict[str, object]]:
        hist_path = self.dir / "evolution_history.json"
        history: List[Dict[str, object]] = []
        if hist_path.exists():
            try:
                history = json.loads(hist_path.read_text(encoding="utf-8"))
            except Exception:
                history = []
        history = [h for h in history if int(h.get("generation", -1)) != gen]
        best = max(specs, key=lambda s: s.fitness)
        history.append(
            {
                "generation": gen,
                "best_id": best.lineage_id,
                "best_horror": round(best.fitness, 4),
                "mean_horror": round(float(np.mean([s.fitness for s in specs])), 4),
                "best_arachnid": round(float(max(s.report.arachnid_index for s in specs)), 4),
                "selected_ids": list(decision.selected_ids),
                "vetoed_ids": list(decision.vetoed_ids),
                "reviewer": decision.reviewer,
                "rationale": decision.rationale,
            }
        )
        history.sort(key=lambda h: int(h["generation"]))
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        return history

    def polish_champions(
        self,
        specs: List[EvolvedSpecimen],
        polisher: StructuralGrammarPolisher,
        top_k: int = 2,
        attempts: int = 2,
        gen_tag: str = "final",
        keep_only_improved: bool = True,
    ) -> List[PolishedMutant]:
        """Run the local LLM Champion Structural Polisher on the top diverse elites."""
        elites = _select_diverse_elites(specs, top_k=top_k, min_dist=0.45)
        mutants_dir = self.dir / "mutants"
        all_accepted: List[PolishedMutant] = []
        cam = CameraConfig(
            width=self.thumb_size,
            height=self.thumb_size,
            azimuth_deg=30.0,
            elevation_deg=24.0,
            max_steps=56,
            lighting_preset="predator_horror",
            backend=self.backend,
        )

        for idx, spec in enumerate(elites):
            g_file = self._gen_dir(spec.generation) / f"{spec.lineage_id}.l"
            parent_grammar = g_file.read_text(encoding="utf-8") if g_file.exists() else spec.genome.to_lsystem(name=spec.lineage_id)
            scene = compile_genome_to_scene(spec.genome, name=spec.lineage_id, seed=self.seed + spec.generation * 100 + idx)
            parent_img = render_bioform(scene, camera=cam)
            parent_score = spec.horror_score or self.critic.score(scene, image=parent_img, report=spec.report)

            accepted, _ = polisher.polish_champion(
                parent_id=f"{gen_tag}_{spec.lineage_id}",
                parent_grammar=parent_grammar,
                parent_report=spec.report,
                parent_score=parent_score,
                out_dir=mutants_dir,
                parent_image=parent_img,
                attempts=attempts,
                seed=self.seed + spec.generation * 313 + idx * 17,
                keep_only_improved=keep_only_improved,
            )
            all_accepted.extend(accepted)
        return all_accepted

    def run_campaign(
        self,
        generations: int = 8,
        curator: Optional[HybridCampaignCurator] = None,
        polisher: Optional[StructuralGrammarPolisher] = None,
        polish_every: int = 0,
        polish_top_k: int = 2,
        polish_attempts: int = 2,
        polish_final: bool = True,
        auto_resume: bool = True,
        on_generation_complete: Optional[object] = None,
    ) -> Dict[str, object]:
        """Execute (or resume) a full multi-generation campaign with checkpointing & optional structural polishing."""
        active_curator = curator or HybridCampaignCurator(mode="tier1")
        start_gen, start_stage = self.resume_point(generations) if auto_resume else (0, "render")

        all_mutants: List[PolishedMutant] = []
        last_specs: List[EvolvedSpecimen] = []

        # Collect previously finished generations into archive
        archive: List[EvolvedSpecimen] = []
        for prev_g in range(start_gen):
            if (self.dir / f"gen_{prev_g:02d}" / "metrics.json").exists():
                prev_specs = self.load_generation_specimens(prev_g)
                archive.extend(prev_specs)
                last_specs = prev_specs

        for gen in range(start_gen, generations):
            sheet_path = self.dir / f"gen_{gen:02d}_sheet.png"
            if gen == start_gen and start_stage == "curate" and (self._gen_dir(gen) / "metrics.json").exists() and sheet_path.exists():
                specs = self.load_generation_specimens(gen)
            else:
                sheet_path, specs = self.render_generation(gen)

            decision = active_curator.select(gen, sheet_path, specs)
            if gen < generations - 1:
                self.apply_selection_and_breed(gen, decision)
            else:
                save_selection_decision(decision, self._gen_dir(gen) / "review.json")

            self._update_history(gen, specs, decision)
            archive.extend(specs)
            last_specs = specs

            if polisher is not None and polish_every > 0 and (gen + 1) % polish_every == 0 and gen < generations - 1:
                muts = self.polish_champions(
                    specs,
                    polisher=polisher,
                    top_k=polish_top_k,
                    attempts=polish_attempts,
                    gen_tag=f"gen{gen:02d}",
                )
                all_mutants.extend(muts)

            if callable(on_generation_complete):
                on_generation_complete(gen, sheet_path, specs, decision)

        if polisher is not None and polish_final and last_specs:
            muts = self.polish_champions(
                last_specs,
                polisher=polisher,
                top_k=polish_top_k,
                attempts=polish_attempts,
                gen_tag="final",
            )
            all_mutants.extend(muts)

        hist_path = self.dir / "evolution_history.json"
        history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []
        return {
            "campaign_dir": str(self.dir),
            "generations_completed": generations,
            "resumed_from_gen": start_gen,
            "history": history,
            "archive_count": len(archive),
            "accepted_mutants": [m.to_dict() for m in all_mutants],
        }

    def export_bestiary(
        self,
        out_dir: str | Path,
        top_k: int = 6,
        hero_size: int = 512,
        portrait_size: int = 384,
        mesh_resolution: int = 72,
        animate_top: int = 0,
        anim_frames: int = 30,
    ) -> Path:
        """Export the top diverse campaign champions (+ accepted structural mutants) as a full Bestiary."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Load all generations present on disk
        archive: List[EvolvedSpecimen] = []
        for gdir in sorted(self.dir.glob("gen_*")):
            if not (gdir / "metrics.json").exists():
                continue
            try:
                gen_num = int(gdir.name.split("_")[1])
                archive.extend(self.load_generation_specimens(gen_num))
            except Exception:
                continue

        if not archive:
            raise ValueError(f"No completed generations found in {self.dir}")

        champions = _select_diverse_elites(archive, top_k=top_k, min_dist=0.50)

        entries: List[Dict[str, object]] = []
        md_lines = [
            "# Bioforms Evolutionary Bestiary",
            "",
            f"Exported from `{self.dir.name}` ({len(archive)} total evaluated organisms).",
            "",
            "| # | ID | Bauplan | Turing | Horror | Arachnid | Hept 7× | Mesh |",
            "| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |",
        ]

        hero_cam = CameraConfig(
            width=hero_size,
            height=hero_size,
            azimuth_deg=30.0,
            elevation_deg=24.0,
            lighting_preset="predator_horror",
            camera_preset="stance",
            backend=self.backend,
        )
        portrait_cam = CameraConfig(
            width=portrait_size,
            height=portrait_size,
            lighting_preset="predator_horror",
            camera_preset="portrait",
            backend=self.backend,
        )

        for rank, spec in enumerate(champions, start=1):
            stem = f"{rank:02d}_{spec.lineage_id}_{spec.genome.bauplan}"
            g_text = spec.genome.to_lsystem(name=stem)
            g_path = out / f"{stem}.l"
            g_path.write_text(g_text, encoding="utf-8")

            scene = compile_genome_to_scene(spec.genome, name=stem, seed=self.seed + spec.generation * 100 + rank)
            hero_img = render_bioform(scene, camera=hero_cam)
            port_img = render_bioform(scene, camera=portrait_cam)
            hero_path = save_png(hero_img, out / f"{stem}_hero.png")
            port_path = save_png(port_img, out / f"{stem}_portrait.png")

            scene.ground_to_y0()
            obj_path = out / f"{stem}.obj"
            nv, nf = export_sdf_obj(scene, obj_path, resolution=mesh_resolution)
            json_path = out / f"{stem}.json"
            scene.save_json(json_path)

            anim_path_str = ""
            if rank <= animate_top:
                anim_mode = "skitter" if spec.genome.bauplan == "stalker" else "metachronal"
                anim_cam = CameraConfig(
                    width=320,
                    height=320,
                    azimuth_deg=28.0,
                    elevation_deg=24.0,
                    lighting_preset="predator_horror",
                    backend=self.backend,
                )
                anim_path = render_animation_mp4(
                    scene,
                    out_path=out / f"{stem}_{anim_mode}.mp4",
                    frames=anim_frames,
                    fps=15,
                    mode=anim_mode,
                    turntable_deg=45.0,
                    camera=anim_cam,
                )
                anim_path_str = str(anim_path.name)

            entries.append(
                {
                    "rank": rank,
                    "lineage_id": spec.lineage_id,
                    "generation": spec.generation,
                    "bauplan": spec.genome.bauplan,
                    "turing_preset": spec.genome.turing_preset,
                    "horror": round(spec.fitness, 4),
                    "arachnid": round(spec.report.arachnid_index, 4),
                    "heptamerous": round(spec.report.heptamerous_score, 4),
                    "grammar": g_path.name,
                    "hero_png": hero_path.name,
                    "portrait_png": port_path.name,
                    "obj": obj_path.name,
                    "scene_json": json_path.name,
                    "vertices": nv,
                    "faces": nf,
                    "animation": anim_path_str or None,
                }
            )
            md_lines.append(
                f"| {rank} | `{stem}` | {spec.genome.bauplan} | `{spec.genome.turing_preset}` | "
                f"**`{spec.fitness:.3f}`** | `{spec.report.arachnid_index:.2f}` | "
                f"`{spec.report.heptamerous_score:.2f}` | `{nv}v / {nf}f` |"
            )

        # Include any accepted structural LLM mutants in the manifest & BESTIARY.md
        polish_log = self.dir / "mutants" / "polish_log.json"
        accepted_mutants = []
        if polish_log.exists():
            try:
                accepted_mutants = [
                    e for e in json.loads(polish_log.read_text(encoding="utf-8")) if e.get("status") == "accepted"
                ]
            except Exception:
                accepted_mutants = []
        if accepted_mutants:
            md_lines.extend(
                [
                    "",
                    "## Local LLM Structural Grammar Mutants",
                    "",
                    "| Mutant ID | Parent | Parent Horror | Mutant Horror | Notes |",
                    "| :--- | :--- | :---: | :---: | :--- |",
                ]
            )
            for m in accepted_mutants:
                md_lines.append(
                    f"| `{m['mutant_id']}` | `{m['parent_id']}` | `{m['parent_fitness']:.3f}` | "
                    f"**`{m['mutant_fitness']:.3f}`** | {m.get('mutation_notes', '')} |"
                )

        (out / "bestiary_manifest.json").write_text(
            json.dumps({"champions": entries, "structural_mutants": accepted_mutants}, indent=2),
            encoding="utf-8",
        )
        bestiary_md = out / "BESTIARY.md"
        bestiary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        return bestiary_md
