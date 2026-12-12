"""Deterministic evolutionary breeder for high-Arachnid-Index alien heptamorphoids."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from ..lsystem import LSystemRewriter, parse_lsystem
from ..lsystem.turtle import BioformTurtle
from ..anatomy.metrics import MorphologyReport, analyze_bioform
from ..anatomy.primitives import BioformScene
from .genome import BioformGenome


@dataclass
class EvolvedSpecimen:
    lineage_id: str
    generation: int
    genome: BioformGenome
    report: MorphologyReport
    fitness: float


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
) -> EvolvedSpecimen:
    """Compile genome -> L-system -> 3D BioformScene and score its alien/arachnid fitness."""
    scene = compile_genome_to_scene(genome, name=lineage_id, seed=seed)
    report = analyze_bioform(scene)

    # Geometric sanity check: reward well-proportioned footprints, penalize collapsed or exploded forms
    bmin, bmax = scene.bounds()
    ext = bmax - bmin
    span = float(np.max(ext))
    sanity = 1.0 if 2.0 <= span <= 14.0 else max(0.2, 1.0 - abs(span - 7.0) * 0.08)

    # Chiral predatory richness: segmented plates + raptorial asymmetry + ocelli clusters + setae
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
    min_dist: float = 0.48,
) -> List[EvolvedSpecimen]:
    """Greedily pick highest-fitness specimens while enforcing morphological diversity."""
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

    # Backfill if strict diversity threshold left fewer than top_k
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
) -> Tuple[List[EvolvedSpecimen], List[Dict[str, float]]]:
    """Run deterministic evolutionary search for diverse, high-Arachnid-Index alien bioforms."""
    rng = np.random.default_rng(seed)
    population = [BioformGenome.random(rng, prefer_heptamerous=prefer_heptamerous) for _ in range(pop_size)]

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

        # Breed next generation: preserve diverse elites + crossover/mutate tournament winners
        parents = _select_diverse_elites(evaluated, top_k=max(elite_count, 2), min_dist=0.35)
        next_pop: List[BioformGenome] = [p.genome for p in parents[:elite_count]]

        while len(next_pop) < pop_size:
            if rng.random() < 0.15:
                # Fresh immigrant prevents premature convergence
                next_pop.append(BioformGenome.random(rng, prefer_heptamerous=prefer_heptamerous))
            else:
                pa = evaluated[int(rng.integers(0, max(pop_size // 2, 2)))].genome
                pb = evaluated[int(rng.integers(0, max(pop_size // 2, 2)))].genome
                child = BioformGenome.crossover(pa, pb, rng).mutate(rng, rate=0.35, strength=0.22)
                next_pop.append(child)

        population = next_pop

    elites = _select_diverse_elites(archive, top_k=elite_count, min_dist=0.52)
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
                "grammar_file": str(g_path),
                "report": spec.report.to_dict(),
                "genome": spec.genome.to_dict(),
            }
        )

    (out / "evolution_log.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return saved_grammars
