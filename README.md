# Bioforms — Exotic L-System & Heptamorphoid Morphology Engine

A dedicated, deterministic Python engine for generating **exotic bioforms**—from plausible extinct flora (*Lepidodendron*) to **7-fold alien heptamorphoids** and articulated exoskeletal organisms engineered to trigger the human **Arachnid reaction**.

Split cleanly from `cosmic_engine` so alien morphology development can move rapidly while exporting a versioned `BioformScene` JSON + watertight OBJ/PLY interchange format ready for later cinematic integration back into `cosmic_engine`.

## Architecture

- **`bioforms.lsystem`** — Parametric, stochastic, conditional, and **branch-aware context-sensitive** (ABOP §1.6.3) L-system parser and rewriter with seeded deterministic RNG, nested expression evaluation, and an extended exotic-anatomy 3D turtle.
- **`bioforms.biosim`** — Closed-loop environmental tropism (gravitropism, phototropism, substrate-grasping attraction), Pipe Model branch/limb thickening, and **substrate-contact foot-planting IK** (`plant_feet_to_substrate`) with anti-flagpole posture correction that keeps joint condyles, spines, and webbed membranes locked to their parent capsules.
- **`bioforms.anatomy`** — Compositional 3D SDF skinning (tapered capsules, bulbous joint condyles, carapace ellipsoids, shingled armor plates, serrated hooked mandibles, spines/setae, clustered obsidian ocelli, **negative-SDF trypophobic dermal pores**, and **translucent joint webbing membranes**), **3D Gray-Scott reaction-diffusion (Turing) dermis** volumes, Marching Cubes watertight mesh extraction, **7-limb metachronal, skitter, and breathing kinematics**, and an **Arachnid / Uncanny morphological metrics** analyzer.
- **`bioforms.beastmaker`** — Planetary exobiology & BeastMaker morphology engine: parses planetary UWP (`Size`, `Atmosphere`, `Hydrographics`) for gravity/atmosphere/terrain modifiers, rolls ecological niches, locomotion, `A-B-CD-EF-G` body structure (Asymmetrical/Bilateral/Trilateral/Radial symmetry, headed or headless torso-brain layouts, limb groups `A/L/M/W/F/N`, tails/proboscis/antennae), skeleton/skin/fluids/armor/manipulators/weapons, size/profile/density biomechanics, 6-entry terrain **Beast Encounter Tables**, and compiles any generated beast directly into an editable 3D `.l` L-system + `BioformScene`.
- **`bioforms.critic`** — **Three-tier Horror Critic** for automated and hybrid-visual evolutionary selection (zero paid APIs):
  - *Tier 1 (`SilhouetteHorrorCritic`)* — Fast deterministic CPU perceptual/silhouette & 3D posture scorer (isoperimetric spikiness, negative-space leg splay, chiral asymmetry, grounded foot contact, anti-flagpole penalty, dermal pores, and joint webbing).
  - *Tier 2 (`contact_sheet`)* — Labeled multi-specimen contact-sheet rendering and structured `SelectionDecision` persistence for human or local VLM curation.
  - *Tier 3 & Hybrid (`VLMHorrorCritic`, `HybridHorrorCritic`, `HybridCampaignCurator`)* — Local HuggingFace VLM critic (`Qwen/Qwen2.5-VL-7B-Instruct` in 4-bit NF4 by default on CUDA, fitting free Colab T4 16 GB VRAM) with deterministic greedy decoding, Tier-1 fallback, and hybrid Tier-1 + contact-sheet curation.
- **`bioforms.evolve`** — **Multi-bauplan parametric genome** (`BioformGenome`) spanning 4 cross-breedable alien body plans (`stalker`, `scolopendra`, `ocellar_crown`, `weaver`) that compile directly to editable `.l` L-system grammars, a diversity-preserving evolutionary breeder (`evolve_bioforms`), a checkpointed auto-resumable `EvolutionCampaign` with Bestiary exporter, and a **Local LLM Champion Structural Grammar Polisher** (`StructuralGrammarPolisher`) that reuses the loaded local VLM to propose sandbox-validated structural `.l` mutations.
- **`bioforms.render`** — Deterministic 3D SDF raymarcher with **PyTorch CUDA (`backend="auto"|"torch"`) + Numba/NumPy CPU (`backend="numpy"`)** backends (iridescent wet chitin, 3D Turing pigmentation and dermal bump perturbation, `predator_horror` & `clinical` lighting presets, `stance` / `portrait` / `top_silhouette` camera presets, soft shadows, AO, obsidian ocelli reflections, ground contact shadows, ACES filmic tone mapping), PyAV MP4 kinematic animation encoder, and watertight OBJ/PLY + `BioformScene` JSON exporters.

## Extended L-System Anatomy Symbols

In addition to standard ABOP 3D turtle commands (`F`, `f`, `+`, `-`, `&`, `^`, `/`, `\`, `|`, `$`, `[`, `]`, `!`, `{`, `.`, `}`), `bioforms` supports explicit anatomical & heptamorphoid primitives:

| Symbol | Meaning |
| :--- | :--- |
| `@C(len, r0, r1)` | Draw a tapered chitinous capsule segment from radius `r0` to `r1` |
| `@J(r)` | Place a swollen articulated joint condyle at the current position |
| `@O(rx, ry, rz)` | Place an oriented carapace / cephalothorax / abdomen ellipsoid |
| `@P(n, w, step, arch)` | Emit `n` overlapping shingled thoracic/abdominal armor tergite plates |
| `@H(len, r, curve)` | Emit a curved serrated hooked mandible, fang, or tarsal sickle claw |
| `@S(n, len, angle[, r])` | Emit a radial whorl of `n` sharp sensory spines / setae around the heading axis |
| `@E(n, r, spread)` | Place an eerie cluster of `n` glossy obsidian ocelli (eyes) |
| `@T(n, r, spread)` | Carve a golden-angle cluster of `n` negative-SDF trypophobic dermal pores into the carapace |
| `@W(span, thickness)` | Stretch a translucent fleshy web/tendon membrane across the current articulated joint |
| `@M(mat_id)` | Switch material (`0=chitin`, `1=carapace`, `2=membrane`, `3=ocellus`, `4=claw`, `5=biolum`) |
| `@K(phase, amp, axis)` | Bind downstream articulated limb to kinematic oscillation (`axis`: `0=pitch, 1=yaw, 2=roll`) |
| `@G(group_id)` | Assign explicit limb group ID (for radial heptamorphoid symmetry & IK grounding) |

Key grammar `#define` directives supported by the turtle include `turing_preset`, `turing_seed`, `smooth_k`, `chitin_rib_freq`, `chitin_rib_amp`, `plant_feet` (`0`/`1`), `auto_webbing` (`0`/`1`), `web_thickness`, `use_pipe_model`, and tropism parameters (`gravity`, `phototropism`, `substrate_attraction`).

## 3D Gray-Scott Turing Dermis Presets

| Preset | Description |
| :--- | :--- |
| `labyrinth_carapace` | Corrugated labyrinthine brain-coral carapace grooves |
| `trypo_pores` | Clustered dermal pits and recessed sensory pores |
| `venom_warning` | High-contrast aposematic bands and mottled chitin veins |
| `leopard_chitin` | Spotted iridescent rosettes across dark exoskeleton |

## Bundled Grammars (`grammars/`)

- `heptamorphoid_stalker.l` — 7-fold chiral arachnid-reaction archetype
- `heptamorphoid_reaper.l` — Armored 7-fold chiral apex predator
- `heptamerous_weaver.l` — 7-fold arachnid-botanical canopy weaver with bifurcating spiny tarsi
- `chitin_scolopendra.l` — Sinuous segmented exoskeletal horror with paired hyper-acute legs
- `abyssal_ocellar_hydra.l` — Clustered-eye heptamerous predator with hooked curling tendrils
- `lepidodendron.l` — Extinct Carboniferous mega-flora (ABOP botanical continuity)

## Installation & Quick Start

```bash
pip install -e ".[dev]"

# List bundled bioform grammars
python3 -m bioforms list

# Inspect morphology & Arachnid-reaction metrics
python3 -m bioforms inspect grammars/heptamorphoid_stalker.l --iter 3

# Render a crisp SDF still image (with Turing dermis, lighting, and camera presets)
python3 -m bioforms render grammars/heptamorphoid_reaper.l \
  --turing trypo_pores --lighting predator_horror --camera stance \
  --out renders/reaper.png

# Render a close-up predator portrait
python3 -m bioforms render grammars/heptamorphoid_reaper.l \
  --camera portrait --out renders/reaper_portrait.png

# Render a kinematic skitter / metachronal / breathe animation (MP4)
python3 -m bioforms animate grammars/heptamorphoid_reaper.l \
  --mode skitter --frames 36 --out renders/reaper_skitter.mp4

# Evolutionarily breed diverse, high-Arachnid-Index alien bioform grammars across all 4 baupläne
python3 -m bioforms evolve --generations 10 --pop 18 --top 4 --critic silhouette --render-top --out-dir evolved/

# Run or auto-resume a checkpointed hybrid Tier-1 + local VLM campaign with LLM structural polishing & Bestiary export
python3 -m bioforms campaign \
  --out-dir evolved_campaign \
  --generations 8 --pop 12 --curator hybrid_vlm \
  --vlm-model Qwen/Qwen2.5-VL-7B-Instruct \
  --polish-every 4 --export-bestiary renders/bestiary --animate-top 3

# Export watertight Marching Cubes OBJ/PLY + Cosmic Engine BioformScene JSON interchange
python3 -m bioforms export grammars/heptamorphoid_stalker.l \
  --iter 3 --out renders/stalker.obj --scene-json renders/stalker.json

# Generate a planetary BeastMaker alien creature (UWP -> morphology -> 3D L-system -> SDF render)
python3 -m bioforms beast \
  --uwp A788899-C --world Regina --terrain Exotic --niche Carnivore \
  --symmetry Radial --limbs-per-group 7 --seed 42 \
  --grammar-out renders/regina_beast.l --out renders/regina_beast.png

# Generate a full 6-entry planetary terrain Beast Encounter Table + rendered contact sheet
python3 -m bioforms beast \
  --uwp A788899-C --world Regina --terrain Exotic \
  --encounter-table --out renders/regina_exotic_bet.png --json-out renders/regina_exotic_bet.json

# Run test suite
pytest -q
```

## Google Colab Studio (GPU + Local VLM, Zero API Cost)

Open [`notebooks/colab_bioforms_studio.ipynb`](notebooks/colab_bioforms_studio.ipynb) on Google Colab (T4 / L4 / A100 GPU) to run a fully local, zero-API-cost evolutionary studio with:
- Automatic PyTorch CUDA SDF raymarching (`backend="auto"`)
- Local `Qwen/Qwen2.5-VL-7B-Instruct` in 4-bit NF4 (`pip install -e ".[vlm]"`) powering both hybrid contact-sheet curation and champion structural `.l` grammar polishing from a single loaded model
- Google Drive per-generation checkpointing and automatic resume across disconnects
- End-to-end Bestiary export (hero & portrait PNGs, MP4 animations, watertight OBJ, and `BioformScene` JSON)
