# Bioforms — Exotic L-System & Heptamorphoid Morphology Engine

A dedicated, deterministic Python engine for generating **exotic bioforms**—from plausible extinct flora (*Lepidodendron*) to **7-fold alien heptamorphoids** and articulated exoskeletal organisms engineered to trigger the human **Arachnid reaction**.

Split cleanly from `cosmic_engine` so alien morphology development can move rapidly while exporting a versioned `BioformScene` JSON + watertight OBJ/PLY interchange format ready for later cinematic integration back into `cosmic_engine`.

## Architecture

- **`bioforms.lsystem`** — Parametric, stochastic, conditional, and **branch-aware context-sensitive** (ABOP §1.6.3) L-system parser and rewriter with seeded deterministic RNG, nested expression evaluation, and an extended exotic-anatomy 3D turtle.
- **`bioforms.biosim`** — Closed-loop environmental tropism (gravitropism, phototropism, and **substrate-grasping attraction** so splayed appendages plant onto surfaces) and Pipe Model branch/limb thickening that directly drives exported geometry.
- **`bioforms.anatomy`** — Compositional 3D SDF skinning (tapered capsules, bulbous joint condyles, carapace ellipsoids, spines/setae, clustered obsidian ocelli, smooth-min chitinous blending), Marching Cubes watertight mesh extraction, **7-limb metachronal & skitter kinematics**, and an **Arachnid / Uncanny morphological metrics** analyzer.
- **`bioforms.render`** — Deterministic 3D SDF raymarcher (iridescent wet chitin, soft shadows, AO, obsidian ocelli reflections, ground contact shadows, ACES filmic tone mapping; optional Taichi acceleration), turntable/kinematic MP4 renderer, and OBJ/PLY/JSON exporters.

## Extended L-System Anatomy Symbols

In addition to standard ABOP 3D turtle commands (`F`, `f`, `+`, `-`, `&`, `^`, `/`, `\`, `|`, `$`, `[`, `]`, `!`, `{`, `.`, `}`), `bioforms` supports explicit anatomical & heptamorphoid primitives:

| Symbol | Meaning |
| :--- | :--- |
| `@C(len, r0, r1)` | Draw a tapered chitinous segment from radius `r0` to `r1` |
| `@J(r)` | Place a swollen articulated joint condyle at current position |
| `@O(rx, ry, rz)` | Place an oriented carapace / cephalothorax / abdomen ellipsoid |
| `@P(n, w, step, arch)` | Emit `n` overlapping shingled thoracic/abdominal armor tergite plates |
| `@H(len, r, curve)` | Emit a curved serrated hooked mandible, fang, or tarsal sickle claw |
| `@S(n, len, angle)` | Emit a whorl of `n` sensory spines / setae around the heading axis |
| `@E(n, r, spread)` | Place a cluster of `n` obsidian ocelli (eyes) on the current surface |
| `@M(mat_id)` | Switch material (`0=chitin`, `1=carapace`, `2=membrane`, `3=ocellus`, `4=claw`, `5=biolum`) |
| `@K(phase, amp, axis)` | Tag downstream articulated limb with kinematic oscillation (`axis`: `0=pitch, 1=yaw, 2=roll`) |

## Quick Start

```bash
# List bundled bioform grammars
python3 -m bioforms list

# Inspect morphology & Arachnid-reaction metrics
python3 -m bioforms inspect grammars/heptamorphoid_stalker.l --iter 3

# Render a crisp SDF still image (with optional 3D Gray-Scott Turing dermis override)
python3 -m bioforms render grammars/heptamorphoid_reaper.l --turing trypo_pores --out renders/reaper.png

# Render a kinematic skitter / metachronal animation (MP4)
python3 -m bioforms animate grammars/heptamorphoid_reaper.l --mode skitter --frames 36 --out renders/reaper_skitter.mp4

# Evolutionarily breed diverse, high-Arachnid-Index alien bioform grammars
python3 -m bioforms evolve --generations 10 --pop 18 --top 3 --render-top --out-dir evolved/

# Export watertight Marching Cubes OBJ + Cosmic Engine JSON interchange
python3 -m bioforms export grammars/heptamorphoid_stalker.l --iter 3 --out renders/stalker.obj --scene-json renders/stalker.json

# Run test suite
pytest -q
```
