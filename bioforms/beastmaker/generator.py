"""Procedural planetary exobiology & BeastMaker morphology generator.

Generates deterministic, world-adapted alien creatures from planetary parameters
(UWP size, atmosphere, hydrographics, terrain) using Flux dice (``1D6 - 1D6``),
covering ecological niche, locomotion, ``A-B-CD-EF-G`` body structure, symmetry,
skeleton/skin/fluids/armor/manipulators/weapons, size/profile/density biomechanics,
and 6-entry planetary Beast Encounter Tables.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Ehex / UWP World Environment
# ---------------------------------------------------------------------------

_EHEX_DIGITS = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"


def parse_ehex(ch: str) -> int:
    s = ch.strip().upper()
    if not s:
        return 0
    idx = _EHEX_DIGITS.find(s[0])
    if idx < 0:
        raise ValueError(f"Invalid ehex character: {ch!r}")
    return idx


@dataclass
class WorldEnvironment:
    """Planetary environment driving evolutionary gravity, atmosphere, and terrain DMs."""

    world_name: str = "Unnamed World"
    uwp: str = "A788899-C"
    size: int = 7          # 0..A+ (planetary diameter / gravity proxy)
    atmosphere: int = 8    # 0..F
    hydrographics: int = 8  # 0..A

    @classmethod
    def from_uwp(cls, uwp: str, world_name: str = "Unnamed World") -> "WorldEnvironment":
        """Parse a standard planetary UWP string such as ``A788899-C`` or ``X432000-0``."""
        clean = uwp.strip().upper().replace("-", "")
        if len(clean) < 4:
            raise ValueError(f"UWP must contain at least Starport+Size+Atm+Hyd (got {uwp!r})")
        return cls(
            world_name=world_name,
            uwp=uwp.strip().upper(),
            size=parse_ehex(clean[1]),
            atmosphere=parse_ehex(clean[2]),
            hydrographics=parse_ehex(clean[3]),
        )

    @property
    def gravity_dm(self) -> int:
        """Gravity modifier: low-G worlds enlarge creatures (+DM to Size, -DM to Strength); high-G shrinks them."""
        if self.size <= 3:
            return 2
        if self.size <= 5:
            return 1
        if self.size <= 8:
            return 0
        if self.size <= 9:
            return -1
        return -2

    @property
    def atmosphere_dm(self) -> int:
        """Atmosphere density modifier affecting size/flight adaptation."""
        if self.atmosphere <= 3:
            return -1
        if self.atmosphere <= 7:
            return 0
        if self.atmosphere <= 9:
            return 1
        return 0

    @property
    def terrain_dm(self) -> int:
        """Cumulative terrain Flux DM from world atmosphere, size, and hydrographics."""
        dm = 0
        if self.atmosphere >= 8:
            dm -= 2
        if self.size <= 5:
            dm -= 1
        if self.hydrographics >= 6:
            dm += 1
        if self.hydrographics >= 9:
            dm += 1
        return dm

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["gravity_dm"] = self.gravity_dm
        d["atmosphere_dm"] = self.atmosphere_dm
        d["terrain_dm"] = self.terrain_dm
        return d


# ---------------------------------------------------------------------------
# Morphological Rule Tables (Flux -5..+5 / -6..+6 and 1D6)
# ---------------------------------------------------------------------------

NATIVE_TERRAINS: Dict[int, str] = {
    -5: "Mountain",
    -4: "Desert",
    -3: "Exotic",
    -2: "Rough Wood",
    -1: "Rough",
    0: "Clear",
    1: "Forest",
    2: "Wetland",
    3: "Wetland Wood",
    4: "Ocean",
    5: "Ocean Depth",
}

TERRAIN_TO_FLUX: Dict[str, int] = {v.lower(): k for k, v in NATIVE_TERRAINS.items()}

# Terrain Flux -> 6 locomotion entries for 1D6 (index 0..5)
TERRAIN_LOCOMOTION: Dict[int, Tuple[str, str, str, str, str, str]] = {
    -5: ("Walker", "Walker", "Walker", "Walker", "Flyer", "Static"),
    -4: ("Walker", "Walker", "Walker", "Walker", "Flyer", "Static"),
    -3: ("Aquatic", "Walker", "Walker", "Walker", "Flyer", "Flyphib"),
    -2: ("Aquatic", "Walker", "Walker", "Walker", "Flyer", "Static"),
    -1: ("Amphibian", "Walker", "Walker", "Walker", "Flyer", "Static"),
    0: ("Walker", "Walker", "Walker", "Walker", "Walker", "Flyer"),
    1: ("Walker", "Walker", "Walker", "Walker", "Flyer", "Static"),
    2: ("Amphibian", "Aquatic", "Walker", "Walker", "Triphibian", "Flyphib"),
    3: ("Amphibian", "Walker", "Walker", "Walker", "Triphibian", "Flyphib"),
    4: ("Flyphib", "Swimmer", "Swimmer", "Swimmer", "Aquatic", "Diver"),
    5: ("Aquatic", "Diver", "Diver", "Diver", "Drifter", "Drifter"),
}

LOCOMOTION_CAPABILITIES: Dict[str, Dict[str, Any]] = {
    "Walker": {"walks": True, "dives": False, "swims": False, "flies": False, "breathes": "Atmosphere", "column": "walker"},
    "Amphibian": {"walks": True, "dives": False, "swims": True, "flies": False, "breathes": "Atmosphere + Water", "column": "aquatic_amphib"},
    "Triphibian": {"walks": True, "dives": False, "swims": True, "flies": True, "breathes": "Atmosphere", "column": "triphib_flyphib"},
    "Aquatic": {"walks": False, "dives": True, "swims": True, "flies": False, "breathes": "Atmosphere", "column": "aquatic_amphib"},
    "Diver": {"walks": False, "dives": True, "swims": False, "flies": False, "breathes": "Water", "column": "diver_swimmer"},
    "Flyer": {"walks": True, "dives": False, "swims": False, "flies": True, "breathes": "Atmosphere", "column": "flyer"},
    "Flyphib": {"walks": False, "dives": False, "swims": True, "flies": True, "breathes": "Atmosphere + Water", "column": "triphib_flyphib"},
    "Swimmer": {"walks": False, "dives": False, "swims": True, "flies": False, "breathes": "Atmosphere", "column": "diver_swimmer"},
    "Static": {"walks": False, "dives": False, "swims": False, "flies": False, "breathes": "Atmosphere", "column": "walker"},
    "Drifter": {"walks": False, "dives": False, "swims": False, "flies": False, "breathes": "Water", "column": "diver_swimmer"},
}

NICHE_BY_FLUX: Dict[int, str] = {
    -6: "Producer",
    -5: "Producer",
    -4: "Herbivore",
    -3: "Herbivore",
    -2: "Omnivore",
    -1: "Omnivore",
    0: "Omnivore",
    1: "Omnivore",
    2: "Omnivore",
    3: "Carnivore",
    4: "Carnivore",
    5: "Scavenger",
    6: "Scavenger",
}

SUBNICHES_BY_NICHE: Dict[str, Tuple[str, str, str, str, str, str]] = {
    "Producer": ("Collector", "Collector", "Collector", "Basker", "Basker", "Basker"),
    "Herbivore": ("Filter", "Grazer", "Grazer", "Grazer", "Intermittent", "Intermittent"),
    "Omnivore": ("Hunter", "Hunter", "HG Hybrid", "Gatherer", "Gatherer", "Eater"),
    "Carnivore": ("Trapper", "Siren", "Chaser", "Pouncer", "Pouncer", "Killer"),
    "Scavenger": ("Intimidator", "Intimidator", "Hijacker", "Carrion-Eater", "Carrion-Eater", "Reducer"),
}

# Base Attack (A) and Flee (F) reaction thresholds by subniche
SUBNICHE_REACTIONS: Dict[str, Tuple[str, str]] = {
    "Collector": ("No", "No"),
    "Basker": ("No", "No"),
    "Filter": ("P", "12"),
    "Grazer": ("10", "10"),
    "Intermittent": ("11", "11"),
    "Hunter": ("14", "10"),
    "HG Hybrid": ("12", "11"),
    "Gatherer": ("11", "12"),
    "Eater": ("14", "10"),
    "Trapper": ("S", "12"),
    "Siren": ("S", "12"),
    "Chaser": ("10", "10"),
    "Pouncer": ("S", "S+"),
    "Killer": ("14", "9"),
    "Intimidator": ("12", "11"),
    "Hijacker": ("13", "11"),
    "Carrion-Eater": ("12", "12"),
    "Reducer": ("12", "12"),
}

QUANTITY_TABLE: Dict[int, Tuple[str, str]] = {
    1: ("Lone", "1"),
    2: ("Pair", "2"),
    3: ("Triplet", "3"),
    4: ("Some", "2D"),
    5: ("Several", "1D+2"),
    6: ("Many", "DxD"),
}

# Size Flux (-5..+6) -> (code, descriptor, base_length_m)
SIZE_TABLE: Dict[int, Tuple[str, str, float]] = {
    -5: ("R", "Microscopic", 0.001),
    -4: ("T", "Miniscule", 0.002),
    -3: ("1", "Tiny", 0.007),
    -2: ("2", "Vsmall", 0.075),
    -1: ("3", "Small", 0.20),
    0: ("4", "Typical", 0.75),
    1: ("4", "Typical", 0.75),
    2: ("5", "Large", 1.50),
    3: ("6", "Vlarge", 7.50),
    4: ("7", "Gigantic", 75.0),
    5: ("8", "Colossal", 750.0),
    6: ("9", "Vcolossal", 7500.0),
}

SIZE_VARY_MULT: Dict[int, float] = {
    -5: 0.5,
    -4: 0.6,
    -3: 0.7,
    -2: 0.8,
    -1: 0.9,
    0: 1.0,
    1: 1.2,
    2: 1.4,
    3: 1.6,
    4: 1.8,
    5: 2.0,
}

# Speed (0..8) -> (speed_v, speed_c, kph)
SPEED_TABLE: Dict[int, Tuple[str, str, int]] = {
    0: ("Static", "Immobile", 0),
    1: ("Creep", "Walk", 5),
    2: ("Crawl", "Run", 10),
    3: ("Xslow", "Sprint", 20),
    4: ("Vslow", "Charge", 30),
    5: ("Slow", "Fast", 50),
    6: ("Standard", "Vfast", 100),
    7: ("Cruise", "Xfast", 300),
    8: ("Fast", "Hfast", 500),
}

STRENGTH_TABLE: Dict[int, str] = {
    0: "Feeble",
    1: "Weak",
    2: "Typical",
    3: "Typical",
    4: "Strong",
    5: "Vstrong",
    6: "Formidable",
    7: "Herculean",
}

# Weapons by Flux (-5..+6): (non_carnivore, carnivore)
WEAPON_TABLE: Dict[int, Tuple[str, str]] = {
    -5: ("Peds", "Claws"),
    -4: ("Peds", "Claws"),
    -3: ("Antlers", "Tusks"),
    -2: ("Horns", "Tusks"),
    -1: ("Horns", "Teeth"),
    0: ("Mouth", "Teeth"),
    1: ("Body", "Teeth"),
    2: ("Body", "Teeth"),
    3: ("Quills", "Teeth"),
    4: ("Spikes", "Sting"),
    5: ("Sting", "Sting"),
    6: ("Thag", "Sting"),
}

# Body Structure Chart A (Flux -5..+5)
SYMMETRY_TABLE: Dict[int, str] = {
    -5: "Asymmetrical",
    -4: "Asymmetrical",
    -3: "Asymmetrical",
    -2: "Bilateral",
    -1: "Bilateral",
    0: "Bilateral",
    1: "Bilateral",
    2: "Trilateral",
    3: "Trilateral",
    4: "Radial",
    5: "Radial",
}

HEAD_TORSO_TABLE: Dict[int, Tuple[str, str]] = {
    -5: ("HS", "TB"),
    -4: ("HS", "TB"),
    -3: ("HS", "TB"),
    -2: ("HBS", "T"),
    -1: ("HBS", "T"),
    0: ("HBS", "T"),
    1: ("HBS", "T"),
    2: ("HBS", "T"),
    3: ("N", "TBS"),
    4: ("N", "TBS"),
    5: ("N", "TBS"),
}

# Limb groups (front_code, rear_code) per locomotion column for Flux -5..+5
LIMB_GROUPS_TABLE: Dict[str, Dict[int, Tuple[str, str]]] = {
    "flyer": {
        -5: ("WW", "WW"),
        -4: ("WW", "WM"),
        -3: ("WA", "WL"),
        -2: ("WA", "WN"),
        -1: ("WL", "WN"),
        0: ("WL", "LN"),
        1: ("WL", "LN"),
        2: ("WN", "LN"),
        3: ("AN", "LM"),
        4: ("AN", "MM"),
        5: ("AA", "NN"),
    },
    "walker": {
        -5: ("AA", "LL"),
        -4: ("AA", "LL"),
        -3: ("AN", "LN"),
        -2: ("AN", "LN"),
        -1: ("LL", "LN"),
        0: ("LL", "LN"),
        1: ("LL", "LN"),
        2: ("LN", "LN"),
        3: ("AL", "LM"),
        4: ("AL", "MM"),
        5: ("AN", "NN"),
    },
    "aquatic_amphib": {
        -5: ("AA", "FF"),
        -4: ("AA", "LF"),
        -3: ("AF", "LL"),
        -2: ("AF", "LN"),
        -1: ("AL", "FN"),
        0: ("AL", "FN"),
        1: ("AL", "LN"),
        2: ("AW", "WL"),
        3: ("AF", "WF"),
        4: ("AF", "FM"),
        5: ("AN", "MM"),
    },
    "diver_swimmer": {
        -5: ("AA", "FF"),
        -4: ("AA", "LF"),
        -3: ("AF", "LL"),
        -2: ("AF", "LN"),
        -1: ("AL", "FN"),
        0: ("AL", "FN"),
        1: ("AL", "LN"),
        2: ("FF", "FF"),
        3: ("AF", "FF"),
        4: ("AF", "FM"),
        5: ("AN", "MM"),
    },
    "triphib_flyphib": {
        -5: ("FF", "FF"),
        -4: ("WW", "FM"),
        -3: ("WA", "FL"),
        -2: ("WA", "FN"),
        -1: ("WL", "FF"),
        0: ("WL", "FN"),
        1: ("WL", "FN"),
        2: ("WN", "FN"),
        3: ("FN", "FN"),
        4: ("FN", "FM"),
        5: ("FF", "NN"),
    },
}

TAIL_TABLE: Dict[int, str] = {
    -5: "P",  # Proboscis
    -4: "V",  # Vestigial Tail
    -3: "T",  # Tail
    -2: "T",  # Tail
    -1: "N",  # No Tail
    0: "N",
    1: "N",
    2: "N",
    3: "N",
    4: "M",   # Manipulator (prehensile tail)
    5: "A",   # Antennae
}

TAIL_NAMES: Dict[str, str] = {
    "P": "Proboscis",
    "V": "Vestigial Tail",
    "T": "Tail",
    "N": "None",
    "M": "Prehensile Tail",
    "A": "Antennae",
}

LIMB_CODE_NAMES: Dict[str, str] = {
    "A": "Arms",
    "F": "Flippers",
    "L": "Legs",
    "M": "Multiple Leg Groups",
    "N": "None",
    "W": "Wings",
}

# Body Features Chart B (Flux -6..+6)
SKELETON_TABLE: Dict[int, str] = {
    -6: "Fluid Interior Sacs",
    -5: "Fluid Interior Sacs",
    -4: "Fluid Interior Sacs",
    -3: "Cartilage Interior",
    -2: "Cartilage Interior",
    -1: "Bony Interior",
    0: "Bony Interior",
    1: "Bony Interior",
    2: "Exoskeleton",
    3: "Exoskeleton",
    4: "Segmented Shell",
    5: "Segmented Shell",
    6: "Segmented Shell",
}

FLUIDS_TABLE: Dict[int, str] = {
    -6: "Foam",
    -5: "Foam",
    -4: "Lymph",
    -3: "Hemolymph",
    -2: "Ichor",
    -1: "Blood",
    0: "Blood",
    1: "Blood",
    2: "Gore",
    3: "Slime",
    4: "Scum",
    5: "Humours",
    6: "Humours",
}

SKIN_TABLE: Dict[int, str] = {
    -6: "Feathery Pelt",
    -5: "Feathery Pelt",
    -4: "Furry Pelt",
    -3: "Hairy Pelt",
    -2: "Leather",
    -1: "Skin",
    0: "Skin",
    1: "Skin",
    2: "Fine Scales",
    3: "Scales",
    4: "Spines",
    5: "Plates",
    6: "Plates",
}

MANIPULATOR_TABLE: Dict[int, str] = {
    -6: "Tentacles",
    -5: "Tentacles",
    -4: "Tentacles",
    -3: "Grippers",
    -2: "Grippers",
    -1: "Hands",
    0: "Hands",
    1: "Paws",
    2: "Paws",
    3: "Graspers",
    4: "Graspers",
    5: "Sockets",
    6: "Sockets",
}

# Body Profile (Flux -5..+5) -> (name, divisor)
BODY_PROFILE_TABLE: Dict[int, Tuple[str, float]] = {
    -5: ("Sheet", 100.0),
    -4: ("Vflat", 20.0),
    -3: ("Flat", 12.0),
    -2: ("Vthin", 11.0),
    -1: ("Thin", 10.0),
    0: ("Typical", 9.0),
    1: ("Thick", 8.0),
    2: ("Fat", 7.0),
    3: ("Obese", 6.0),
    4: ("Globular", 1.4),
    5: ("Max", 1.0),
}

# Density (1D6) -> (name, kg_multiplier)
DENSITY_TABLE: Dict[int, Tuple[str, float]] = {
    1: ("Sac", 0.1),
    2: ("Hollow", 0.5),
    3: ("Light", 0.9),
    4: ("Standard", 1.0),
    5: ("Dense", 1.1),
    6: ("Vdense", 1.5),
}

TERRAIN_EVENTS: Dict[str, Tuple[str, ...]] = {
    "Mountain": ("Rockslide / Avalanche", "Sheer Chasm Detour", "High-Altitude Gale"),
    "Desert": ("Abrasive Sandstorm", "Sinking Dune Basin", "Thermal Mirage / Heat Wave"),
    "Exotic": ("Spore Fog Burst", "Bioluminescent Sinkhole", "Electrostatic Dust Squall"),
    "Rough Wood": ("Tanglewood Root Snare", "Wirebush Thicket", "Canopy Collapse"),
    "Rough": ("Broken Basalt Scree", "Flash Ravine Wash", "Seismic Tremor"),
    "Clear": ("Prairie Fire Front", "Sudden Squall / Tornado", "Stampede Crossing"),
    "Forest": ("Dense Fog Bank", "Tanglewood Floor", "Circling Canopy Flyers"),
    "Wetland": ("Flooded Mire / Deep Mud", "Methane Seep", "Sudden Rainstorm"),
    "Wetland Wood": ("Submerged Root Labyrinth", "Heavy Fog & Mud", "Sinking Bog"),
    "Ocean": ("Rogue Swell", "Sargasso Drift Mat", "Sudden Gale"),
    "Ocean Depth": ("Thermal Vent Plume", "Abyssal Current Shear", "Bioluminescent Bloom"),
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

def _clamp(val: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, val))


def _flux(rng: np.random.Generator) -> int:
    return int(rng.integers(1, 7)) - int(rng.integers(1, 7))


def _d6(rng: np.random.Generator) -> int:
    return int(rng.integers(1, 7))


@dataclass
class BodyStructure:
    """``A-B-CD-EF-G`` alien body architecture."""

    symmetry: str                  # Asymmetrical | Bilateral | Trilateral | Radial
    limbs_per_group: int           # 2 (Bilateral), 3 (Trilateral), 3..7 (Radial / Asymmetrical)
    head_code: str                 # HS | HBS | N
    torso_code: str                # T | TB | TBS
    front_limbs: str               # Two-char code e.g. LL, AL, WL, AA, AN
    rear_limbs: str                # Two-char code e.g. LN, LM, MM, NN, FN
    tail_code: str                 # P | V | T | N | M | A
    stance: str                    # horizontal | vertical

    @property
    def overview_code(self) -> str:
        return f"{self.head_code}-{self.torso_code}-{self.front_limbs}-{self.rear_limbs}-{self.tail_code}"

    @property
    def has_head(self) -> bool:
        return self.head_code != "N"

    @property
    def brain_in_head(self) -> bool:
        return "B" in self.head_code

    @property
    def has_front_limbs(self) -> bool:
        return any(c != "N" for c in self.front_limbs)

    @property
    def has_rear_limbs(self) -> bool:
        return any(c != "N" for c in self.rear_limbs)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["overview_code"] = self.overview_code
        d["tail_name"] = TAIL_NAMES.get(self.tail_code, self.tail_code)
        return d


@dataclass
class BodyFeatures:
    """Anatomical materials, skeletal support, natural weaponry, and manipulators."""

    skeleton: str
    fluids: str
    skin: str
    armor_value: int
    manipulators: str
    weapon: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BeastDimensions:
    """Physical scale, profile geometry, mass, and biomechanical output."""

    size_code: str
    size_descriptor: str
    length_m: float
    profile: str
    profile_divisor: float
    width_m: float
    depth_m: float
    volume_l: float
    density_name: str
    density_mult: float
    mass_kg: float
    steady_beastpower: float
    peak_beastpower: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BeastProfile:
    """Complete procedural alien beast specification generated from BeastMaker rules."""

    name: str
    seed: int
    world: WorldEnvironment
    terrain: str
    terrain_flux: int
    locomotion: str
    breathes: str
    niche: str
    subniche: str
    quantity_label: str
    quantity_count: int
    speed_level: int
    speed_v: str
    speed_c: str
    speed_kph: int
    strength_level: int
    strength_descriptor: str
    endurance_hours: int
    attack_reaction: str
    flee_reaction: str
    structure: BodyStructure
    features: BodyFeatures
    dimensions: BeastDimensions

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "seed": self.seed,
            "world": self.world.to_dict(),
            "terrain": self.terrain,
            "terrain_flux": self.terrain_flux,
            "locomotion": self.locomotion,
            "breathes": self.breathes,
            "niche": self.niche,
            "subniche": self.subniche,
            "quantity_label": self.quantity_label,
            "quantity_count": self.quantity_count,
            "speed_level": self.speed_level,
            "speed_v": self.speed_v,
            "speed_c": self.speed_c,
            "speed_kph": self.speed_kph,
            "strength_level": self.strength_level,
            "strength_descriptor": self.strength_descriptor,
            "endurance_hours": self.endurance_hours,
            "attack_reaction": self.attack_reaction,
            "flee_reaction": self.flee_reaction,
            "structure": self.structure.to_dict(),
            "features": self.features.to_dict(),
            "dimensions": self.dimensions.to_dict(),
        }

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    def summary(self) -> str:
        s = self.structure
        f = self.features
        d = self.dimensions
        lines = [
            f"=== {self.name} ({self.world.world_name} / UWP {self.world.uwp}) ===",
            f"  Ecology    : {self.terrain} | {self.locomotion} (Breathes: {self.breathes}) | {self.niche} ({self.subniche})",
            f"  Structure  : {s.overview_code} | Symmetry: {s.symmetry} ({s.limbs_per_group}x/group) | Stance: {s.stance}",
            f"  Features   : Skeleton={f.skeleton} | Skin={f.skin} (AV {f.armor_value}) | Fluids={f.fluids}",
            f"  Offense    : Weapon={f.weapon} | Manipulators={f.manipulators} | Tail={TAIL_NAMES.get(s.tail_code, s.tail_code)}",
            f"  Dimensions : Size {d.size_code} ({d.size_descriptor}) | L={d.length_m:.2f}m W={d.width_m:.2f}m D={d.depth_m:.2f}m ({d.profile})",
            f"  Mass/Power : {d.mass_kg:.1f} kg ({d.density_name}) | Speed {self.speed_level} ({self.speed_c}, {self.speed_kph} kph) | Str {self.strength_descriptor} | End {self.endurance_hours}h",
            f"  Encounter  : Qty {self.quantity_label} ({self.quantity_count}) | Attack {self.attack_reaction} | Flee {self.flee_reaction}",
        ]
        return "\n".join(lines)


@dataclass
class EncounterEntry:
    """One row (1D6 = 1..6) of a planetary terrain Beast Encounter Table."""

    roll: int
    niche_code: str
    beast: Optional[BeastProfile] = None
    event_name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "roll": self.roll,
            "niche_code": self.niche_code,
            "beast": self.beast.to_dict() if self.beast else None,
            "event_name": self.event_name,
        }


# ---------------------------------------------------------------------------
# Generator Functions
# ---------------------------------------------------------------------------

def _resolve_reaction(base: str, rng: np.random.Generator) -> str:
    if base in ("No", "P", "S", "S+"):
        return base
    return str(max(2, int(base) - _d6(rng)))


def _roll_quantity(rng: np.random.Generator) -> Tuple[str, int]:
    r = _d6(rng)
    label, _ = QUANTITY_TABLE[r]
    if r == 1:
        cnt = 1
    elif r == 2:
        cnt = 2
    elif r == 3:
        cnt = 3
    elif r == 4:
        cnt = _d6(rng) + _d6(rng)
    elif r == 5:
        cnt = _d6(rng) + 2
    else:
        cnt = _d6(rng) * _d6(rng)
    return label, cnt


def generate_beast(
    seed: int = 42,
    world: Optional[WorldEnvironment] = None,
    name: Optional[str] = None,
    terrain: Optional[str] = None,
    niche: Optional[str] = None,
    locomotion: Optional[str] = None,
    symmetry: Optional[str] = None,
    limbs_per_group: Optional[int] = None,
    profile: Optional[str] = None,
    skeleton: Optional[str] = None,
    skin: Optional[str] = None,
    weapon: Optional[str] = None,
    size_flux: Optional[int] = None,
) -> BeastProfile:
    """Deterministically generate a complete BeastMaker alien creature profile.

    Any morphological axis can be explicitly overridden while all remaining
    traits are rolled consistently using seeded Flux / 1D6 mechanics.
    """
    rng = np.random.default_rng(seed)
    env = world or WorldEnvironment()

    # 1. Native Terrain & Locomotion
    if terrain is not None:
        t_key = terrain.strip().lower()
        if t_key not in TERRAIN_TO_FLUX:
            raise ValueError(f"Unknown terrain {terrain!r}; choose from {list(NATIVE_TERRAINS.values())}")
        t_flux = TERRAIN_TO_FLUX[t_key]
        t_name = NATIVE_TERRAINS[t_flux]
    else:
        t_flux = _clamp(_flux(rng) + env.terrain_dm, -5, 5)
        t_name = NATIVE_TERRAINS[t_flux]

    if locomotion is not None:
        loc_match = next((k for k in LOCOMOTION_CAPABILITIES if k.lower() == locomotion.strip().lower()), None)
        if loc_match is None:
            raise ValueError(f"Unknown locomotion {locomotion!r}; choose from {list(LOCOMOTION_CAPABILITIES)}")
        loc_name = loc_match
    else:
        loc_name = TERRAIN_LOCOMOTION[t_flux][_d6(rng) - 1]

    # 2. Ecological Niche & Subniche
    if niche is not None:
        niche_match = next((k for k in SUBNICHES_BY_NICHE if k.lower() == niche.strip().lower()), None)
        if niche_match is None:
            raise ValueError(f"Unknown niche {niche!r}; choose from {list(SUBNICHES_BY_NICHE)}")
        niche_name = niche_match
    else:
        niche_flux = _clamp(_flux(rng), -6, 6)
        niche_name = NICHE_BY_FLUX[niche_flux]

    # Static / Drifter locomotion applies to Producers; promote non-Producers gently if rolled randomly
    if locomotion is None and loc_name in ("Static", "Drifter") and niche_name != "Producer":
        loc_name = "Walker" if loc_name == "Static" else "Diver"

    loc_info = LOCOMOTION_CAPABILITIES[loc_name]
    subniche_name = SUBNICHES_BY_NICHE[niche_name][_d6(rng) - 1]

    # 3. Quantity, Size, Strength, Speed, Endurance, Reactions
    qty_label, qty_count = _roll_quantity(rng)

    sz_flux = _clamp(
        size_flux if size_flux is not None else (_flux(rng) + env.gravity_dm + env.atmosphere_dm),
        -5,
        6,
    )
    sz_code, sz_desc, base_len = SIZE_TABLE[sz_flux]
    vary_mult = SIZE_VARY_MULT[_flux(rng)]
    length_m = round(base_len * vary_mult, 4)

    str_lvl = _clamp(_d6(rng) - env.gravity_dm - env.atmosphere_dm, 0, 7)
    str_desc = STRENGTH_TABLE[str_lvl]

    spd_dm = (2 if loc_name in ("Flyer", "Flyphib", "Triphibian") else 0) + (-5 if niche_name == "Producer" else 0)
    spd_lvl = 0 if loc_name in ("Static", "Drifter") else _clamp(_d6(rng) + spd_dm, 0, 8)
    spd_v, spd_c, spd_kph = SPEED_TABLE[spd_lvl]

    if subniche_name == "Grazer":
        end_h = _d6(rng) + _d6(rng)
    else:
        end_dm = 2 if subniche_name == "Chaser" else (-2 if subniche_name == "Pouncer" else 0)
        end_h = max(1, _d6(rng) + end_dm)

    base_a, base_f = SUBNICHE_REACTIONS[subniche_name]
    atk_react = _resolve_reaction(base_a, rng)
    flee_react = _resolve_reaction(base_f, rng)

    # 4. Body Structure (A-B-CD-EF-G)
    struct_dm = (2 if loc_name == "Flyer" else 0) + (-2 if loc_name in ("Swimmer", "Diver") else 0)
    if symmetry is not None:
        sym_match = next((v for v in set(SYMMETRY_TABLE.values()) if v.lower() == symmetry.strip().lower()), None)
        if sym_match is None:
            raise ValueError(f"Unknown symmetry {symmetry!r}; choose from Asymmetrical, Bilateral, Trilateral, Radial")
        sym_name = sym_match
    else:
        sym_name = SYMMETRY_TABLE[_clamp(_flux(rng) + struct_dm, -5, 5)]

    if limbs_per_group is not None:
        lpg = max(1, int(limbs_per_group))
    elif sym_name == "Bilateral":
        lpg = 2
    elif sym_name == "Trilateral":
        lpg = 3
    else:
        # Radial / Asymmetrical roll 1D limbs per group (at least 3 for clear alien morphology)
        lpg = max(3, _d6(rng))

    ht_flux = _clamp(_flux(rng) + struct_dm, -5, 5)
    head_code, torso_code = HEAD_TORSO_TABLE[ht_flux]

    col_key = loc_info["column"]
    front_code, rear_code = LIMB_GROUPS_TABLE[col_key][_clamp(_flux(rng) + struct_dm, -5, 5)]
    tail_code = TAIL_TABLE[_clamp(_flux(rng), -5, 5)]

    has_rear = any(c != "N" for c in rear_code)
    stance = "vertical" if has_rear else "horizontal"

    structure = BodyStructure(
        symmetry=sym_name,
        limbs_per_group=lpg,
        head_code=head_code,
        torso_code=torso_code,
        front_limbs=front_code,
        rear_limbs=rear_code,
        tail_code=tail_code,
        stance=stance,
    )

    # 5. Body Features (Skeleton, Fluids, Skin, Armor, Manipulators, Weapon)
    feat_dm = (1 if loc_name in ("Swimmer", "Diver", "Aquatic") else 0) + (-1 if loc_name == "Flyer" else 0)
    skel_name = skeleton if skeleton is not None else SKELETON_TABLE[_clamp(_flux(rng) + feat_dm, -6, 6)]
    fluid_name = FLUIDS_TABLE[_clamp(_flux(rng) + feat_dm, -6, 6)]
    skin_name = skin if skin is not None else SKIN_TABLE[_clamp(_flux(rng) + feat_dm, -6, 6)]
    armor_val = max(0, _d6(rng) + _d6(rng) - 2)

    if structure.has_front_limbs:
        manip_name = MANIPULATOR_TABLE[_clamp(_flux(rng) + feat_dm, -6, 6)]
    else:
        manip_name = "Mouth"

    w_flux = _clamp(_flux(rng), -5, 6)
    w_other, w_carn = WEAPON_TABLE[w_flux]
    if weapon is not None:
        weapon_name = weapon
    else:
        weapon_name = w_carn if niche_name == "Carnivore" else w_other

    features = BodyFeatures(
        skeleton=skel_name,
        fluids=fluid_name,
        skin=skin_name,
        armor_value=armor_val,
        manipulators=manip_name,
        weapon=weapon_name,
    )

    # 6. Body Profile, Density, Volume, Mass & Beastpower
    if profile is not None:
        prof_match = next(((p, div) for p, div in BODY_PROFILE_TABLE.values() if p.lower() == profile.strip().lower()), None)
        if prof_match is None:
            raise ValueError(f"Unknown body profile {profile!r}")
        prof_name, divisor = prof_match
    else:
        prof_name, divisor = BODY_PROFILE_TABLE[_clamp(_flux(rng), -5, 5)]

    if prof_name == "Sheet":
        width_m = length_m
        depth_m = length_m / divisor
    else:
        width_m = length_m / divisor
        depth_m = length_m / divisor

    vol_m3 = length_m * width_m * depth_m
    vol_l = vol_m3 * 1000.0
    dens_name, dens_mult = DENSITY_TABLE[_d6(rng)]
    mass_kg = vol_l * dens_mult
    mass_tons = mass_kg / 1000.0
    steady_bp = mass_tons
    peak_bp = mass_tons * (max(spd_lvl, 1) ** 3)

    dimensions = BeastDimensions(
        size_code=sz_code,
        size_descriptor=sz_desc,
        length_m=float(f"{length_m:.5g}"),
        profile=prof_name,
        profile_divisor=divisor,
        width_m=float(f"{width_m:.5g}"),
        depth_m=float(f"{depth_m:.5g}"),
        volume_l=float(f"{vol_l:.5g}"),
        density_name=dens_name,
        density_mult=dens_mult,
        mass_kg=float(f"{mass_kg:.5g}"),
        steady_beastpower=float(f"{steady_bp:.5g}"),
        peak_beastpower=float(f"{peak_bp:.5g}"),
    )

    beast_name = name or f"{t_name.replace(' ', '')}_{sym_name[:4]}_{subniche_name.replace(' ', '')}_{seed}"
    return BeastProfile(
        name=beast_name,
        seed=seed,
        world=env,
        terrain=t_name,
        terrain_flux=t_flux,
        locomotion=loc_name,
        breathes=loc_info["breathes"],
        niche=niche_name,
        subniche=subniche_name,
        quantity_label=qty_label,
        quantity_count=qty_count,
        speed_level=spd_lvl,
        speed_v=spd_v,
        speed_c=spd_c,
        speed_kph=spd_kph,
        strength_level=str_lvl,
        strength_descriptor=str_desc,
        endurance_hours=end_h,
        attack_reaction=atk_react,
        flee_reaction=flee_react,
        structure=structure,
        features=features,
        dimensions=dimensions,
    )


def generate_encounter_table(
    world: Optional[WorldEnvironment] = None,
    terrain: str = "Exotic",
    seed: int = 42,
) -> List[EncounterEntry]:
    """Generate a complete 6-entry planetary terrain Beast Encounter Table (P, H, O, C, S, Event)."""
    env = world or WorldEnvironment()
    t_key = terrain.strip().lower()
    if t_key not in TERRAIN_TO_FLUX:
        raise ValueError(f"Unknown terrain {terrain!r}")
    t_name = NATIVE_TERRAINS[TERRAIN_TO_FLUX[t_key]]

    niche_rows = [
        (1, "P", "Producer"),
        (2, "H", "Herbivore"),
        (3, "O", "Omnivore"),
        (4, "C", "Carnivore"),
        (5, "S", "Scavenger"),
    ]
    entries: List[EncounterEntry] = []
    for roll, code, niche in niche_rows:
        b = generate_beast(
            seed=seed + roll * 97,
            world=env,
            terrain=t_name,
            niche=niche,
            name=f"{t_name.replace(' ', '_')}_{code}_{roll}",
        )
        entries.append(EncounterEntry(roll=roll, niche_code=code, beast=b))

    ev_rng = np.random.default_rng(seed + 606)
    ev_pool = TERRAIN_EVENTS.get(t_name, ("Unusual Terrain Hazard",))
    ev_name = ev_pool[int(ev_rng.integers(0, len(ev_pool)))]
    entries.append(EncounterEntry(roll=6, niche_code="E", event_name=ev_name))
    return entries


def format_encounter_table(entries: List[EncounterEntry], world: WorldEnvironment, terrain: str) -> str:
    """Format a planetary Beast Encounter Table as a clean Markdown/ASCII table."""
    lines = [
        f"Beast Encounter Table — {world.world_name} (UWP {world.uwp}) | Terrain: {terrain}",
        f"Grav Mod={world.gravity_dm:+d} | Atm Mod={world.atmosphere_dm:+d} | Terrain DM={world.terrain_dm:+d}",
        "",
        f"{'1D':<3} {'N':<2} {'Qty':<8} {'Size':<9} {'Speed':<8} {'Str':<10} {'Move':<11} {'Subniche':<14} {'Code':<14} {'A/F':<7} {'Weapon / Armor / Skin'}",
        "-" * 116,
    ]
    for e in entries:
        if e.beast is None:
            lines.append(f"{e.roll:<3} {e.niche_code:<2} [EVENT] {e.event_name}")
            continue
        b = e.beast
        af = f"{b.attack_reaction}/{b.flee_reaction}"
        notes = f"{b.features.weapon}, AV{b.features.armor_value}, {b.features.skin} ({b.structure.symmetry})"
        lines.append(
            f"{e.roll:<3} {e.niche_code:<2} {b.quantity_label:<8} {b.dimensions.size_descriptor:<9} "
            f"{b.speed_c:<8} {b.strength_descriptor:<10} {b.locomotion:<11} {b.subniche:<14} "
            f"{b.structure.overview_code:<14} {af:<7} {notes}"
        )
    return "\n".join(lines)
