"""Procedural planetary exobiology & BeastMaker morphology engine for Bioforms."""

from .generator import (
    BODY_PROFILE_TABLE,
    DENSITY_TABLE,
    LOCOMOTION_CAPABILITIES,
    NATIVE_TERRAINS,
    BeastDimensions,
    BeastProfile,
    BodyFeatures,
    BodyStructure,
    EncounterEntry,
    WorldEnvironment,
    format_encounter_table,
    generate_beast,
    generate_encounter_table,
)
from .compiler import compile_beast_to_lsystem, compile_beast_to_scene

__all__ = [
    "BODY_PROFILE_TABLE",
    "DENSITY_TABLE",
    "LOCOMOTION_CAPABILITIES",
    "NATIVE_TERRAINS",
    "BeastDimensions",
    "BeastProfile",
    "BodyFeatures",
    "BodyStructure",
    "EncounterEntry",
    "WorldEnvironment",
    "format_encounter_table",
    "generate_beast",
    "generate_encounter_table",
    "compile_beast_to_lsystem",
    "compile_beast_to_scene",
]
