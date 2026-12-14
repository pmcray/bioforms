"""3D anatomical primitives, SDF skinning, uncanny kinematics, and arachnid metrics."""

from .primitives import (
    BioformScene,
    DermalPore,
    Ellipsoid,
    JointNode,
    KinematicBinding,
    MAT_BARK,
    MAT_BIOLUM,
    MAT_CARAPACE,
    MAT_CHITIN,
    MAT_CLAW,
    MAT_MEMBRANE,
    MAT_OCELLUS,
    Ocellus,
    SCHEMA_VERSION,
    TaperedCapsule,
    WebMembrane,
)
from .sdf import CompiledSDFScene, compile_sdf_scene, evaluate_sdf, extract_mesh
from .kinematics import pose_scene
from .metrics import MorphologyReport, analyze_bioform
from .turing import TURING_PRESETS, TuringPreset, generate_turing_volume, sample_turing_and_grad

__all__ = [
    "BioformScene",
    "Ellipsoid",
    "JointNode",
    "KinematicBinding",
    "Ocellus",
    "TaperedCapsule",
    "SCHEMA_VERSION",
    "MAT_CHITIN",
    "MAT_CARAPACE",
    "MAT_MEMBRANE",
    "MAT_OCELLUS",
    "MAT_CLAW",
    "MAT_BIOLUM",
    "MAT_BARK",
    "CompiledSDFScene",
    "compile_sdf_scene",
    "evaluate_sdf",
    "extract_mesh",
    "pose_scene",
    "MorphologyReport",
    "analyze_bioform",
    "TURING_PRESETS",
    "TuringPreset",
    "generate_turing_volume",
    "sample_turing_and_grad",
]
