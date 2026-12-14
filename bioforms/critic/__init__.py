"""Three-tier Horror Critic for selecting the most horrifying alien bioforms."""

from .base import HorrorCritic, HorrorScore
from .silhouette import SilhouetteHorrorCritic
from .contact_sheet import SelectionDecision, render_contact_sheet, save_selection_decision, load_selection_decision
from .vlm import VLMHorrorCritic, parse_vlm_horror_json

__all__ = [
    "HorrorCritic",
    "HorrorScore",
    "SilhouetteHorrorCritic",
    "SelectionDecision",
    "render_contact_sheet",
    "save_selection_decision",
    "load_selection_decision",
    "VLMHorrorCritic",
    "parse_vlm_horror_json",
]
