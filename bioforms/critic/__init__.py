"""Three-tier Horror Critic for selecting the most horrifying alien bioforms."""

from .base import HorrorCritic, HorrorScore
from .silhouette import SilhouetteHorrorCritic
from .contact_sheet import SelectionDecision, render_contact_sheet, save_selection_decision, load_selection_decision
from .vlm import (
    DEFAULT_VLM_MODEL,
    HybridCampaignCurator,
    HybridHorrorCritic,
    VLMHorrorCritic,
    compose_multiview_pair,
    parse_contact_sheet_selection_json,
    parse_vlm_horror_json,
)

__all__ = [
    "DEFAULT_VLM_MODEL",
    "HorrorCritic",
    "HorrorScore",
    "SilhouetteHorrorCritic",
    "SelectionDecision",
    "render_contact_sheet",
    "save_selection_decision",
    "load_selection_decision",
    "VLMHorrorCritic",
    "HybridHorrorCritic",
    "HybridCampaignCurator",
    "compose_multiview_pair",
    "parse_vlm_horror_json",
    "parse_contact_sheet_selection_json",
]
