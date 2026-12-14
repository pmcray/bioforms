"""Shared HorrorCritic protocol and structured HorrorScore dataclass."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional
import numpy as np

from ..anatomy.metrics import MorphologyReport
from ..anatomy.primitives import BioformScene


@dataclass
class HorrorScore:
    """Structured horror & arachnid-reaction evaluation in ``[0, 1]``."""

    total: float
    arachnid_dread: float
    silhouette_spikiness: float
    uncanny_asymmetry: float
    predatory_stance: float
    visceral_detail: float
    artifact_penalty: float  # 0.0 = clean, up to 1.0 = severe flagpole/floating/broken artifact
    critic_name: str = "base"
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "HorrorScore":
        return cls(**d)


class HorrorCritic(ABC):
    """Protocol implemented by all three tiers of bioform horror critics."""

    name: str = "abstract"

    @abstractmethod
    def score(
        self,
        scene: BioformScene,
        image: Optional[np.ndarray] = None,
        report: Optional[MorphologyReport] = None,
    ) -> HorrorScore:
        """Evaluate how horrifying, alien, and arachnid-triggering a bioform is."""
