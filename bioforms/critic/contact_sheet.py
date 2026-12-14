"""Tier 2: Labeled visual contact-sheet builder and structured review decisions.

Renders an entire evolutionary generation into a single high-legibility grid PNG
so a human or multimodal agent can visually inspect every candidate, rank the
most horrifying bioforms, veto artifacts, and drive the next breeding generation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image, ImageDraw


@dataclass
class SelectionDecision:
    """Auditable visual critic selection for one evolutionary generation."""

    generation: int
    selected_ids: List[str]
    vetoed_ids: List[str] = field(default_factory=list)
    scores_override: Dict[str, float] = field(default_factory=dict)
    rationale: str = ""
    reviewer: str = "visual_agent_critic"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SelectionDecision":
        return cls(**d)


def render_contact_sheet(
    items: Sequence[Tuple[str, np.ndarray, str]],
    out_path: str | Path,
    cols: int = 4,
    title: str = "Bioforms Generation Contact Sheet",
    highlight_ids: Optional[Sequence[str]] = None,
) -> Path:
    """Render ``[(label_id, rgb_image, subtitle), ...]`` into a labeled grid PNG."""
    if not items:
        raise ValueError("Contact sheet requires at least one image")

    hi = set(highlight_ids or [])
    tile_h, tile_w, _ = items[0][1].shape
    n = len(items)
    cols = max(1, min(cols, n))
    rows = (n + cols - 1) // cols

    pad = 10
    header_h = 34
    label_h = 34
    cell_w = tile_w + pad
    cell_h = tile_h + label_h + pad

    canvas_w = cols * cell_w + pad
    canvas_h = header_h + rows * cell_h + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(14, 16, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), title, fill=(230, 236, 245))

    for idx, (label_id, img_arr, subtitle) in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * cell_w
        y0 = header_h + r * cell_h

        tile = Image.fromarray(img_arr, mode="RGB")
        if tile.size != (tile_w, tile_h):
            tile = tile.resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        canvas.paste(tile, (x0, y0))

        border_col = (255, 95, 95) if label_id in hi else (54, 62, 78)
        border_w = 3 if label_id in hi else 1
        draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + tile_h - 1], outline=border_col, width=border_w)

        draw.text((x0 + 4, y0 + tile_h + 3), label_id, fill=(245, 220, 140) if label_id in hi else (225, 230, 240))
        draw.text((x0 + 4, y0 + tile_h + 17), subtitle[:38], fill=(155, 168, 188))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def save_selection_decision(decision: SelectionDecision, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(decision.to_dict(), indent=2), encoding="utf-8")
    return out


def load_selection_decision(path: str | Path) -> SelectionDecision:
    return SelectionDecision.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
