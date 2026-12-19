"""Typed configuration, loaded from YAML with per-key overrides.

Every threshold the pipeline uses lives here so a sketch photographed in bad
light can be handled by editing a config file instead of the code.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class PageCfg:
    """Finding the sheet of paper and flattening it."""

    target_width: int = 1600          # rectified page width in pixels
    max_input_width: int = 2400       # photos are downscaled before work
    detect_sheet: bool = True
    min_sheet_area: float = 0.16      # quad must cover this share of the photo
    border_trim: float = 0.012        # margin dropped when no sheet is found
    min_aspect: float = 0.35          # reject absurd quads
    max_aspect: float = 3.0
    min_contrast: float = 16.0        # paper must be this much brighter than the desk
    min_paper_level: float = 120.0    # ...and bright in absolute terms


@dataclass
class InkCfg:
    """Turning the photo into a clean ink mask."""

    background_kernel: int = 61       # larger than the widest pen stroke
    sauvola_window: int = 35
    sauvola_k: float = 0.24
    min_component_area: int = 14
    max_component_area_frac: float = 0.30
    max_ink_fraction: float = 0.35    # a page that is 35% ink is not a sketch


@dataclass
class SegmentCfg:
    """Finding lines, boxes and dividers."""

    struct_kernel_frac: float = 0.05   # length of a stroke that counts as a rule
    struct_kernel_short_frac: float = 0.012  # length that counts as a box side
    struct_kernel_min: int = 45
    rect_border_coverage: float = 0.62
    border_blank_px: float = 5.0
    line_thickness_max: int = 14
    text_gap_factor: float = 1.15     # horizontal gap allowed inside one text line
    text_overlap_min: float = 0.45    # vertical overlap to share a line
    paragraph_gap_factor: float = 0.80
    paragraph_align_px: int = 24
    min_line_height: int = 6
    max_line_height_frac: float = 0.14
    min_line_width_frac: float = 0.008
    rect_min_area_frac: float = 0.0018
    rect_max_area_frac: float = 0.92
    rect_eps_frac: float = 0.035
    rect_dilate: int = 5
    diagonal_frac: float = 0.45       # diagonal at least this share of the box side
    diagonal_angle: tuple = (22, 68)
    scribble_density: float = 0.17
    divider_max_thickness_frac: float = 0.012
    divider_min_width_frac: float = 0.10
    nav_max_width_frac: float = 0.22
    nav_min_items: int = 3


@dataclass
class ClassifyCfg:
    """Rules that turn geometry into page elements."""

    title_ratio: float = 1.45         # font size vs. body median
    heading_ratio: float = 1.30
    subtitle_ratio: float = 1.12
    button_max_height_frac: float = 0.075
    button_max_width_frac: float = 0.34
    input_max_height_frac: float = 0.080
    input_min_width_frac: float = 0.22
    input_max_width_frac: float = 0.80
    image_min_area_frac: float = 0.012
    image_aspect: tuple = (0.55, 2.6)
    card_min_lines: int = 2
    footer_band: float = 0.88         # bottom 12% of the page
    nav_band: float = 0.22            # top 22% of the page


@dataclass
class ContentCfg:
    """What text goes into the generated page."""

    language: str = "ar"              # ar | en | auto
    direction: str = "auto"           # auto | rtl | ltr
    words_per_line: float = 7.0       # placeholder words scale with line width
    ocr: bool = False                 # optional tesseract pass on text lines
    ocr_lang: str = "eng"
    ocr_min_confidence: int = 55


@dataclass
class RenderCfg:
    """Generated page look."""

    design_width: int = 1200          # CSS pixels the page is designed at
    accent: str = "#2563eb"
    accent_2: str = "#7c3aed"
    ink: str = "#0f172a"
    muted: str = "#475569"
    surface: str = "#ffffff"
    page_bg: str = "#f8fafc"
    border: str = "#e2e8f0"
    radius: int = 14
    font_stack: str = (
        "'Segoe UI', 'Noto Kufi Arabic', 'Noto Naskh Arabic', Tahoma, "
        "system-ui, -apple-system, 'Helvetica Neue', Arial, sans-serif"
    )
    min_element_px: int = 8


@dataclass
class Config:
    page: PageCfg = field(default_factory=PageCfg)
    ink: InkCfg = field(default_factory=InkCfg)
    segment: SegmentCfg = field(default_factory=SegmentCfg)
    classify: ClassifyCfg = field(default_factory=ClassifyCfg)
    content: ContentCfg = field(default_factory=ContentCfg)
    render: RenderCfg = field(default_factory=RenderCfg)

    # ---- construction -------------------------------------------------
    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        cfg = cls()
        if path is None:
            default = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"
            path = default if default.exists() else None
        if path is not None and Path(path).exists():
            with open(path, "r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            cfg = cfg.merged(data)
        return cfg

    def merged(self, data: Dict[str, Any]) -> "Config":
        out = copy.deepcopy(self)
        for section, values in (data or {}).items():
            if not hasattr(out, section) or not isinstance(values, dict):
                continue
            target = getattr(out, section)
            for key, value in values.items():
                if hasattr(target, key):
                    setattr(target, key, _coerce(getattr(target, key), value))
        return out

    def with_overrides(self, pairs) -> "Config":
        """Apply ``section.key=value`` strings from the command line."""
        out = copy.deepcopy(self)
        for pair in pairs or []:
            if "=" not in pair:
                raise ValueError(f"override {pair!r} is not section.key=value")
            dotted, raw = pair.split("=", 1)
            parts = dotted.split(".")
            target = out
            for part in parts[:-1]:
                if not hasattr(target, part):
                    raise ValueError(f"unknown config section {part!r}")
                target = getattr(target, part)
            key = parts[-1]
            if not hasattr(target, key):
                raise ValueError(f"unknown config key {dotted!r}")
            setattr(target, key, _coerce(getattr(target, key), yaml.safe_load(raw)))
        return out

    def to_dict(self) -> Dict[str, Any]:
        def walk(obj):
            if is_dataclass(obj):
                return {f.name: walk(getattr(obj, f.name)) for f in fields(obj)}
            if isinstance(obj, tuple):
                return list(obj)
            return obj

        return walk(self)


def _coerce(current: Any, value: Any) -> Any:
    if isinstance(current, bool):
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)
    if isinstance(current, int) and not isinstance(current, bool):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if isinstance(current, tuple):
        return tuple(value)
    return value
