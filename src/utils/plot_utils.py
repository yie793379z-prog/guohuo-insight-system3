"""Shared matplotlib environment and font helpers."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterable

from settings import DISPLAY_SETTINGS

CJK_FONT_CANDIDATES = list(DISPLAY_SETTINGS.matplotlib_font_candidates)


def configure_matplotlib_environment(use_agg: bool = False) -> Path:
    """Configure writable matplotlib cache directories before pyplot import."""
    cache_dir = Path(tempfile.gettempdir()) / "guohuo_mpl_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    if use_agg:
        os.environ.setdefault("MPLBACKEND", "Agg")
    return cache_dir


def resolve_chinese_font(available_fonts: Iterable[str]) -> str:
    """Pick the first configured CJK font available on the current system."""
    available = set(available_fonts)
    for font_name in CJK_FONT_CANDIDATES:
        if font_name in available:
            return font_name
    return "DejaVu Sans"


def setup_matplotlib_chinese_font(plt_module, font_manager_module) -> str:
    """Apply a consistent Chinese font fallback chain to matplotlib."""
    available_fonts = {font.name for font in font_manager_module.fontManager.ttflist}
    selected_font = resolve_chinese_font(available_fonts)
    font_chain = [selected_font]
    font_chain.extend(font for font in CJK_FONT_CANDIDATES if font != selected_font)
    font_chain.append("DejaVu Sans")
    # 去重并保持顺序，避免 rcParams 中重复字体项
    font_chain = list(dict.fromkeys(font_chain))
    plt_module.rcParams["font.family"] = "sans-serif"
    plt_module.rcParams["font.sans-serif"] = font_chain
    plt_module.rcParams["axes.unicode_minus"] = False
    return selected_font


def has_available_chinese_font(font_manager_module) -> bool:
    """Check whether any preferred CJK font is available."""
    available_fonts = {font.name for font in font_manager_module.fontManager.ttflist}
    return any(font_name in available_fonts for font_name in CJK_FONT_CANDIDATES)
