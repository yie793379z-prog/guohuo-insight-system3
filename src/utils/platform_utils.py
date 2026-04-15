"""Platform normalization helpers shared across analysis modules."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List

import pandas as pd

UNKNOWN_PLATFORM = "未知平台"
PLATFORM_CATEGORY_ORDER = [
    "小红书",
    "抖音",
    "微博",
    "快手",
    "B站",
    "京东",
    "淘宝",
    UNKNOWN_PLATFORM,
]

_EMPTY_MARKERS = {"", "nan", "none", "null", "nat"}
_COMPACT_SEPARATORS = re.compile(r"[\s\-_:/\\|,，.。()\[\]{}（）【】《》<>]+")
_TOKEN_SPLIT = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff]+")

_EXACT_ALIASES = {
    "小红书": "小红书",
    "xhs": "小红书",
    "抖音": "抖音",
    "dy": "抖音",
    "微博": "微博",
    "wb": "微博",
    "快手": "快手",
    "ks": "快手",
    "b站": "B站",
    "bili": "B站",
    "bilibili": "B站",
    "bz": "B站",
    "bl": "B站",
    "京东": "京东",
    "jd": "京东",
    "jingdong": "京东",
    "淘宝": "淘宝",
    "tb": "淘宝",
    "taobao": "淘宝",
    "未知平台": UNKNOWN_PLATFORM,
    "unknown": UNKNOWN_PLATFORM,
    "other": UNKNOWN_PLATFORM,
    "others": UNKNOWN_PLATFORM,
}

_PREFIX_ALIASES = [
    ("xhs", "小红书"),
    ("小红书", "小红书"),
    ("dy", "抖音"),
    ("抖音", "抖音"),
    ("wb", "微博"),
    ("微博", "微博"),
    ("ks", "快手"),
    ("快手", "快手"),
    ("bilibili", "B站"),
    ("bili", "B站"),
    ("b站", "B站"),
    ("bz", "B站"),
    ("bl", "B站"),
    ("jingdong", "京东"),
    ("京东", "京东"),
    ("jd", "京东"),
    ("taobao", "淘宝"),
    ("淘宝", "淘宝"),
    ("tb", "淘宝"),
]

_CONTAINS_ALIASES = [
    ("小红书", "小红书"),
    ("抖音", "抖音"),
    ("微博", "微博"),
    ("快手", "快手"),
    ("bilibili", "B站"),
    ("bili", "B站"),
    ("b站", "B站"),
    ("京东", "京东"),
    ("jingdong", "京东"),
    ("淘宝", "淘宝"),
    ("taobao", "淘宝"),
]


def _normalize_platform_text(value: object) -> str:
    """Normalize raw platform text before alias matching."""
    return unicodedata.normalize("NFKC", str(value)).strip()


def _match_platform_alias(text: str) -> str | None:
    """Match a normalized token against exact and prefix aliases."""
    if not text or text in _EMPTY_MARKERS:
        return UNKNOWN_PLATFORM

    if text in _EXACT_ALIASES:
        return _EXACT_ALIASES[text]

    for alias, canonical in _PREFIX_ALIASES:
        if text.startswith(alias):
            return canonical

    return None


def map_platform_category(platform_value: object) -> str:
    """Map raw platform text to a canonical platform category."""
    normalized = _normalize_platform_text(platform_value)
    lowered = normalized.lower()
    if lowered in _EMPTY_MARKERS:
        return UNKNOWN_PLATFORM

    compact = _COMPACT_SEPARATORS.sub("", lowered)
    token_candidates = [token for token in _TOKEN_SPLIT.split(lowered) if token]

    candidates: List[str] = []
    for candidate in [lowered, compact, *token_candidates]:
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    for candidate in candidates:
        matched = _match_platform_alias(candidate)
        if matched is not None:
            return matched

    for alias, canonical in _CONTAINS_ALIASES:
        if alias in compact or alias in lowered:
            return canonical

    return UNKNOWN_PLATFORM


def normalize_platform_category(value: object) -> str:
    """Normalize an existing platform category to the canonical label."""
    return map_platform_category(value)


def ordered_platform_categories(values: Iterable[object]) -> List[str]:
    """Return categories in the shared platform order with unknown labels at the end."""
    seen = set()
    ordered: List[str] = []

    for value in values:
        category = normalize_platform_category(value)
        if category in seen:
            continue
        seen.add(category)
        ordered.append(category)

    known = [platform for platform in PLATFORM_CATEGORY_ORDER if platform in seen]
    others = sorted([platform for platform in ordered if platform not in PLATFORM_CATEGORY_ORDER])
    return known + others


def ensure_platform_category_column(
    df: pd.DataFrame,
    platform_col: str = "平台",
    category_col: str = "平台类别",
    inplace: bool = False,
) -> pd.DataFrame:
    """Ensure a normalized platform category column is available."""
    target_df = df if inplace else df.copy()

    if category_col not in target_df.columns:
        if platform_col not in target_df.columns:
            raise KeyError(f"缺少“{category_col}”和“{platform_col}”列，无法派生平台类别。")
        target_df[category_col] = target_df[platform_col].apply(map_platform_category)
        return target_df

    target_df[category_col] = target_df[category_col].apply(normalize_platform_category)

    if platform_col in target_df.columns:
        fallback_categories = target_df[platform_col].apply(map_platform_category)
        needs_fallback = target_df[category_col].eq(UNKNOWN_PLATFORM) & fallback_categories.ne(UNKNOWN_PLATFORM)
        target_df.loc[needs_fallback, category_col] = fallback_categories.loc[needs_fallback]

    return target_df

