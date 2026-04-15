"""Track normalization helpers shared across analysis modules."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List

import pandas as pd

UNKNOWN_TRACK = "未知赛道"

TRACK_NAME_MAPPING = {
    "国产数码": "国产数码家电",
    "国产数码家电": "国产数码家电",
    "国产文创": "国产文创和潮玩",
    "国产潮玩": "国产文创和潮玩",
    "国产文创潮玩": "国产文创和潮玩",
    "国产文创和潮玩": "国产文创和潮玩",
    "国产服装鞋包": "国产服饰",
    "国产国产服装鞋包": "国产服饰",
    "国产服饰": "国产服饰",
    "国产美妆": "国产美妆",
    "国产美妆护肤": "国产美妆",
    "国产食品": "国产食品",
    "国产食品饮料": "国产食品",
    "国产汽车": "国产汽车",
    "国产家居": "国产家居",
    UNKNOWN_TRACK: UNKNOWN_TRACK,
}

TRACK_ORDER = [
    "国产汽车",
    "国产数码家电",
    "国产美妆",
    "国产家居",
    "国产食品",
    "国产服饰",
    "国产文创和潮玩",
    UNKNOWN_TRACK,
]

_EMPTY_MARKERS = {"", "nan", "none", "null", "nat"}
_COMPACT_SEPARATORS = re.compile(r"[\s\-_:/\\|,，.。()\[\]{}（）【】《》<>]+")


def _normalize_track_text(value: object) -> str:
    """Normalize raw track text before alias matching."""
    return unicodedata.normalize("NFKC", str(value)).strip()


def normalize_track_name(value: object) -> str:
    """Map raw track values to the shared canonical track label."""
    if pd.isna(value):
        return UNKNOWN_TRACK

    normalized = _normalize_track_text(value)
    lowered = normalized.lower()
    if lowered in _EMPTY_MARKERS:
        return UNKNOWN_TRACK

    compact = _COMPACT_SEPARATORS.sub("", normalized)
    if normalized in TRACK_NAME_MAPPING:
        return TRACK_NAME_MAPPING[normalized]
    if compact in TRACK_NAME_MAPPING:
        return TRACK_NAME_MAPPING[compact]
    return normalized or UNKNOWN_TRACK


def normalize_track_series(series: pd.Series) -> pd.Series:
    """Normalize a pandas Series of track labels."""
    return series.apply(normalize_track_name)


def ordered_track_names(values: Iterable[object]) -> List[str]:
    """Return track labels in the shared order, with unknown labels at the end."""
    seen = set()
    ordered: List[str] = []

    for value in values:
        track = normalize_track_name(value)
        if track in seen:
            continue
        seen.add(track)
        ordered.append(track)

    known = [track for track in TRACK_ORDER if track in seen]
    others = sorted(track for track in ordered if track not in TRACK_ORDER)
    return known + others


def ensure_track_column(
    df: pd.DataFrame,
    track_col: str = "细分赛道",
    inplace: bool = False,
) -> pd.DataFrame:
    """Ensure a normalized track column is available."""
    target_df = df if inplace else df.copy()
    if track_col not in target_df.columns:
        raise KeyError(f"缺少“{track_col}”列，无法统一赛道口径。")
    target_df[track_col] = normalize_track_series(target_df[track_col])
    return target_df


def reindex_track_axis(
    df: pd.DataFrame,
    axis: str = "index",
    fill_value: int | float = 0,
) -> pd.DataFrame:
    """Reindex a DataFrame by the shared track order."""
    if df.empty:
        return df

    if axis == "index":
        ordered = ordered_track_names(df.index.tolist())
        return df.reindex(index=ordered, fill_value=fill_value)
    if axis == "columns":
        ordered = ordered_track_names(df.columns.tolist())
        return df.reindex(columns=ordered, fill_value=fill_value)
    raise ValueError("axis 只能是 'index' 或 'columns'")


def sort_by_track_column(
    df: pd.DataFrame,
    track_col: str = "细分赛道",
    inplace: bool = False,
) -> pd.DataFrame:
    """Sort rows by the shared track order while preserving canonical labels."""
    target_df = df if inplace else df.copy()
    if track_col not in target_df.columns or target_df.empty:
        return target_df

    order_map = {track: idx for idx, track in enumerate(TRACK_ORDER)}
    target_df[track_col] = target_df[track_col].apply(normalize_track_name)
    target_df["_track_order"] = target_df[track_col].map(order_map).fillna(len(order_map)).astype(int)
    target_df = target_df.sort_values(by=["_track_order", track_col], kind="stable").drop(columns=["_track_order"])
    return target_df
