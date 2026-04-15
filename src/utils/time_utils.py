"""Shared date and time helpers."""

from __future__ import annotations

from typing import Dict

import pandas as pd

WEEKDAY_ORDER = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
WEEKDAY_MAP: Dict[int, str] = {
    0: "星期一",
    1: "星期二",
    2: "星期三",
    3: "星期四",
    4: "星期五",
    5: "星期六",
    6: "星期日",
}


def parse_datetime_series(series: pd.Series) -> pd.Series:
    """Parse a datetime series with invalid rows coerced to NaT."""
    return pd.to_datetime(series, errors="coerce")


def month_key_from_datetime(series: pd.Series) -> pd.Series:
    """Format datetimes as YYYY-MM while preserving missing values."""
    month_key = series.dt.strftime("%Y-%m")
    return month_key.where(series.notna(), pd.NA)


def weekday_from_datetime(series: pd.Series) -> pd.Series:
    """Map parsed datetimes to localized weekday names."""
    return series.dt.weekday.map(WEEKDAY_MAP)


def build_calendar_columns(series: pd.Series) -> pd.DataFrame:
    """Derive calendar columns from a parsed datetime series."""
    return pd.DataFrame(
        {
            "年": series.dt.year.astype(int),
            "月": series.dt.month.astype(int),
            "日": series.dt.day.astype(int),
            "年月": month_key_from_datetime(series),
            "星期": weekday_from_datetime(series),
        }
    )

