"""Shared tabular I/O helpers."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from config import format_project_path


def _read_table(path: Path) -> pd.DataFrame:
    """Read csv/xlsx/parquet by suffix."""
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def load_tabular_data(
    preferred_xlsx: Path,
    fallback_csv: Path,
    missing_message: str,
    parquet_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Path]:
    """Load a table from Parquet first, then XLSX, then CSV."""
    candidates = [path for path in [parquet_path, preferred_xlsx, fallback_csv] if path is not None]
    for candidate in candidates:
        if candidate.exists():
            try:
                return _read_table(candidate), candidate
            except Exception:
                if candidate.suffix.lower() == ".parquet":
                    continue
                raise
    raise FileNotFoundError(
        missing_message
        + "".join(f"\n- {format_project_path(path)}" for path in candidates)
    )


def load_optional_table(path: Path) -> pd.DataFrame:
    """Load a CSV or XLSX file when it exists, otherwise return an empty frame."""
    if not path.exists():
        return pd.DataFrame()
    try:
        return _read_table(path)
    except Exception:
        if path.suffix.lower() == ".parquet":
            return pd.DataFrame()
        raise


def save_csv_utf8(df: pd.DataFrame, output_path: Path, index: bool = False) -> Path:
    """Write CSV using UTF-8 with BOM for spreadsheet compatibility."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=index, encoding="utf-8-sig")
    return output_path


def save_excel_file(df: pd.DataFrame, output_path: Path, index: bool = False) -> Path:
    """Write an Excel file, creating parent directories when needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(output_path, index=index)
    return output_path


def save_parquet_file(df: pd.DataFrame, output_path: Path, index: bool = False) -> Optional[Path]:
    """Write a Parquet file when the engine is available; otherwise fail softly."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(output_path, index=index)
    except Exception:
        return None
    return output_path


def save_standard_outputs(
    df: pd.DataFrame,
    csv_path: Path,
    xlsx_path: Optional[Path] = None,
    parquet_path: Optional[Path] = None,
    index: bool = False,
) -> dict[str, Optional[Path]]:
    """Save CSV/XLSX/Parquet in one place while preserving compatibility."""
    result = {"csv": save_csv_utf8(df, csv_path, index=index), "xlsx": None, "parquet": None}
    if xlsx_path is not None:
        result["xlsx"] = save_excel_file(df, xlsx_path, index=index)
    if parquet_path is not None:
        result["parquet"] = save_parquet_file(df, parquet_path, index=index)
    return result


def read_text_utf8(path: Path, missing_text: str = "") -> str:
    """Read a UTF-8 text file and return a fallback when the file is absent."""
    if not path.exists():
        return missing_text
    return path.read_text(encoding="utf-8", errors="ignore")


def write_text_utf8(path: Path, content: str) -> Path:
    """Write UTF-8 text, creating parent directories when needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def dataframe_to_excel_bytes(df: pd.DataFrame, index: bool = False) -> bytes:
    """Serialize a DataFrame to Excel bytes for downloads."""
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=index)
    buffer.seek(0)
    return buffer.getvalue()
