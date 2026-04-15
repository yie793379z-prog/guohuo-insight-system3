"""数据二次清洗脚本：用于竞赛项目原始评论数据的清洗、标准化与报告输出。"""

from __future__ import annotations

import difflib
import re
import sys
import unicodedata
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

# 统一导入配置：同时兼容
# 1) python3 -m src.data_cleaning
# 2) python3 src/data_cleaning.py
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (
    COMMENTS_CLEAN_PARQUET,
    PROCESSED_DATA_DIR,
    RAW_COMMENTS_XLSX,
    REPORTS_DIR,
    ensure_directories,
    format_project_path,
    resolve_raw_comments_file,
)
from src.utils.io_utils import save_standard_outputs, write_text_utf8
from src.utils.log_utils import get_logger
from src.utils.platform_utils import ensure_platform_category_column
from src.utils.track_utils import ensure_track_column
from src.utils.time_utils import build_calendar_columns, parse_datetime_series

LOGGER = get_logger("data_cleaning")


# -----------------------------
# 1) 路径配置（统一使用 config.py）
# -----------------------------
INPUT_FILE = RAW_COMMENTS_XLSX
OUTPUT_CSV = PROCESSED_DATA_DIR / "comments_clean.csv"
OUTPUT_XLSX = PROCESSED_DATA_DIR / "comments_clean.xlsx"
OUTPUT_REPORT = REPORTS_DIR / "data_cleaning_report.txt"


# -----------------------------
# 2) 字段与映射配置
# -----------------------------
REQUIRED_COLUMNS = ["平台", "评论时间", "细分赛道", "评论文本"]

# 允许“轻微差异”的列名自动映射（按常见命名习惯补充了同义名）
COLUMN_ALIASES = {
    "平台": [
        "平台名称",
        "来源平台",
        "发布平台",
        "渠道",
        "platform",
    ],
    "评论时间": [
        "时间",
        "评论日期",
        "发布时间",
        "发布日期",
        "日期",
        "commenttime",
        "reviewtime",
        "时间戳",
    ],
    "细分赛道": [
        "赛道",
        "细分品类",
        "品类",
        "类目",
        "赛道细分",
        "行业赛道",
    ],
    "评论文本": [
        "评论",
        "文本",
        "内容",
        "评论内容",
        "评价内容",
        "用户评论",
        "comment",
        "review",
    ],
}


def _normalize_column_name(name: str) -> str:
    """标准化列名字符串，便于做自动映射匹配。"""
    text = unicodedata.normalize("NFKC", str(name)).strip().lower()
    # 去掉空格和常见分隔符，让“评论 时间”“评论_时间”都能对齐
    text = re.sub(r"[\s\-_:/\\|,，.。()\[\]{}（）【】《》<>]+", "", text)
    return text


ALIAS_NORMALIZED = {
    key: {_normalize_column_name(key), *[_normalize_column_name(v) for v in values]}
    for key, values in COLUMN_ALIASES.items()
}


# -----------------------------
# 3) 文本清洗相关正则
# -----------------------------
RE_MULTI_SPACE = re.compile(r"\s+")
RE_ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")

# 合法字符范围：中文、英文、数字、常见中英文标点、空白、emoji
ALLOWED_CORE = r"\u4e00-\u9fffA-Za-z0-9"
ALLOWED_PUNCT = r"，。！？；：、“”‘’（）《》【】—…,.!?;:'\"()\[\]{}<>%+\-=~·/@#&$￥"
ALLOWED_EMOJI = r"\U0001F300-\U0001FAFF"

RE_REMOVE_MEANINGLESS = re.compile(
    rf"[^{ALLOWED_CORE}{ALLOWED_PUNCT}{ALLOWED_EMOJI}\s]"
)
RE_MEANINGFUL_CHAR = re.compile(rf"[{ALLOWED_CORE}{ALLOWED_EMOJI}]")
RE_ALLOWED_SINGLE_CHAR = re.compile(
    rf"^[{ALLOWED_CORE}{ALLOWED_PUNCT}{ALLOWED_EMOJI}\s]$"
)

def load_raw_data(file_path: Path) -> pd.DataFrame:
    """读取原始 Excel 数据，并做基础合法性检查。"""
    if not file_path.exists():
        raise FileNotFoundError(f"未找到输入文件：{format_project_path(file_path)}")

    try:
        df = pd.read_excel(file_path)
    except Exception as exc:
        raise ValueError(f"读取 Excel 失败，请检查文件格式：{format_project_path(file_path)}") from exc

    if df.empty:
        raise ValueError("输入数据为空，无法执行清洗。")

    return df


def validate_and_map_columns(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """检查并自动映射关键列，返回只包含4个核心字段的数据。"""
    original_columns = list(raw_df.columns)
    used_columns = set()
    rename_mapping: Dict[str, str] = {}

    # 第一轮：优先做“精确别名匹配”
    for target_col in REQUIRED_COLUMNS:
        for col in original_columns:
            if col in used_columns:
                continue
            col_norm = _normalize_column_name(col)
            if col_norm in ALIAS_NORMALIZED[target_col]:
                rename_mapping[col] = target_col
                used_columns.add(col)
                break

    # 第二轮：做“轻微差异”模糊匹配（阈值适中，避免错映射）
    for target_col in REQUIRED_COLUMNS:
        if target_col in rename_mapping.values():
            continue

        best_col = None
        best_score = 0.0
        candidate_aliases = list(ALIAS_NORMALIZED[target_col])

        for col in original_columns:
            if col in used_columns:
                continue
            col_norm = _normalize_column_name(col)
            score = max(
                difflib.SequenceMatcher(a=col_norm, b=alias).ratio()
                for alias in candidate_aliases
            )
            if score > best_score:
                best_score = score
                best_col = col

        if best_col is not None and best_score >= 0.64:
            rename_mapping[best_col] = target_col
            used_columns.add(best_col)

    mapped_df = raw_df.rename(columns=rename_mapping)

    missing = [col for col in REQUIRED_COLUMNS if col not in mapped_df.columns]
    if missing:
        raise KeyError(
            "缺少关键列，无法继续清洗。"
            f"\n缺失列：{missing}"
            f"\n当前列：{original_columns}"
        )

    # 只保留竞赛当前阶段要求的4列，减少后续噪声干扰
    cleaned_df = mapped_df[REQUIRED_COLUMNS].copy()
    return cleaned_df, rename_mapping


def normalize_comment_text(text: object) -> str:
    """规范化评论文本，不破坏核心语义与情绪表达。"""
    if pd.isna(text):
        return ""

    # 1) 统一字符宽度（如全角/半角），避免“同字不同码”
    normalized = unicodedata.normalize("NFKC", str(text))
    # 2) 去掉零宽字符/BOM 等无意义不可见字符
    normalized = RE_ZERO_WIDTH.sub("", normalized)
    # 3) 统一换行、制表为空格
    normalized = normalized.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    # 4) 合并多空格并去首尾空格
    normalized = RE_MULTI_SPACE.sub(" ", normalized).strip()
    # 5) 去除无意义特殊字符，尽量保留有效语义符号
    normalized = RE_REMOVE_MEANINGLESS.sub("", normalized)
    # 6) 再次收敛空格，避免删除字符后留下多余空白
    normalized = RE_MULTI_SPACE.sub(" ", normalized).strip()
    return normalized


def is_invalid_comment_text(text: str) -> bool:
    """判断文本是否属于纯符号/乱码等无效内容。"""
    if text == "":
        return True

    # 出现替换字符，通常表示编码异常
    if "�" in text:
        return True

    # 若完全没有中文/英文/数字/emoji 等“语义承载字符”，判为纯符号
    if RE_MEANINGFUL_CHAR.search(text) is None:
        return True

    # 若异常字符占比过高，判为乱码类文本
    invalid_char_count = sum(
        1 for ch in text if RE_ALLOWED_SINGLE_CHAR.match(ch) is None
    )
    if len(text) >= 6 and invalid_char_count / len(text) >= 0.30:
        return True

    return False


def _apply_filter(
    df: pd.DataFrame, mask: pd.Series, reason: str, stats: Dict[str, int]
) -> pd.DataFrame:
    """按掩码删除记录并更新统计计数。"""
    removed_count = int(mask.sum())
    stats[reason] = removed_count
    return df.loc[~mask].copy()


def clean_comment_column(df: pd.DataFrame, stats: Dict[str, int]) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """执行评论文本清洗、过滤和去重。"""
    # 先统一做文本清洗，后续所有规则基于清洗后的文本判断
    df["评论文本"] = df["评论文本"].apply(normalize_comment_text)

    # 4) 删除评论文本为空
    mask_empty = df["评论文本"].eq("")
    df = _apply_filter(df, mask_empty, "删除_评论文本为空", stats)

    # 5) 删除去除空格后长度小于 3
    text_len_without_space = df["评论文本"].str.replace(r"\s+", "", regex=True).str.len()
    mask_short = text_len_without_space < 3
    df = _apply_filter(df, mask_short, "删除_评论文本长度小于3", stats)

    # 6) 删除纯符号、乱码类文本（纯空白已在上一步覆盖）
    mask_invalid = df["评论文本"].apply(is_invalid_comment_text)
    df = _apply_filter(df, mask_invalid, "删除_纯符号或乱码文本", stats)

    # 7) 删除完全重复记录（4列全部一致）
    before_full_dedup = len(df)
    mask_dup_all = df.duplicated(keep="first")
    df = _apply_filter(df, mask_dup_all, "删除_完全重复记录", stats)
    after_full_dedup = len(df)

    # 8) 按“评论文本”再次去重，保留第一条
    before_text_dedup = len(df)
    mask_dup_text = df.duplicated(subset=["评论文本"], keep="first")
    df = _apply_filter(df, mask_dup_text, "删除_按评论文本去重", stats)
    after_text_dedup = len(df)

    stats["去重前_完全重复"] = before_full_dedup
    stats["去重后_完全重复"] = after_full_dedup
    stats["去重前_文本去重"] = before_text_dedup
    stats["去重后_文本去重"] = after_text_dedup
    return df, stats


def clean_track_column(df: pd.DataFrame) -> pd.DataFrame:
    """清洗细分赛道字段。"""
    normalized_df = df.copy()
    track = normalized_df["细分赛道"].fillna("未知赛道").astype(str)
    normalized_df["细分赛道"] = track.apply(lambda x: RE_MULTI_SPACE.sub(" ", x).strip())
    return ensure_track_column(normalized_df, inplace=True)


def clean_time_column(df: pd.DataFrame, stats: Dict[str, int]) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """清洗时间字段，删除无法解析的记录，并派生时间维度字段。"""
    parsed_time = parse_datetime_series(df["评论时间"])
    invalid_time_mask = parsed_time.isna()
    invalid_time_count = int(invalid_time_mask.sum())
    stats["删除_无法解析时间"] = invalid_time_count

    # 16) 删除无法解析时间的记录
    df = df.loc[~invalid_time_mask].copy()
    parsed_time = parsed_time.loc[~invalid_time_mask]
    df["评论时间"] = parsed_time

    # 17) 新增字段：年、月、日、年月、星期
    calendar_df = build_calendar_columns(df["评论时间"])
    for column in calendar_df.columns:
        df[column] = calendar_df[column]

    # 18) 时间范围统计
    if df.empty:
        time_range = {"最早时间": "无有效时间", "最晚时间": "无有效时间"}
    else:
        time_range = {
            "最早时间": df["评论时间"].min().strftime("%Y-%m-%d %H:%M:%S"),
            "最晚时间": df["评论时间"].max().strftime("%Y-%m-%d %H:%M:%S"),
        }

    return df, time_range


def _series_distribution(series: pd.Series) -> Dict[str, int]:
    """把 value_counts 结果转为可读字典（空值统一显示为“空值”）。"""
    result: Dict[str, int] = {}
    for key, value in series.value_counts(dropna=False).items():
        display_key = "空值" if pd.isna(key) else str(key)
        result[display_key] = int(value)
    return result


def build_report_text(
    raw_count: int,
    final_count: int,
    stats: Dict[str, int],
    platform_distribution: Dict[str, int],
    platform_category_distribution: Dict[str, int],
    track_distribution: Dict[str, int],
    time_range: Dict[str, str],
    avg_text_length: float,
    column_mapping: Dict[str, str],
) -> str:
    """生成清洗报告文本内容。"""
    removed_total = raw_count - final_count

    lines = [
        "数据二次清洗报告",
        "=" * 40,
        "",
        "[一] 基本规模",
        f"- 原始数据量: {raw_count}",
        f"- 清洗后数据量: {final_count}",
        f"- 删除总条数: {removed_total}",
        "",
        "[二] 字段映射结果",
        f"- 列映射明细: {column_mapping}",
        "",
        "[三] 各类删除原因统计",
        f"- 评论文本为空: {stats.get('删除_评论文本为空', 0)}",
        f"- 评论文本长度<3: {stats.get('删除_评论文本长度小于3', 0)}",
        f"- 纯符号/乱码文本: {stats.get('删除_纯符号或乱码文本', 0)}",
        f"- 完全重复记录: {stats.get('删除_完全重复记录', 0)}",
        f"- 按评论文本去重: {stats.get('删除_按评论文本去重', 0)}",
        f"- 无法解析时间: {stats.get('删除_无法解析时间', 0)}",
        "",
        "[四] 去重前后对比",
        (
            "- 完全重复去重: "
            f"{stats.get('去重前_完全重复', 0)} -> {stats.get('去重后_完全重复', 0)}"
        ),
        (
            "- 评论文本去重: "
            f"{stats.get('去重前_文本去重', 0)} -> {stats.get('去重后_文本去重', 0)}"
        ),
        "",
        "[五] 平台分布",
        f"{platform_distribution}",
        "",
        "[六] 平台类别分布",
        f"{platform_category_distribution}",
        "",
        "[七] 赛道分布",
        f"{track_distribution}",
        "",
        "[八] 时间范围",
        f"- 最早时间: {time_range.get('最早时间', '无')}",
        f"- 最晚时间: {time_range.get('最晚时间', '无')}",
        "",
        "[九] 文本统计",
        f"- 平均文本长度: {avg_text_length:.2f}",
        "",
    ]
    return "\n".join(lines)


def save_outputs(df: pd.DataFrame, report_text: str) -> dict[str, Path | None]:
    """保存清洗后的 CSV、Excel 以及 txt 报告。"""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    saved_paths = save_standard_outputs(
        df,
        csv_path=OUTPUT_CSV,
        xlsx_path=OUTPUT_XLSX,
        parquet_path=COMMENTS_CLEAN_PARQUET,
        index=False,
    )
    write_text_utf8(OUTPUT_REPORT, report_text)
    return saved_paths


def run_data_cleaning(input_file: Path = INPUT_FILE) -> pd.DataFrame:
    """对原始评论数据执行完整二次清洗流程。"""
    ensure_directories()
    actual_input_file = resolve_raw_comments_file() if input_file == INPUT_FILE else input_file

    # 读取数据 + 字段检查与映射
    raw_df = load_raw_data(actual_input_file)
    raw_count = len(raw_df)
    df, column_mapping = validate_and_map_columns(raw_df)

    # 记录统计项
    stats: Dict[str, int] = {}

    # 评论文本清洗
    df, stats = clean_comment_column(df, stats)

    # 细分赛道清洗
    df = clean_track_column(df)

    # 时间清洗
    df, time_range = clean_time_column(df, stats)

    # 保留“平台”原始值，同时补充统一平台类别供后续模块直接复用
    df = ensure_platform_category_column(df, inplace=True)

    # 统计平台原始值 / 平台类别 / 赛道分布
    platform_distribution = _series_distribution(df["平台"])
    platform_category_distribution = _series_distribution(df["平台类别"])
    track_distribution = _series_distribution(df["细分赛道"])

    # 平均文本长度
    avg_text_length = (
        float(df["评论文本"].str.len().mean()) if not df.empty else 0.0
    )

    # 生成并保存报告
    report_text = build_report_text(
        raw_count=raw_count,
        final_count=len(df),
        stats=stats,
        platform_distribution=platform_distribution,
        platform_category_distribution=platform_category_distribution,
        track_distribution=track_distribution,
        time_range=time_range,
        avg_text_length=avg_text_length,
        column_mapping=column_mapping,
    )
    saved_paths = save_outputs(df, report_text)

    LOGGER.info("输入文件: %s", format_project_path(actual_input_file))
    LOGGER.info("原始数据量: %s", raw_count)
    LOGGER.info("清洗后数据量: %s", len(df))
    LOGGER.info("CSV 已保存: %s", format_project_path(saved_paths["csv"] or OUTPUT_CSV))
    LOGGER.info("Excel 已保存: %s", format_project_path(saved_paths["xlsx"] or OUTPUT_XLSX))
    if saved_paths["parquet"] is not None:
        LOGGER.info("Parquet 已保存: %s", format_project_path(saved_paths["parquet"]))
    LOGGER.info("报告已保存: %s", format_project_path(OUTPUT_REPORT))
    return df


def main() -> None:
    """脚本入口。"""
    try:
        run_data_cleaning()
    except Exception as exc:
        LOGGER.exception("运行失败: %s", exc)
        raise


if __name__ == "__main__":
    main()
