"""情绪标注样本准备脚本：为人工/大模型标注生成分层抽样样本。"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# 统一导入配置：同时兼容
# 1) python3 -m src.sentiment_label_prep
# 2) python3 src/sentiment_label_prep.py
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import COMMENTS_CLEAN_PARQUET, PROCESSED_DATA_DIR, REPORTS_DIR, ensure_directories, format_project_path
from src.utils.io_utils import load_tabular_data, save_csv_utf8
from src.utils.log_utils import get_logger
from src.utils.platform_utils import ensure_platform_category_column
from src.utils.track_utils import ensure_track_column, ordered_track_names, reindex_track_axis
from settings import GENERAL_SETTINGS, SAMPLING_SETTINGS

LOGGER = get_logger("sentiment_label_prep")


# =========================
# 1) 路径与常量配置
# =========================
INPUT_XLSX = PROCESSED_DATA_DIR / "comments_clean.xlsx"
INPUT_CSV = PROCESSED_DATA_DIR / "comments_clean.csv"

OUTPUT_SAMPLE_XLSX = PROCESSED_DATA_DIR / "sentiment_annotation_sample.xlsx"
OUTPUT_SAMPLE_CSV = PROCESSED_DATA_DIR / "sentiment_annotation_sample.csv"
OUTPUT_REPORT = REPORTS_DIR / "sentiment_label_prep_report.txt"

REQUIRED_COLUMNS = ["平台", "评论时间", "细分赛道", "评论文本", "年", "月", "日", "年月", "星期"]
STRATA_COLUMNS = ["平台类别", "细分赛道"]

# 输出字段（按需求固定顺序）
ANNOTATION_OUTPUT_COLUMNS = [
    "样本ID",
    "平台",
    "平台类别",
    "评论时间",
    "细分赛道",
    "评论文本",
    "情绪标签",
    "置信度",
    "标注理由",
    "人工复核",
    "备注",
]


@dataclass
class SamplingConfig:
    """抽样配置。"""

    total_sample_size: int = SAMPLING_SETTINGS.total_sample_size
    random_state: int = GENERAL_SETTINGS.random_seed


def load_clean_data() -> Tuple[pd.DataFrame, Path]:
    """读取清洗后数据：优先 Excel，不存在则回退 CSV。"""
    return load_tabular_data(
        INPUT_XLSX,
        INPUT_CSV,
        "未找到清洗后数据文件：",
        parquet_path=COMMENTS_CLEAN_PARQUET,
    )


def validate_columns(df: pd.DataFrame) -> None:
    """检查输入字段是否满足脚本要求。"""
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise KeyError(
            "输入数据缺少关键字段，无法执行样本准备。"
            f"\n缺失字段：{missing_cols}"
            f"\n当前字段：{list(df.columns)}"
        )


def preprocess_data(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """数据预处理：文本清理 + 派生平台类别。"""
    df = raw_df.copy()
    df["评论文本"] = df["评论文本"].fillna("").astype(str).str.strip()

    # 去除空文本
    before_count = len(df)
    df = df[df["评论文本"] != ""].copy()
    removed_empty_text_count = before_count - len(df)

    # 临时新增平台类别（不改原始文件）
    df = ensure_platform_category_column(df, inplace=True)
    df = ensure_track_column(df, inplace=True)
    return df, removed_empty_text_count


def _allocate_sample_size_per_group(group_sizes: pd.Series, target_total: int) -> pd.Series:
    """
    根据各分层组规模分配抽样配额。

    分配规则：
    1) 非空分组优先保证覆盖；
    2) 剩余配额按组规模比例分配；
    3) 当某组容量不足时，将剩余配额转移到其他分组。
    """
    if group_sizes.empty:
        return pd.Series(dtype="int64")

    total_rows = int(group_sizes.sum())
    if target_total >= total_rows:
        # 目标样本量大于总数据量时，直接全量保留
        return group_sizes.astype(int)

    group_count = len(group_sizes)
    allocation = pd.Series(0, index=group_sizes.index, dtype="int64")

    # Step 1: 覆盖优先（每组至少 1 条，前提是目标量足够）
    if target_total >= group_count:
        allocation[:] = 1
    else:
        # 极端场景：目标量小于分组数，只能优先覆盖大分组
        top_groups = group_sizes.sort_values(ascending=False).head(target_total).index
        allocation.loc[top_groups] = 1

    remaining = target_total - int(allocation.sum())
    if remaining <= 0:
        return allocation

    # Step 2: 按比例分配剩余名额
    capacity = group_sizes - allocation
    capacity = capacity.clip(lower=0)
    if int(capacity.sum()) == 0:
        return allocation

    # 用原始组规模作为比例权重（更稳定）
    weights = group_sizes.astype(float)
    weights_sum = float(weights.sum())
    if weights_sum <= 0:
        return allocation

    ideal_extra = remaining * (weights / weights_sum)
    floor_extra = np.floor(ideal_extra).astype(int)
    floor_extra = np.minimum(floor_extra, capacity).astype(int)

    allocation += floor_extra
    remaining_after_floor = target_total - int(allocation.sum())
    if remaining_after_floor <= 0:
        return allocation

    # Step 3: 处理小数余量（最大余数法 + 容量约束）
    fractional = (ideal_extra - np.floor(ideal_extra)).sort_values(ascending=False)

    for group_key in fractional.index:
        if remaining_after_floor <= 0:
            break
        if allocation.loc[group_key] < group_sizes.loc[group_key]:
            allocation.loc[group_key] += 1
            remaining_after_floor -= 1

    # 如果仍有剩余，再按容量从大到小补齐
    if remaining_after_floor > 0:
        capacity_left = (group_sizes - allocation).sort_values(ascending=False)
        for group_key, cap in capacity_left.items():
            if remaining_after_floor <= 0:
                break
            if cap <= 0:
                continue
            add_n = int(min(cap, remaining_after_floor))
            allocation.loc[group_key] += add_n
            remaining_after_floor -= add_n

    return allocation


def stratified_sample(
    df: pd.DataFrame,
    total_sample_size: int = 400,
    random_state: int = 42,
) -> pd.DataFrame:
    """按“平台类别 + 细分赛道”分层抽样。"""
    if df.empty:
        raise ValueError("输入数据为空，无法抽样。")

    if total_sample_size <= 0:
        raise ValueError("total_sample_size 必须大于 0。")

    group_sizes = df.groupby(STRATA_COLUMNS, dropna=False).size().sort_index()
    allocation = _allocate_sample_size_per_group(group_sizes, target_total=total_sample_size)

    sampled_parts: List[pd.DataFrame] = []
    for group_key, n_sample in allocation.items():
        if n_sample <= 0:
            continue

        platform_category, track = group_key
        group_df = df[
            (df["平台类别"] == platform_category)
            & (df["细分赛道"] == track)
        ]
        # 分组容量保护：防止 n 超过组大小
        n_actual = int(min(n_sample, len(group_df)))
        sampled = group_df.sample(n=n_actual, random_state=random_state)
        sampled_parts.append(sampled)

    if not sampled_parts:
        raise ValueError("未能抽取任何样本，请检查输入数据。")

    sampled_df = pd.concat(sampled_parts, ignore_index=True)

    # 打乱样本顺序（保持可复现）
    sampled_df = sampled_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    return sampled_df


def build_annotation_template(sampled_df: pd.DataFrame) -> pd.DataFrame:
    """构建情绪标注模板输出表。"""
    result = sampled_df.copy().reset_index(drop=True)

    # 样本ID：S000001, S000002, ...
    result["样本ID"] = [f"S{i:06d}" for i in range(1, len(result) + 1)]

    # 先留空，供后续人工/大模型填写
    result["情绪标签"] = ""
    result["置信度"] = ""
    result["标注理由"] = ""
    result["人工复核"] = ""
    result["备注"] = ""

    return result[ANNOTATION_OUTPUT_COLUMNS].copy()


def _series_to_pretty_lines(title: str, series: pd.Series) -> List[str]:
    """把分布统计转成多行文本。"""
    lines = [title]
    if series.empty:
        lines.append("- 无数据")
        return lines
    for key, val in series.items():
        lines.append(f"- {key}: {int(val)}")
    return lines


def _coverage_table(df: pd.DataFrame) -> pd.DataFrame:
    """计算“平台类别 × 细分赛道”覆盖矩阵（计数）。"""
    coverage = pd.crosstab(df["平台类别"], df["细分赛道"])
    return reindex_track_axis(coverage, axis="columns", fill_value=0)


def build_report_text(
    source_file: Path,
    raw_count: int,
    cleaned_count: int,
    sampled_count: int,
    removed_empty_text_count: int,
    total_sample_size: int,
    random_state: int,
    before_platform_dist: pd.Series,
    after_platform_dist: pd.Series,
    before_track_dist: pd.Series,
    after_track_dist: pd.Series,
    before_coverage: pd.DataFrame,
    after_coverage: pd.DataFrame,
) -> str:
    """生成抽样报告文本。"""
    lines: List[str] = []
    lines.append("情绪标注样本准备报告")
    lines.append("=" * 50)
    lines.append("")
    lines.append("[一] 输入与抽样配置")
    lines.append(f"- 输入文件: {format_project_path(source_file)}")
    lines.append(f"- 原始数据量: {raw_count}")
    lines.append(f"- 去除空文本后数据量: {cleaned_count}")
    lines.append(f"- 去除空文本数量: {removed_empty_text_count}")
    lines.append(f"- 目标抽样量: {total_sample_size}")
    lines.append(f"- 实际抽样量: {sampled_count}")
    lines.append(f"- random_state: {random_state}")
    lines.append("")

    lines.extend(_series_to_pretty_lines("[二] 抽样前平台类别分布", before_platform_dist))
    lines.append("")
    lines.extend(_series_to_pretty_lines("[三] 抽样后平台类别分布", after_platform_dist))
    lines.append("")
    lines.extend(_series_to_pretty_lines("[四] 抽样前赛道分布", before_track_dist))
    lines.append("")
    lines.extend(_series_to_pretty_lines("[五] 抽样后赛道分布", after_track_dist))
    lines.append("")

    lines.append("[六] 平台类别 × 赛道 覆盖情况（抽样前）")
    if before_coverage.empty:
        lines.append("- 无数据")
    else:
        lines.append(before_coverage.to_string())
    lines.append("")

    lines.append("[七] 平台类别 × 赛道 覆盖情况（抽样后）")
    if after_coverage.empty:
        lines.append("- 无数据")
    else:
        lines.append(after_coverage.to_string())
    lines.append("")

    lines.append("[八] 输出文件")
    lines.append(f"- 标注样本 Excel: {format_project_path(OUTPUT_SAMPLE_XLSX)}")
    lines.append(f"- 标注样本 CSV: {format_project_path(OUTPUT_SAMPLE_CSV)}")
    lines.append(f"- 抽样报告: {format_project_path(OUTPUT_REPORT)}")
    lines.append("")

    return "\n".join(lines)


def save_outputs(annotation_df: pd.DataFrame, report_text: str) -> None:
    """保存标注样本和文本报告。"""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    annotation_df.to_excel(OUTPUT_SAMPLE_XLSX, index=False)
    save_csv_utf8(annotation_df, OUTPUT_SAMPLE_CSV, index=False)
    OUTPUT_REPORT.write_text(report_text, encoding="utf-8")


def run_sentiment_label_prep(
    total_sample_size: int = 400,
    random_state: int = 42,
) -> pd.DataFrame:
    """执行情绪标注样本准备主流程。"""
    ensure_directories()

    raw_df, source_file = load_clean_data()
    validate_columns(raw_df)

    raw_count = len(raw_df)
    working_df, removed_empty_text_count = preprocess_data(raw_df)
    cleaned_count = len(working_df)
    if cleaned_count == 0:
        raise ValueError("去除空文本后数据为空，无法进行抽样。")

    # 抽样前统计
    before_platform_dist = working_df["平台类别"].value_counts().sort_values(ascending=False)
    before_track_dist = working_df["细分赛道"].value_counts()
    before_track_dist = before_track_dist.reindex(ordered_track_names(before_track_dist.index), fill_value=0)
    before_coverage = _coverage_table(working_df)

    sampled_df = stratified_sample(
        df=working_df,
        total_sample_size=total_sample_size,
        random_state=random_state,
    )
    sampled_count = len(sampled_df)

    # 抽样后统计
    after_platform_dist = sampled_df["平台类别"].value_counts().sort_values(ascending=False)
    after_track_dist = sampled_df["细分赛道"].value_counts()
    after_track_dist = after_track_dist.reindex(ordered_track_names(after_track_dist.index), fill_value=0)
    after_coverage = _coverage_table(sampled_df)

    # 构建标注模板并保存
    annotation_df = build_annotation_template(sampled_df)

    report_text = build_report_text(
        source_file=source_file,
        raw_count=raw_count,
        cleaned_count=cleaned_count,
        sampled_count=sampled_count,
        removed_empty_text_count=removed_empty_text_count,
        total_sample_size=total_sample_size,
        random_state=random_state,
        before_platform_dist=before_platform_dist,
        after_platform_dist=after_platform_dist,
        before_track_dist=before_track_dist,
        after_track_dist=after_track_dist,
        before_coverage=before_coverage,
        after_coverage=after_coverage,
    )
    save_outputs(annotation_df, report_text)

    LOGGER.info("输入文件: %s", format_project_path(source_file))
    LOGGER.info("原始数据量: %s", raw_count)
    LOGGER.info("去除空文本后: %s", cleaned_count)
    LOGGER.info("实际抽样量: %s", sampled_count)
    LOGGER.info("标注样本已保存: %s", format_project_path(OUTPUT_SAMPLE_XLSX))
    LOGGER.info("标注样本已保存: %s", format_project_path(OUTPUT_SAMPLE_CSV))
    LOGGER.info("报告已保存: %s", format_project_path(OUTPUT_REPORT))
    return annotation_df


def parse_args() -> SamplingConfig:
    """解析命令行参数，便于在不改代码情况下调整抽样配置。"""
    parser = argparse.ArgumentParser(
        description="为情绪标注准备分层抽样样本（平台类别 + 细分赛道）。"
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=400,
        help="目标总抽样量，默认 400。",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="随机种子，默认 42，用于保证可复现。",
    )
    args = parser.parse_args()
    return SamplingConfig(total_sample_size=args.sample_size, random_state=args.random_state)


def main() -> None:
    """脚本入口。"""
    config = parse_args()
    try:
        run_sentiment_label_prep(
            total_sample_size=config.total_sample_size,
            random_state=config.random_state,
        )
    except Exception as exc:
        LOGGER.exception("运行失败: %s", exc)
        raise


if __name__ == "__main__":
    main()
