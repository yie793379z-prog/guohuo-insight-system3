"""情绪结果分析脚本：输出统计表、图表、文本样本与自动化分析报告。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.io_utils import load_tabular_data, save_csv_utf8, write_text_utf8
from src.utils.platform_utils import (
    PLATFORM_CATEGORY_ORDER as PLATFORM_ORDER,
    ensure_platform_category_column,
)
from src.utils.plot_utils import configure_matplotlib_environment, setup_matplotlib_chinese_font
from src.utils.track_utils import ensure_track_column, ordered_track_names, reindex_track_axis
from src.utils.time_utils import WEEKDAY_ORDER, month_key_from_datetime, parse_datetime_series

configure_matplotlib_environment(use_agg=True)

try:
    import pandas as pd
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError("缺少 pandas 依赖，请先执行：pip install pandas") from exc

try:
    import numpy as np
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError("缺少 numpy 依赖，请先执行：pip install numpy") from exc

try:
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError("缺少 matplotlib 依赖，请先执行：pip install matplotlib") from exc

from config import (
    COMMENTS_WITH_SENTIMENT_PARQUET,
    COMMENTS_WITH_SENTIMENT_CSV,
    COMMENTS_WITH_SENTIMENT_XLSX,
    FIGURES_DIR,
    OUTPUTS_DIR,
    REPORTS_DIR,
    ensure_directories,
    format_project_path,
)
from src.utils.log_utils import get_logger

LOGGER = get_logger("sentiment_analysis_report")


# =========================
# 1) 路径与常量配置
# =========================
INPUT_XLSX = COMMENTS_WITH_SENTIMENT_XLSX
INPUT_CSV = COMMENTS_WITH_SENTIMENT_CSV

TABLES_DIR = OUTPUTS_DIR / "tables"
ANALYSIS_REPORT_FILE = REPORTS_DIR / "sentiment_analysis_report.txt"
CASE_SAMPLE_FILE = REPORTS_DIR / "sentiment_case_samples.txt"

SENTIMENT_ORDER = ["正向", "中性", "负向"]
SENTIMENT_COLORS = {
    "正向": "#2ca25f",
    "中性": "#fdbb84",
    "负向": "#de2d26",
    "未知": "#756bb1",
}

COLUMN_ALIASES = {
    "平台": ["平台", "platform"],
    "评论时间": ["评论时间", "时间", "评论日期", "date", "datetime"],
    "细分赛道": ["细分赛道", "赛道", "品类", "track", "category"],
    "评论文本": ["评论文本", "评论内容", "内容", "text", "comment", "review"],
    "情绪标签": ["情绪标签", "情感标签", "sentiment", "label", "sentiment_label"],
    "情绪预测置信度": ["情绪预测置信度", "置信度", "confidence", "score", "probability"],
}

REQUIRED_COLUMNS = ["平台", "评论时间", "细分赛道", "评论文本", "情绪标签", "情绪预测置信度"]

EN_SENTIMENT_TO_CN = {
    "positive": "正向",
    "neutral": "中性",
    "negative": "负向",
}


def ensure_output_dirs() -> None:
    """创建脚本运行需要的输出目录。"""
    ensure_directories()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)


def load_input_data() -> Tuple[pd.DataFrame, Path]:
    """读取输入文件：优先 xlsx，不存在则回退 csv。"""
    return load_tabular_data(
        INPUT_XLSX,
        INPUT_CSV,
        "未找到情绪结果数据文件：",
        parquet_path=COMMENTS_WITH_SENTIMENT_PARQUET,
    )


def find_first_existing_column(df: pd.DataFrame, candidates: List[str]) -> str | None:
    """在候选字段中返回第一个真实存在的列名。"""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def align_columns(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    字段标准化：
    - 允许列名轻微差异（如 confidence -> 情绪预测置信度）
    - 统一重命名到标准中文字段，便于后续分析函数共用
    """
    df = raw_df.copy()
    rename_map: Dict[str, str] = {}

    for standard_col, aliases in COLUMN_ALIASES.items():
        hit = find_first_existing_column(df, aliases)
        if hit is not None:
            rename_map[hit] = standard_col

    if rename_map:
        df = df.rename(columns=rename_map)

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise KeyError(
            "输入数据缺少关键字段，无法生成情绪分析报告。"
            f"\n缺失字段：{missing}"
            f"\n当前字段：{list(df.columns)}"
        )
    return df


def normalize_sentiment_label(value: object) -> str:
    """
    情绪标签标准化：
    - 英文标签映射为中文：positive/neutral/negative -> 正向/中性/负向
    - 保留已是中文的标准值
    - 常见同义词映射
    """
    if pd.isna(value):
        return "未知"

    text = str(value).strip()
    if not text:
        return "未知"

    lowered = text.lower()
    if lowered in EN_SENTIMENT_TO_CN:
        return EN_SENTIMENT_TO_CN[lowered]

    if text in {"正向", "中性", "负向"}:
        return text
    if text in {"正面", "积极"}:
        return "正向"
    if text in {"中立"}:
        return "中性"
    if text in {"负面", "消极"}:
        return "负向"

    # 不认识的标签保留原值，便于后续排查
    return text


def prepare_analysis_df(df: pd.DataFrame) -> pd.DataFrame:
    """构造分析用临时数据，不修改原始输入文件。"""
    temp_df = df.copy()

    # 保证文本字段可参与长度统计和样本输出
    temp_df["评论文本"] = temp_df["评论文本"].fillna("").astype(str)
    temp_df["文本长度"] = temp_df["评论文本"].str.len()

    # 平台类别：统一映射与归一化
    temp_df = ensure_platform_category_column(temp_df, inplace=True)
    temp_df = ensure_track_column(temp_df, inplace=True)

    # 英文情绪标签映射到中文
    temp_df["情绪标签_中文"] = temp_df["情绪标签"].apply(normalize_sentiment_label)

    # 置信度转数值，非数值部分自动记为 NaN
    temp_df["情绪预测置信度"] = pd.to_numeric(temp_df["情绪预测置信度"], errors="coerce")

    # 时间字段重新解析，生成可排序“年月”
    temp_df["评论时间_解析"] = parse_datetime_series(temp_df["评论时间"])
    temp_df["年月_排序"] = month_key_from_datetime(temp_df["评论时间_解析"])

    return temp_df


def ordered_sentiment_columns(columns: List[str]) -> List[str]:
    """把情绪列按“正向-中性-负向-其他”排序。"""
    col_set = list(columns)
    base = [c for c in SENTIMENT_ORDER if c in col_set]
    tail = [c for c in col_set if c not in base]
    return base + tail


def sort_month_index(df: pd.DataFrame) -> pd.DataFrame:
    """按年月字符串（YYYY-MM）进行稳定排序。"""
    if df.empty:
        return df
    temp = df.copy()
    temp["_month_dt"] = pd.to_datetime(temp.index.astype(str), format="%Y-%m", errors="coerce")
    temp = temp.sort_values("_month_dt")
    temp = temp.drop(columns=["_month_dt"])
    return temp


def save_table(df: pd.DataFrame, file_name: str, keep_index: bool = False) -> Path:
    """保存统计表到 outputs/tables。"""
    output_path = TABLES_DIR / file_name
    return save_csv_utf8(df, output_path, index=keep_index)


def compute_basic_stats(df: pd.DataFrame) -> Dict[str, object]:
    """计算全量情绪分布、占比和平均置信度。"""
    counts = df["情绪标签_中文"].value_counts(dropna=False)
    three_class_total = sum(int(counts.get(lbl, 0)) for lbl in SENTIMENT_ORDER)

    ratios = {}
    for label in ["负向", "正向", "中性"]:
        label_count = int(counts.get(label, 0))
        ratios[label] = (label_count / three_class_total) if three_class_total > 0 else 0.0

    avg_conf = float(df["情绪预测置信度"].mean(skipna=True)) if len(df) > 0 else float("nan")

    return {
        "counts": counts,
        "three_class_total": three_class_total,
        "ratios": ratios,
        "average_confidence": avg_conf,
    }


def build_cross_tables(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """构建交叉统计表。"""
    platform_sent = pd.crosstab(df["平台类别"], df["情绪标签_中文"])
    platform_sent = platform_sent.reindex(columns=ordered_sentiment_columns(list(platform_sent.columns)), fill_value=0)

    # 平台类别按预定义顺序 + 其他类别
    known_platforms = [p for p in PLATFORM_ORDER if p in platform_sent.index]
    other_platforms = [p for p in platform_sent.index if p not in known_platforms]
    platform_sent = platform_sent.reindex(known_platforms + other_platforms)

    track_sent = pd.crosstab(df["细分赛道"], df["情绪标签_中文"])
    track_sent = track_sent.reindex(columns=ordered_sentiment_columns(list(track_sent.columns)), fill_value=0)
    track_sent = reindex_track_axis(track_sent, axis="index", fill_value=0)

    triple = (
        df.groupby(["平台类别", "细分赛道", "情绪标签_中文"], dropna=False)
        .size()
        .reset_index(name="评论量")
        .sort_values("评论量", ascending=False)
    )
    triple_track_order = ordered_track_names(triple["细分赛道"].dropna().astype(str).tolist())
    triple["细分赛道"] = pd.Categorical(triple["细分赛道"], categories=triple_track_order, ordered=True)
    triple = triple.sort_values(["评论量", "平台类别", "细分赛道", "情绪标签_中文"], ascending=[False, True, True, True])
    triple["细分赛道"] = triple["细分赛道"].astype(str)

    return {
        "platform_sentiment": platform_sent,
        "track_sentiment": track_sent,
        "platform_track_sentiment": triple,
    }


def build_time_trend_tables(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """构建按月情绪趋势、按平台月度趋势、按赛道月度趋势。"""
    valid_time_df = df[df["评论时间_解析"].notna()].copy()
    if valid_time_df.empty:
        empty_df = pd.DataFrame()
        return {
            "monthly_sentiment_count": empty_df,
            "monthly_sentiment_ratio": empty_df,
            "monthly_platform_sentiment": empty_df,
            "monthly_track_sentiment": empty_df,
        }

    monthly_sentiment_count = pd.crosstab(valid_time_df["年月_排序"], valid_time_df["情绪标签_中文"])
    monthly_sentiment_count = monthly_sentiment_count.reindex(
        columns=ordered_sentiment_columns(list(monthly_sentiment_count.columns)),
        fill_value=0,
    )
    monthly_sentiment_count = sort_month_index(monthly_sentiment_count)

    monthly_sum = monthly_sentiment_count.sum(axis=1).replace(0, np.nan)
    monthly_sentiment_ratio = monthly_sentiment_count.div(monthly_sum, axis=0).fillna(0.0)

    monthly_platform_sentiment = (
        valid_time_df.groupby(["年月_排序", "平台类别", "情绪标签_中文"], dropna=False)
        .size()
        .reset_index(name="评论量")
    )
    monthly_platform_sentiment["_month_dt"] = pd.to_datetime(
        monthly_platform_sentiment["年月_排序"], format="%Y-%m", errors="coerce"
    )
    monthly_platform_sentiment = monthly_platform_sentiment.sort_values(
        ["_month_dt", "平台类别", "情绪标签_中文"]
    ).drop(columns=["_month_dt"])

    monthly_track_sentiment = (
        valid_time_df.groupby(["年月_排序", "细分赛道", "情绪标签_中文"], dropna=False)
        .size()
        .reset_index(name="评论量")
    )
    monthly_track_sentiment["_month_dt"] = pd.to_datetime(
        monthly_track_sentiment["年月_排序"], format="%Y-%m", errors="coerce"
    )
    monthly_track_order = ordered_track_names(monthly_track_sentiment["细分赛道"].dropna().astype(str).tolist())
    monthly_track_sentiment["细分赛道"] = pd.Categorical(
        monthly_track_sentiment["细分赛道"],
        categories=monthly_track_order,
        ordered=True,
    )
    monthly_track_sentiment = monthly_track_sentiment.sort_values(
        ["_month_dt", "细分赛道", "情绪标签_中文"]
    ).drop(columns=["_month_dt"])
    monthly_track_sentiment["细分赛道"] = monthly_track_sentiment["细分赛道"].astype(str)

    return {
        "monthly_sentiment_count": monthly_sentiment_count,
        "monthly_sentiment_ratio": monthly_sentiment_ratio,
        "monthly_platform_sentiment": monthly_platform_sentiment,
        "monthly_track_sentiment": monthly_track_sentiment,
    }


def plot_overall_sentiment_bar(sentiment_counts: pd.Series, output_path: Path) -> None:
    """绘制全量情绪分布柱状图。"""
    all_labels = ordered_sentiment_columns(list(sentiment_counts.index))
    plot_counts = sentiment_counts.reindex(all_labels, fill_value=0)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        plot_counts.index,
        plot_counts.values,
        color=[SENTIMENT_COLORS.get(lbl, "#6baed6") for lbl in plot_counts.index],
        edgecolor="white",
        linewidth=0.8,
    )
    ax.set_title("全量情绪分布", fontsize=14)
    ax.set_xlabel("情绪标签")
    ax.set_ylabel("评论量")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height, f"{int(height)}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_stacked_bar(table: pd.DataFrame, title: str, output_path: Path, xlabel: str, ylabel: str = "评论量") -> None:
    """绘制堆叠柱状图（平台/赛道情绪分布）。"""
    if table.empty:
        return

    ordered_cols = ordered_sentiment_columns(list(table.columns))
    plot_df = table.reindex(columns=ordered_cols, fill_value=0)

    fig, ax = plt.subplots(figsize=(12, 6))
    plot_df.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=[SENTIMENT_COLORS.get(c, "#9ecae1") for c in plot_df.columns],
        width=0.8,
    )
    ax.set_title(title, fontsize=14)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(title="情绪标签", frameon=False)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_monthly_negative_ratio(monthly_ratio_df: pd.DataFrame, output_path: Path) -> None:
    """绘制月度负向占比趋势图。"""
    if monthly_ratio_df.empty:
        return

    values = monthly_ratio_df["负向"] if "负向" in monthly_ratio_df.columns else pd.Series(0, index=monthly_ratio_df.index)
    x_labels = [str(x) for x in monthly_ratio_df.index]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x_labels, values.values, marker="o", color=SENTIMENT_COLORS["负向"], linewidth=2)
    ax.fill_between(x_labels, values.values, color=SENTIMENT_COLORS["负向"], alpha=0.12)
    ax.set_title("月度负向占比趋势", fontsize=14)
    ax.set_xlabel("年月")
    ax.set_ylabel("负向占比")
    ax.set_ylim(0, max(0.05, min(1.0, float(values.max()) * 1.2 if len(values) else 0.05)))
    ax.grid(alpha=0.25, linestyle="--")
    plt.xticks(rotation=40, ha="right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_heatmap(table: pd.DataFrame, title: str, output_path: Path) -> None:
    """绘制热力图，并在单元格中标注计数。"""
    if table.empty:
        return

    plot_df = table.copy()
    plot_df = plot_df.reindex(columns=ordered_sentiment_columns(list(plot_df.columns)), fill_value=0)

    fig_w = max(8, 1.0 * len(plot_df.columns) + 4)
    fig_h = max(5, 0.55 * len(plot_df.index) + 3)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    matrix = plot_df.values
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")

    ax.set_title(title, fontsize=14)
    ax.set_xticks(range(len(plot_df.columns)))
    ax.set_xticklabels(plot_df.columns, fontsize=10)
    ax.set_yticks(range(len(plot_df.index)))
    ax.set_yticklabels(plot_df.index, fontsize=10)

    # 在热力图每个格子里显示具体数值，便于竞赛报告直接引用
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center", color="black", fontsize=9)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("评论量", rotation=270, labelpad=15)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_all_tables(
    basic_stats: Dict[str, object],
    cross_tables: Dict[str, pd.DataFrame],
    trend_tables: Dict[str, pd.DataFrame],
) -> Dict[str, Path]:
    """保存所有统计表。"""
    table_paths: Dict[str, Path] = {}

    overall_df = (
        basic_stats["counts"]
        .rename_axis("情绪标签")
        .reset_index(name="评论量")
    )
    table_paths["overall_sentiment"] = save_table(overall_df, "sentiment_overall_distribution.csv", keep_index=False)

    table_paths["platform_sentiment"] = save_table(
        cross_tables["platform_sentiment"], "platform_sentiment_crosstab.csv", keep_index=True
    )
    table_paths["track_sentiment"] = save_table(
        cross_tables["track_sentiment"], "track_sentiment_crosstab.csv", keep_index=True
    )
    table_paths["platform_track_sentiment"] = save_table(
        cross_tables["platform_track_sentiment"], "platform_track_sentiment_key_combos.csv", keep_index=False
    )

    table_paths["monthly_sentiment_count"] = save_table(
        trend_tables["monthly_sentiment_count"], "monthly_sentiment_trend_counts.csv", keep_index=True
    )
    table_paths["monthly_sentiment_ratio"] = save_table(
        trend_tables["monthly_sentiment_ratio"], "monthly_sentiment_trend_ratios.csv", keep_index=True
    )
    table_paths["monthly_platform_sentiment"] = save_table(
        trend_tables["monthly_platform_sentiment"], "monthly_platform_sentiment_trend.csv", keep_index=False
    )
    table_paths["monthly_track_sentiment"] = save_table(
        trend_tables["monthly_track_sentiment"], "monthly_track_sentiment_trend.csv", keep_index=False
    )

    return table_paths


def save_all_figures(
    basic_stats: Dict[str, object],
    cross_tables: Dict[str, pd.DataFrame],
    trend_tables: Dict[str, pd.DataFrame],
) -> Dict[str, Path]:
    """保存所有要求的图表。"""
    figure_paths: Dict[str, Path] = {}

    figure_paths["overall_bar"] = FIGURES_DIR / "sentiment_overall_distribution_bar.png"
    plot_overall_sentiment_bar(basic_stats["counts"], figure_paths["overall_bar"])

    figure_paths["platform_stacked"] = FIGURES_DIR / "platform_sentiment_stacked_bar.png"
    plot_stacked_bar(
        table=cross_tables["platform_sentiment"],
        title="平台类别情绪分布（堆叠）",
        output_path=figure_paths["platform_stacked"],
        xlabel="平台类别",
    )

    figure_paths["track_stacked"] = FIGURES_DIR / "track_sentiment_stacked_bar.png"
    plot_stacked_bar(
        table=cross_tables["track_sentiment"],
        title="细分赛道情绪分布（堆叠）",
        output_path=figure_paths["track_stacked"],
        xlabel="细分赛道",
    )

    figure_paths["monthly_negative_trend"] = FIGURES_DIR / "monthly_negative_ratio_trend.png"
    plot_monthly_negative_ratio(trend_tables["monthly_sentiment_ratio"], figure_paths["monthly_negative_trend"])

    figure_paths["platform_heatmap"] = FIGURES_DIR / "platform_sentiment_heatmap.png"
    plot_heatmap(
        table=cross_tables["platform_sentiment"],
        title="平台类别 × 情绪标签 热力图",
        output_path=figure_paths["platform_heatmap"],
    )

    figure_paths["track_heatmap"] = FIGURES_DIR / "track_sentiment_heatmap.png"
    plot_heatmap(
        table=cross_tables["track_sentiment"],
        title="细分赛道 × 情绪标签 热力图",
        output_path=figure_paths["track_heatmap"],
    )

    return figure_paths


def truncate_text(text: str, max_len: int = 120) -> str:
    """缩短过长文本，便于报告阅读。"""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def select_typical_samples(df: pd.DataFrame, label: str, top_n: int = 20) -> pd.DataFrame:
    """选择每个情绪类别的典型样本（优先高置信度）。"""
    subset = df[df["情绪标签_中文"] == label].copy()
    if subset.empty:
        return subset

    # 排序策略：先看置信度是否缺失，再按置信度降序，最后按文本长度降序
    subset["_conf_missing"] = subset["情绪预测置信度"].isna()
    subset = subset.sort_values(
        by=["_conf_missing", "情绪预测置信度", "文本长度"],
        ascending=[True, False, False],
    )
    subset = subset.drop(columns=["_conf_missing"])
    return subset.head(top_n)


def save_case_samples(df: pd.DataFrame, output_path: Path) -> Path:
    """
    输出文本样本文件：
    1) 每个情绪类别典型样本 20 条
    2) 每个平台类别下负向评论 Top 样本
    """
    lines: List[str] = []
    lines.append("情绪样本案例文件")
    lines.append("=" * 60)
    lines.append(f"总样本量：{len(df)}")
    lines.append("")

    # 1) 每个情绪类别典型样本
    for label in SENTIMENT_ORDER:
        sample_df = select_typical_samples(df, label=label, top_n=20)
        lines.append(f"[{label}] 典型样本（共 {len(sample_df)} 条）")
        lines.append("-" * 60)
        if sample_df.empty:
            lines.append("无可用样本")
            lines.append("")
            continue

        for idx, (_, row) in enumerate(sample_df.iterrows(), start=1):
            time_str = row["评论时间_解析"].strftime("%Y-%m-%d") if pd.notna(row["评论时间_解析"]) else str(row["评论时间"])
            conf_val = row["情绪预测置信度"]
            conf_str = f"{conf_val:.3f}" if pd.notna(conf_val) else "NA"
            lines.append(
                f"{idx:02d}. [{row['平台类别']} | {row['细分赛道']} | {time_str} | 置信度={conf_str}] "
                f"{truncate_text(str(row['评论文本']))}"
            )
        lines.append("")

    # 2) 每个平台类别下负向评论 Top 样本（默认每个平台 10 条）
    negative_df = df[df["情绪标签_中文"] == "负向"].copy()
    lines.append("[各平台类别负向评论 Top 样本]")
    lines.append("-" * 60)
    if negative_df.empty:
        lines.append("无负向样本")
        lines.append("")
    else:
        platform_list = list(negative_df["平台类别"].dropna().astype(str).unique())
        # 按预定义顺序输出，未在预定义中的平台放最后
        ordered_platforms = [p for p in PLATFORM_ORDER if p in platform_list]
        ordered_platforms += [p for p in platform_list if p not in ordered_platforms]

        for platform in ordered_platforms:
            platform_neg = negative_df[negative_df["平台类别"] == platform].copy()
            if platform_neg.empty:
                continue
            platform_neg["_conf_missing"] = platform_neg["情绪预测置信度"].isna()
            platform_neg = platform_neg.sort_values(
                by=["_conf_missing", "情绪预测置信度", "文本长度"],
                ascending=[True, False, False],
            ).drop(columns=["_conf_missing"])

            top_df = platform_neg.head(10)
            lines.append(f"{platform}（Top {len(top_df)}）")
            for idx, (_, row) in enumerate(top_df.iterrows(), start=1):
                time_str = row["评论时间_解析"].strftime("%Y-%m-%d") if pd.notna(row["评论时间_解析"]) else str(row["评论时间"])
                conf_val = row["情绪预测置信度"]
                conf_str = f"{conf_val:.3f}" if pd.notna(conf_val) else "NA"
                lines.append(
                    f"  {idx:02d}. [{row['细分赛道']} | {time_str} | 置信度={conf_str}] "
                    f"{truncate_text(str(row['评论文本']))}"
                )
            lines.append("")

    write_text_utf8(output_path, "\n".join(lines))
    return output_path


def calculate_negative_ratio_by_group(table: pd.DataFrame) -> pd.Series:
    """从交叉表中计算每个分组的负向占比。"""
    if table.empty:
        return pd.Series(dtype=float)

    base_cols = [c for c in SENTIMENT_ORDER if c in table.columns]
    if not base_cols:
        return pd.Series(0.0, index=table.index)

    base = table[base_cols]
    denominator = base.sum(axis=1).replace(0, np.nan)
    negative = base["负向"] if "负向" in base.columns else 0.0
    return (negative / denominator).fillna(0.0)


def build_analysis_report_text(
    input_path: Path,
    font_name: str,
    df: pd.DataFrame,
    basic_stats: Dict[str, object],
    cross_tables: Dict[str, pd.DataFrame],
    trend_tables: Dict[str, pd.DataFrame],
    table_paths: Dict[str, Path],
    figure_paths: Dict[str, Path],
    case_file_path: Path,
) -> str:
    """基于统计结果自动生成文本分析报告。"""
    lines: List[str] = []
    lines.append("情绪分析报告")
    lines.append("=" * 70)
    lines.append(f"输入文件：{format_project_path(input_path)}")
    lines.append(f"总样本量：{len(df)}")
    lines.append(f"有效时间样本量：{int(df['评论时间_解析'].notna().sum())}")
    lines.append(f"中文字体配置：{font_name}")
    lines.append("")

    # 1) 整体情绪格局
    counts: pd.Series = basic_stats["counts"]
    lines.append("一、整体情绪格局")
    for label in ordered_sentiment_columns(list(counts.index)):
        lines.append(f"- {label}：{int(counts.get(label, 0))} 条")

    neg_ratio = basic_stats["ratios"]["负向"] * 100
    pos_ratio = basic_stats["ratios"]["正向"] * 100
    neu_ratio = basic_stats["ratios"]["中性"] * 100
    avg_conf = basic_stats["average_confidence"]
    avg_conf_str = f"{avg_conf:.4f}" if pd.notna(avg_conf) else "NA"

    dominant_label = counts.idxmax() if len(counts) > 0 else "未知"
    lines.append(
        f"- 三分类占比：正向 {pos_ratio:.2f}%，中性 {neu_ratio:.2f}%，负向 {neg_ratio:.2f}%"
    )
    lines.append(f"- 主导情绪：{dominant_label}")
    lines.append(f"- 平均预测置信度：{avg_conf_str}")
    lines.append("")

    # 2) 各平台差异
    lines.append("二、各平台差异")
    platform_sent = cross_tables["platform_sentiment"]
    if platform_sent.empty:
        lines.append("- 无可用平台交叉数据。")
    else:
        platform_neg_ratio = calculate_negative_ratio_by_group(platform_sent).sort_values(ascending=False)
        high_platform = platform_neg_ratio.index[0]
        low_platform = platform_neg_ratio.index[-1]
        lines.append(
            f"- 负向占比最高平台：{high_platform}（{platform_neg_ratio.iloc[0] * 100:.2f}%）"
        )
        lines.append(
            f"- 负向占比最低平台：{low_platform}（{platform_neg_ratio.iloc[-1] * 100:.2f}%）"
        )
        lines.append("- 平台×情绪交叉表与热力图已输出，可用于平台侧口碑对比。")
    lines.append("")

    # 3) 各赛道差异
    lines.append("三、各赛道差异")
    track_sent = cross_tables["track_sentiment"]
    if track_sent.empty:
        lines.append("- 无可用赛道交叉数据。")
    else:
        track_neg_ratio = calculate_negative_ratio_by_group(track_sent).sort_values(ascending=False)
        high_track = track_neg_ratio.index[0]
        lines.append(
            f"- 负向占比最高赛道：{high_track}（{track_neg_ratio.iloc[0] * 100:.2f}%）"
        )
        lines.append("- 赛道×情绪交叉表与热力图已输出，可用于赛道风险筛查。")
    lines.append("")

    # 4) 负向风险点（平台×赛道×情绪）
    lines.append("四、负向风险点")
    triple = cross_tables["platform_track_sentiment"]
    negative_triple = (
        triple[triple["情绪标签_中文"] == "负向"].sort_values("评论量", ascending=False).head(10)
        if not triple.empty
        else pd.DataFrame()
    )
    if negative_triple.empty:
        lines.append("- 未发现可输出的负向重点组合。")
    else:
        lines.append("- 负向评论量 Top 组合：")
        for _, row in negative_triple.iterrows():
            lines.append(f"  - {row['平台类别']} × {row['细分赛道']}：{int(row['评论量'])} 条")
    lines.append("")

    # 5) 后续预警可用发现（时间趋势）
    lines.append("五、可用于后续预警的发现")
    monthly_ratio = trend_tables["monthly_sentiment_ratio"]
    if monthly_ratio.empty:
        lines.append("- 时间字段可解析样本不足，暂无法形成稳定月度预警趋势。")
    else:
        neg_series = monthly_ratio["负向"] if "负向" in monthly_ratio.columns else pd.Series(0, index=monthly_ratio.index)
        peak_month = neg_series.idxmax()
        peak_value = float(neg_series.max()) * 100
        lines.append(f"- 月度负向占比峰值：{peak_month}（{peak_value:.2f}%）")

        # 简单趋势判断：对比最近3个月与其前3个月的均值
        if len(neg_series) >= 6:
            recent3 = float(neg_series.tail(3).mean())
            prev3 = float(neg_series.iloc[-6:-3].mean())
            if recent3 > prev3:
                trend_text = "近三个月负向占比高于前序三个月，需关注潜在风险上升。"
            elif recent3 < prev3:
                trend_text = "近三个月负向占比低于前序三个月，整体风险有缓和迹象。"
            else:
                trend_text = "近六个月负向占比变化较平稳。"
            lines.append(f"- 趋势判断：{trend_text}")
        else:
            lines.append("- 月度样本期数较短，建议继续累积数据后再做趋势判断。")
    lines.append("")

    lines.append("六、输出文件")
    lines.append("- 统计表：")
    for _, path in table_paths.items():
        lines.append(f"  - {format_project_path(path)}")
    lines.append("- 图表：")
    for _, path in figure_paths.items():
        lines.append(f"  - {format_project_path(path)}")
    lines.append(f"- 样本案例：{format_project_path(case_file_path)}")

    return "\n".join(lines)


def run_sentiment_analysis_report() -> None:
    """执行完整情绪分析流程。"""
    ensure_output_dirs()
    font_name = setup_matplotlib_chinese_font(plt, fm)

    LOGGER.info("[1/7] 正在读取输入文件...")
    raw_df, input_path = load_input_data()
    LOGGER.info("已读取：%s（%s 行）", format_project_path(input_path), len(raw_df))

    LOGGER.info("[2/7] 正在对齐字段并构建分析数据...")
    aligned_df = align_columns(raw_df)
    analysis_df = prepare_analysis_df(aligned_df)

    LOGGER.info("[3/7] 正在计算基础统计...")
    basic_stats = compute_basic_stats(analysis_df)
    LOGGER.info("全量情绪分布：%s", {k: int(v) for k, v in basic_stats["counts"].to_dict().items()})
    LOGGER.info("三分类占比：%s", {k: round(v, 4) for k, v in basic_stats["ratios"].items()})
    avg_conf = basic_stats["average_confidence"]
    LOGGER.info("平均预测置信度：%s", f"{avg_conf:.4f}" if pd.notna(avg_conf) else "NA")

    LOGGER.info("[4/7] 正在计算交叉分析与时间趋势...")
    cross_tables = build_cross_tables(analysis_df)
    trend_tables = build_time_trend_tables(analysis_df)

    LOGGER.info("[5/7] 正在保存统计表与图表...")
    table_paths = save_all_tables(basic_stats, cross_tables, trend_tables)
    figure_paths = save_all_figures(basic_stats, cross_tables, trend_tables)

    LOGGER.info("[6/7] 正在输出典型文本样本...")
    case_file_path = save_case_samples(analysis_df, CASE_SAMPLE_FILE)

    LOGGER.info("[7/7] 正在生成分析报告...")
    report_text = build_analysis_report_text(
        input_path=input_path,
        font_name=font_name,
        df=analysis_df,
        basic_stats=basic_stats,
        cross_tables=cross_tables,
        trend_tables=trend_tables,
        table_paths=table_paths,
        figure_paths=figure_paths,
        case_file_path=case_file_path,
    )
    write_text_utf8(ANALYSIS_REPORT_FILE, report_text)

    LOGGER.info("情绪分析完成。")
    LOGGER.info("报告文件：%s", format_project_path(ANALYSIS_REPORT_FILE))
    LOGGER.info("样本案例：%s", format_project_path(case_file_path))
    LOGGER.info("图表目录：%s", format_project_path(FIGURES_DIR))
    LOGGER.info("表格目录：%s", format_project_path(TABLES_DIR))


def main() -> None:
    """脚本入口函数。"""
    try:
        run_sentiment_analysis_report()
    except Exception as exc:
        LOGGER.exception("运行失败：%s", exc)
        raise


if __name__ == "__main__":
    main()
