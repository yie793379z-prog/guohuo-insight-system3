"""探索性数据分析（EDA）脚本：面向竞赛项目的完整分析流程。"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.io_utils import load_tabular_data, save_csv_utf8, write_text_utf8
from src.utils.platform_utils import (
    PLATFORM_CATEGORY_ORDER,
    ensure_platform_category_column,
    ordered_platform_categories,
)
from src.utils.plot_utils import configure_matplotlib_environment, setup_matplotlib_chinese_font
from src.utils.track_utils import ensure_track_column, ordered_track_names, reindex_track_axis
from src.utils.time_utils import WEEKDAY_ORDER, WEEKDAY_MAP, month_key_from_datetime, parse_datetime_series, weekday_from_datetime

configure_matplotlib_environment(use_agg=False)

try:
    import pandas as pd
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError("缺少 pandas 依赖，请先执行：pip install pandas") from exc

try:
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError("缺少 matplotlib 依赖，请先执行：pip install matplotlib") from exc

try:
    import numpy as np
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError("缺少 numpy 依赖，请先执行：pip install numpy") from exc

try:
    import jieba
except ModuleNotFoundError:  # pragma: no cover
    jieba = None

from config import (
    COMMENTS_CLEAN_PARQUET,
    FIGURES_DIR,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    RAW_DATA_DIR,
    ensure_directories,
    format_project_path,
)
from src.utils.log_utils import get_logger

LOGGER = get_logger("eda_analysis")


# =============================
# 1) 路径与常量配置
# =============================
CLEAN_XLSX = PROCESSED_DATA_DIR / "comments_clean.xlsx"
CLEAN_CSV = PROCESSED_DATA_DIR / "comments_clean.csv"
STOPWORDS_FILE = RAW_DATA_DIR / "stopwords.txt"

TABLES_DIR = OUTPUTS_DIR / "tables"
EDA_REPORT_FILE = REPORTS_DIR / "eda_report.txt"
EDA_SUMMARY_FILE = REPORTS_DIR / "eda_summary.json"

REQUIRED_COLUMNS = [
    "平台",
    "评论时间",
    "细分赛道",
    "评论文本",
    "年",
    "月",
    "日",
    "年月",
    "星期",
]

# 只保留中文、英文、数字构成的词（过滤纯符号分词）
TOKEN_PATTERN = re.compile(r"^[\u4e00-\u9fffA-Za-z0-9]+$")


# 内置基础停用词（文件不存在时使用）
BASE_STOPWORDS = {
    "的",
    "了",
    "和",
    "是",
    "在",
    "也",
    "都",
    "就",
    "很",
    "还",
    "我",
    "你",
    "他",
    "她",
    "它",
    "我们",
    "你们",
    "他们",
    "她们",
    "它们",
    "一个",
    "一些",
    "这种",
    "那个",
    "因为",
    "所以",
    "如果",
    "但是",
    "而且",
    "并且",
    "以及",
    "已经",
    "没有",
    "不是",
    "还有",
    "可以",
    "可能",
    "自己",
    "大家",
    "时候",
    "然后",
    "现在",
    "真的",
    "这个",
    "那个",
    "感觉",
    "就是",
    "还是",
    "一下",
    "一下子",
    "有点",
    "一点",
    "一点点",
    "一下吧",
    "而已",
    "而且",
    "什么",
    "怎么",
    "怎么说",
    "不是",
    "不会",
    "不能",
    "一个人",
    "一种",
    "一次",
    "一直",
    "已经",
    "而是",
    "那么",
    "这么",
    "这样",
    "那样",
    "这里",
    "那里",
    "其实",
    "确实",
    "还是会",
    "比较",
    "非常",
    "特别",
    "有些",
    "很多",
    "更多",
    "多少",
    "以及",
    "并不",
    "并没有",
    "还是挺",
    "真的很",
}


# 额外过滤的口语/无意义词
CUSTOM_STOPWORDS = {
    "这个",
    "真的",
    "感觉",
    "就是",
    "还是",
    "然后",
    "的话",
    "其实",
    "一下",
    "有点",
    "一点",
    "非常",
    "特别",
    "比较",
    "觉得",
    "哈哈",
    "哈哈哈",
    "呜呜",
    "嗯嗯",
    "啊啊",
    "吧",
    "呀",
    "啊",
    "嘛",
    "呗",
    "哦",
    "嗯",
}


def ensure_eda_dirs() -> None:
    """创建 EDA 需要的目录。"""
    ensure_directories()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)


def load_input_data() -> Tuple[pd.DataFrame, Path]:
    """读取清洗后数据：优先 xlsx，不存在则回退 csv。"""
    return load_tabular_data(
        CLEAN_XLSX,
        CLEAN_CSV,
        "未找到清洗后数据文件：",
        parquet_path=COMMENTS_CLEAN_PARQUET,
    )


def validate_columns(df: pd.DataFrame) -> None:
    """检查关键字段是否齐全。"""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise KeyError(
            "清洗后数据缺少关键字段，无法执行 EDA。"
            f"\n缺失字段：{missing}"
            f"\n当前字段：{list(df.columns)}"
        )


def build_working_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """构建用于分析的临时 DataFrame，不改动原始输入文件。"""
    df = raw_df.copy()

    # 文本字段转字符串，方便做长度统计和分词
    df["评论文本"] = df["评论文本"].fillna("").astype(str)
    df["文本长度"] = df["评论文本"].str.len()

    # 统一平台类别（仅用于分析）
    df = ensure_platform_category_column(df, inplace=True)
    df = ensure_track_column(df, inplace=True)

    # 按要求重新解析评论时间，不依赖原始“年月”字段排序
    df["评论时间_解析"] = parse_datetime_series(df["评论时间"])
    df["年月_排序"] = month_key_from_datetime(df["评论时间_解析"])

    df["年_解析"] = df["评论时间_解析"].dt.year.astype("Int64")
    df["月_解析"] = df["评论时间_解析"].dt.month.astype("Int64")
    df["星期_解析"] = weekday_from_datetime(df["评论时间_解析"])

    return df


def series_to_table(series: pd.Series, index_name: str, value_name: str) -> pd.DataFrame:
    """把 Series 转为标准二维表，便于保存。"""
    table = series.reset_index()
    table.columns = [index_name, value_name]
    return table


def save_table(df: pd.DataFrame, file_name: str, keep_index: bool = False) -> Path:
    """保存统计表到 outputs/tables。"""
    output_path = TABLES_DIR / file_name
    return save_csv_utf8(df, output_path, index=keep_index)


def compute_basic_overview(df: pd.DataFrame) -> Dict[str, object]:
    """基础概览：规模、字段、缺失值、文本长度统计。"""
    missing_stats = df.isna().sum().sort_values(ascending=False)
    text_desc = df["文本长度"].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95]).round(2)

    overview = {
        "总行数": int(df.shape[0]),
        "总字段数": int(df.shape[1]),
        "字段列表": list(df.columns),
        "时间解析失败数": int(df["评论时间_解析"].isna().sum()),
        "文本长度均值": float(df["文本长度"].mean()) if not df.empty else 0.0,
        "文本长度中位数": float(df["文本长度"].median()) if not df.empty else 0.0,
        "文本长度P90": float(df["文本长度"].quantile(0.9)) if not df.empty else 0.0,
    }

    # 保存缺失值统计表和文本长度描述统计表
    save_table(
        series_to_table(missing_stats, "字段", "缺失值数量"),
        "01_missing_values.csv",
    )
    save_table(
        text_desc.rename_axis("统计量").reset_index(name="数值"),
        "02_text_length_describe.csv",
    )

    # 保存基础总览键值表
    basic_overview_table = pd.DataFrame({"指标": list(overview.keys()), "数值": list(overview.values())})
    save_table(basic_overview_table, "00_basic_overview.csv")
    return overview


def ordered_weekday_series(series: pd.Series) -> pd.Series:
    """对星期分布进行有序重排（星期一到星期日）。"""
    base = series.reindex(WEEKDAY_ORDER, fill_value=0)
    others = series[~series.index.isin(WEEKDAY_ORDER)]
    if not others.empty:
        return pd.concat([base, others])
    return base


def compute_distributions(df: pd.DataFrame) -> Dict[str, pd.Series]:
    """分布统计：平台类别、赛道、星期、年、月。"""
    platform_dist = df["平台类别"].value_counts().astype(int)
    platform_dist = platform_dist.reindex(PLATFORM_CATEGORY_ORDER, fill_value=0).astype(int)

    track_dist = df["细分赛道"].value_counts().astype(int)
    track_dist = track_dist.reindex(ordered_track_names(track_dist.index), fill_value=0).astype(int)

    # 星期优先使用“评论时间”重新解析结果，解析为空时回退原字段
    weekday_series = df["星期_解析"].copy()
    fallback_weekday = df["星期"].astype(str)
    weekday_series = weekday_series.where(weekday_series.notna(), fallback_weekday)
    weekday_dist = ordered_weekday_series(weekday_series.value_counts().astype(int))

    # 年/月优先用重新解析结果；全部为空时回退原字段
    year_series = df["年_解析"].copy()
    if year_series.notna().sum() == 0:
        year_series = pd.to_numeric(df["年"], errors="coerce").astype("Int64")
    year_dist = year_series.dropna().astype(int).value_counts().sort_index()

    month_series = df["月_解析"].copy()
    if month_series.notna().sum() == 0:
        month_series = pd.to_numeric(df["月"], errors="coerce").astype("Int64")
    month_dist = (
        month_series.dropna()
        .astype(int)
        .value_counts()
        .reindex(range(1, 13), fill_value=0)
        .astype(int)
    )

    # 保存分布统计表
    save_table(series_to_table(platform_dist, "平台类别", "评论量"), "03_platform_category_distribution.csv")
    save_table(series_to_table(track_dist, "细分赛道", "评论量"), "04_track_distribution.csv")
    save_table(series_to_table(weekday_dist, "星期", "评论量"), "05_weekday_distribution.csv")
    save_table(series_to_table(year_dist, "年份", "评论量"), "06_year_distribution.csv")
    save_table(series_to_table(month_dist, "月份", "评论量"), "07_month_distribution.csv")

    return {
        "platform_dist": platform_dist,
        "track_dist": track_dist,
        "weekday_dist": weekday_dist,
        "year_dist": year_dist,
        "month_dist": month_dist,
    }


def build_time_trends(df: pd.DataFrame) -> Dict[str, pd.DataFrame | pd.Series]:
    """时间趋势分析：月度、年度、赛道月度、平台类别月度。"""
    time_df = df.dropna(subset=["评论时间_解析"]).copy()
    if time_df.empty:
        raise ValueError("评论时间全部无法解析，无法生成时间趋势分析。")

    min_period = time_df["评论时间_解析"].min().to_period("M")
    max_period = time_df["评论时间_解析"].max().to_period("M")
    month_order = pd.period_range(start=min_period, end=max_period, freq="M").astype(str)

    monthly_trend = (
        time_df.groupby("年月_排序")
        .size()
        .reindex(month_order, fill_value=0)
        .astype(int)
    )

    yearly_trend = (
        time_df.groupby(time_df["评论时间_解析"].dt.year)
        .size()
        .sort_index()
        .astype(int)
    )
    yearly_trend.index = yearly_trend.index.astype(int)

    track_monthly = pd.crosstab(time_df["年月_排序"], time_df["细分赛道"])
    track_monthly = track_monthly.reindex(month_order, fill_value=0).astype(int)
    track_monthly = reindex_track_axis(track_monthly, axis="columns", fill_value=0)

    platform_monthly = pd.crosstab(time_df["年月_排序"], time_df["平台类别"])
    platform_monthly = platform_monthly.reindex(month_order, fill_value=0).astype(int)
    ordered_platforms = ordered_platform_categories(platform_monthly.columns)
    platform_monthly = platform_monthly.reindex(columns=ordered_platforms, fill_value=0)

    # 保存趋势统计表
    save_table(series_to_table(monthly_trend, "年月", "评论量"), "08_monthly_trend.csv")
    save_table(series_to_table(yearly_trend, "年份", "评论量"), "09_yearly_trend.csv")
    save_table(track_monthly.rename_axis("年月").reset_index(), "10_track_monthly_trend.csv")
    save_table(platform_monthly.rename_axis("年月").reset_index(), "11_platform_monthly_trend.csv")

    return {
        "time_df": time_df,
        "monthly_trend": monthly_trend,
        "yearly_trend": yearly_trend,
        "track_monthly": track_monthly,
        "platform_monthly": platform_monthly,
    }


def build_cross_tables(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """交叉分析：平台类别×赛道、平台类别×星期、赛道×星期。"""
    platform_track = pd.crosstab(df["平台类别"], df["细分赛道"]).astype(int)
    platform_track = platform_track.reindex(ordered_platform_categories(platform_track.index), fill_value=0)
    platform_track = reindex_track_axis(platform_track, axis="columns", fill_value=0)

    weekday_series = df["星期_解析"].copy()
    weekday_series = weekday_series.where(weekday_series.notna(), df["星期"].astype(str))

    platform_weekday = pd.crosstab(df["平台类别"], weekday_series).astype(int)
    platform_weekday = platform_weekday.reindex(
        ordered_platform_categories(platform_weekday.index),
        fill_value=0,
    )
    track_weekday = pd.crosstab(df["细分赛道"], weekday_series).astype(int)
    track_weekday = reindex_track_axis(track_weekday, axis="index", fill_value=0)

    # 星期列按自然顺序重排
    ordered_columns = [day for day in WEEKDAY_ORDER if day in platform_weekday.columns]
    other_columns = [c for c in platform_weekday.columns if c not in ordered_columns]
    platform_weekday = platform_weekday[ordered_columns + other_columns]

    ordered_columns2 = [day for day in WEEKDAY_ORDER if day in track_weekday.columns]
    other_columns2 = [c for c in track_weekday.columns if c not in ordered_columns2]
    track_weekday = track_weekday[ordered_columns2 + other_columns2]

    save_table(platform_track, "12_crosstab_platform_category_track.csv", keep_index=True)
    save_table(platform_weekday, "13_crosstab_platform_category_weekday.csv", keep_index=True)
    save_table(track_weekday, "14_crosstab_track_weekday.csv", keep_index=True)

    return {
        "platform_track": platform_track,
        "platform_weekday": platform_weekday,
        "track_weekday": track_weekday,
    }


def load_stopwords() -> Tuple[set, str]:
    """读取停用词：优先文件，不存在则使用内置停用词。"""
    stopwords = set(BASE_STOPWORDS) | set(CUSTOM_STOPWORDS)
    source = "内置停用词"

    if STOPWORDS_FILE.exists():
        file_words = {
            line.strip()
            for line in STOPWORDS_FILE.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        stopwords |= file_words
        source = f"文件 + 内置停用词（{format_project_path(STOPWORDS_FILE)}）"

    return stopwords, source


def tokenize_text(text: str, stopwords: set) -> List[str]:
    """对单条文本分词并过滤无意义词。"""
    if jieba is None:
        raise ModuleNotFoundError("未安装 jieba，请先执行：pip install jieba")

    words = jieba.lcut(text, cut_all=False)
    clean_words: List[str] = []
    for word in words:
        token = word.strip().lower()
        if not token:
            continue
        if len(token) <= 1:
            continue
        if token in stopwords:
            continue
        if token.isdigit():
            continue
        if TOKEN_PATTERN.match(token) is None:
            continue
        clean_words.append(token)
    return clean_words


def counter_to_table(counter: Counter, top_n: int, group_name: str = "", group_value: str = "") -> pd.DataFrame:
    """把词频 Counter 转为表格。"""
    rows = []
    for rank, (word, freq) in enumerate(counter.most_common(top_n), start=1):
        row = {"排名": rank, "词语": word, "词频": int(freq)}
        if group_name:
            row[group_name] = group_value
        rows.append(row)
    return pd.DataFrame(rows)


def flatten_tokens(token_lists: Iterable[List[str]]) -> List[str]:
    """把二维词列表拉平成一维。"""
    merged: List[str] = []
    for words in token_lists:
        merged.extend(words)
    return merged


def run_text_analysis(df: pd.DataFrame) -> Dict[str, pd.DataFrame | str]:
    """文本分析：全量高频词、按赛道高频词、按平台类别高频词。"""
    stopwords, stopword_source = load_stopwords()

    # 提前初始化 jieba，首次运行更稳定
    if jieba is None:
        raise ModuleNotFoundError("未安装 jieba，请先执行：pip install jieba")
    jieba.initialize()

    text_df = df.copy()
    text_df["分词结果"] = text_df["评论文本"].apply(lambda x: tokenize_text(str(x), stopwords))

    # 1) 全量高频词 Top 50
    all_tokens = flatten_tokens(text_df["分词结果"].tolist())
    overall_counter = Counter(all_tokens)
    overall_top50 = counter_to_table(overall_counter, top_n=50)

    # 2) 各赛道高频词 Top 20
    track_rows: List[pd.DataFrame] = []
    for track in ordered_track_names(text_df["细分赛道"].dropna().unique().tolist()):
        sub_df = text_df[text_df["细分赛道"] == track]
        counter = Counter(flatten_tokens(sub_df["分词结果"].tolist()))
        top_table = counter_to_table(counter, top_n=20, group_name="细分赛道", group_value=str(track))
        if not top_table.empty:
            track_rows.append(top_table)
    track_top20 = pd.concat(track_rows, ignore_index=True) if track_rows else pd.DataFrame(
        columns=["细分赛道", "排名", "词语", "词频"]
    )

    # 3) 各平台类别高频词 Top 20
    platform_rows: List[pd.DataFrame] = []
    for platform_type, sub_df in text_df.groupby("平台类别"):
        counter = Counter(flatten_tokens(sub_df["分词结果"].tolist()))
        top_table = counter_to_table(counter, top_n=20, group_name="平台类别", group_value=str(platform_type))
        if not top_table.empty:
            platform_rows.append(top_table)
    platform_top20 = pd.concat(platform_rows, ignore_index=True) if platform_rows else pd.DataFrame(
        columns=["平台类别", "排名", "词语", "词频"]
    )

    # 保存词频表
    save_table(overall_top50, "15_top_words_overall_top50.csv")
    save_table(track_top20, "16_top_words_by_track_top20.csv")
    save_table(platform_top20, "17_top_words_by_platform_category_top20.csv")

    return {
        "stopword_source": stopword_source,
        "overall_top50": overall_top50,
        "track_top20": track_top20,
        "platform_top20": platform_top20,
    }


def plot_bar(
    series: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    rotation: int = 0,
    color: str = "#4C72B0",
) -> None:
    """绘制并保存柱状图。"""
    fig, ax = plt.subplots(figsize=(10, 6))
    values = series.values.astype(float)
    labels = [str(x) for x in series.index]
    x = np.arange(len(labels))

    bars = ax.bar(x, values, color=color, alpha=0.9)
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=rotation, ha="right" if rotation else "center")

    max_value = float(values.max()) if len(values) else 0.0
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + max(max_value * 0.01, 0.5),
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_line(
    series: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    rotate_xticks: int = 45,
) -> None:
    """绘制并保存折线图（适合年月、年份趋势）。"""
    fig, ax = plt.subplots(figsize=(12, 6))
    labels = [str(x) for x in series.index]
    values = series.values.astype(float)
    x = np.arange(len(labels))

    ax.plot(x, values, marker="o", linewidth=2.0, color="#2A9D8F")
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # 标签过多时自动抽样显示，避免重叠
    if len(labels) <= 15:
        tick_index = np.arange(len(labels))
    else:
        step = max(1, len(labels) // 12)
        tick_index = np.arange(0, len(labels), step)
        if tick_index[-1] != len(labels) - 1:
            tick_index = np.append(tick_index, len(labels) - 1)

    ax.set_xticks(tick_index)
    ax.set_xticklabels([labels[i] for i in tick_index], rotation=rotate_xticks, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_multi_line(
    table: pd.DataFrame,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """绘制多条线对比图（赛道月度趋势 / 平台类别月度趋势）。"""
    fig, ax = plt.subplots(figsize=(13, 7))
    labels = [str(x) for x in table.index]
    x = np.arange(len(labels))

    for col in table.columns:
        ax.plot(x, table[col].values.astype(float), linewidth=1.8, marker="o", markersize=3, label=str(col))

    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    if len(labels) <= 15:
        tick_index = np.arange(len(labels))
    else:
        step = max(1, len(labels) // 12)
        tick_index = np.arange(0, len(labels), step)
        if tick_index[-1] != len(labels) - 1:
            tick_index = np.append(tick_index, len(labels) - 1)

    ax.set_xticks(tick_index)
    ax.set_xticklabels([labels[i] for i in tick_index], rotation=45, ha="right")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_heatmap(table: pd.DataFrame, title: str, output_path: Path) -> None:
    """绘制交叉表热力图（使用 matplotlib，避免重依赖）。"""
    fig, ax = plt.subplots(figsize=(12, 7))
    matrix = table.values
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")

    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xticks(np.arange(table.shape[1]))
    ax.set_xticklabels([str(x) for x in table.columns], rotation=30, ha="right")
    ax.set_yticks(np.arange(table.shape[0]))
    ax.set_yticklabels([str(x) for x in table.index])
    ax.set_xlabel("细分赛道", fontsize=11)
    ax.set_ylabel("平台类别", fontsize=11)

    max_value = float(matrix.max()) if matrix.size else 0.0
    threshold = max_value * 0.55 if max_value > 0 else 0
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            val = int(matrix[i, j])
            text_color = "white" if val > threshold else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=text_color, fontsize=8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("评论量", fontsize=10)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_text_length_hist(series: pd.Series, title: str, output_path: Path) -> None:
    """绘制文本长度分布直方图。"""
    fig, ax = plt.subplots(figsize=(10, 6))
    clean_series = series.dropna().astype(float)

    if clean_series.empty:
        ax.text(0.5, 0.5, "无有效文本长度数据", ha="center", va="center", transform=ax.transAxes)
    else:
        bins = min(40, max(12, int(np.sqrt(len(clean_series)))))
        ax.hist(clean_series, bins=bins, color="#264653", alpha=0.85, edgecolor="white")
        ax.axvline(clean_series.mean(), color="#E76F51", linestyle="--", linewidth=2, label=f"均值={clean_series.mean():.1f}")
        ax.axvline(clean_series.median(), color="#2A9D8F", linestyle="--", linewidth=2, label=f"中位数={clean_series.median():.1f}")
        ax.legend()

    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel("文本长度（字符数）", fontsize=11)
    ax.set_ylabel("评论量", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_all_figures(
    df: pd.DataFrame,
    distributions: Dict[str, pd.Series],
    trends: Dict[str, pd.DataFrame | pd.Series],
    cross_tables: Dict[str, pd.DataFrame],
) -> None:
    """集中生成并保存竞赛报告可直接使用的图表。"""
    plot_bar(
        distributions["platform_dist"],
        title="平台类别分布",
        xlabel="平台类别",
        ylabel="评论量",
        output_path=FIGURES_DIR / "01_platform_category_distribution_bar.png",
        rotation=0,
    )

    plot_bar(
        distributions["track_dist"],
        title="细分赛道分布",
        xlabel="细分赛道",
        ylabel="评论量",
        output_path=FIGURES_DIR / "02_track_distribution_bar.png",
        rotation=20,
        color="#457B9D",
    )

    plot_bar(
        distributions["weekday_dist"],
        title="星期分布",
        xlabel="星期",
        ylabel="评论量",
        output_path=FIGURES_DIR / "03_weekday_distribution_bar.png",
        rotation=0,
        color="#1D3557",
    )

    plot_line(
        trends["yearly_trend"],
        title="年度评论量趋势",
        xlabel="年份",
        ylabel="评论量",
        output_path=FIGURES_DIR / "04_yearly_trend_line.png",
        rotate_xticks=0,
    )

    plot_line(
        trends["monthly_trend"],
        title="月度评论量趋势",
        xlabel="年月",
        ylabel="评论量",
        output_path=FIGURES_DIR / "05_monthly_trend_line.png",
        rotate_xticks=45,
    )

    plot_heatmap(
        cross_tables["platform_track"],
        title="平台类别 × 细分赛道 热力图",
        output_path=FIGURES_DIR / "06_platform_category_track_heatmap.png",
    )

    plot_text_length_hist(
        df["文本长度"],
        title="文本长度分布直方图",
        output_path=FIGURES_DIR / "07_text_length_distribution_hist.png",
    )

    # 扩展图：赛道月度趋势、平台类别月度趋势
    plot_multi_line(
        trends["track_monthly"],
        title="不同赛道月度评论量趋势对比",
        xlabel="年月",
        ylabel="评论量",
        output_path=FIGURES_DIR / "08_track_monthly_trend_comparison.png",
    )

    plot_multi_line(
        trends["platform_monthly"],
        title="不同平台类别月度评论量趋势对比",
        xlabel="年月",
        ylabel="评论量",
        output_path=FIGURES_DIR / "09_platform_monthly_trend_comparison.png",
    )


def format_distribution_conclusion(series: pd.Series, total: int, top_n: int = 3) -> str:
    """将分布统计自动转为简洁结论文本。"""
    valid_series = series[series > 0]
    if valid_series.empty or total == 0:
        return "暂无有效分布数据。"

    top_items = valid_series.sort_values(ascending=False).head(top_n)
    parts = []
    for name, value in top_items.items():
        ratio = (value / total) * 100
        parts.append(f"{name}({int(value)}条, {ratio:.2f}%)")
    return "、".join(parts)


def get_top_combo(crosstab: pd.DataFrame) -> str:
    """获取交叉表中评论量最高的组合。"""
    if crosstab.empty:
        return "暂无交叉组合数据"
    stacked = crosstab.stack()
    if stacked.empty:
        return "暂无交叉组合数据"
    top_idx = stacked.idxmax()
    top_val = int(stacked.max())
    return f"{top_idx[0]} × {top_idx[1]}（{top_val}条）"


def generate_report_text(
    source_path: str,
    font_name: str,
    overview: Dict[str, object],
    distributions: Dict[str, pd.Series],
    trends: Dict[str, pd.DataFrame | pd.Series],
    cross_tables: Dict[str, pd.DataFrame],
    text_outputs: Dict[str, pd.DataFrame | str],
) -> str:
    """根据统计结果自动生成 EDA 文本报告。"""
    total = int(overview["总行数"])
    platform_dist = distributions["platform_dist"]
    track_dist = distributions["track_dist"]
    yearly_trend = trends["yearly_trend"]
    monthly_trend = trends["monthly_trend"]
    overall_top50 = text_outputs["overall_top50"]

    time_df = trends["time_df"]
    earliest_time = time_df["评论时间_解析"].min().strftime("%Y-%m-%d")
    latest_time = time_df["评论时间_解析"].max().strftime("%Y-%m-%d")

    peak_year = int(yearly_trend.idxmax()) if not yearly_trend.empty else "无"
    peak_year_count = int(yearly_trend.max()) if not yearly_trend.empty else 0
    peak_month = str(monthly_trend.idxmax()) if not monthly_trend.empty else "无"
    peak_month_count = int(monthly_trend.max()) if not monthly_trend.empty else 0

    if len(monthly_trend) >= 6:
        start_avg = float(monthly_trend.iloc[:3].mean())
        end_avg = float(monthly_trend.iloc[-3:].mean())
        if end_avg > start_avg * 1.05:
            month_trend_desc = "整体呈上升趋势"
        elif end_avg < start_avg * 0.95:
            month_trend_desc = "整体呈下降趋势"
        else:
            month_trend_desc = "整体相对稳定"
    else:
        month_trend_desc = "样本月份较少，趋势以阶段波动为主"

    top_words = (
        "、".join(overall_top50["词语"].head(10).tolist())
        if not overall_top50.empty
        else "暂无高频词"
    )

    platform_conclusion = format_distribution_conclusion(platform_dist, total=total, top_n=3)
    track_conclusion = format_distribution_conclusion(track_dist, total=total, top_n=3)
    top_combo = get_top_combo(cross_tables["platform_track"])

    report_lines = [
        "探索性数据分析（EDA）报告",
        "=" * 50,
        "",
        "一、数据规模概览",
        f"- 数据来源：{source_path}",
        f"- 样本总量：{overview['总行数']} 条",
        f"- 字段数量：{overview['总字段数']} 个",
        f"- 关键字段：平台、评论时间、细分赛道、评论文本、年、月、日、年月、星期",
        f"- 评论时间解析失败数：{overview['时间解析失败数']} 条",
        f"- 图表字体：{font_name}",
        "",
        "二、平台类别分布结论",
        f"- 平台类别头部结构：{platform_conclusion}",
        "- 平台类别由“平台”字段前缀派生，仅用于分析，不回写原始数据。",
        "",
        "三、赛道分布结论",
        f"- 赛道集中度（Top3）：{track_conclusion}",
        "- 可见样本在头部赛道相对集中，后续建模可优先覆盖高占比赛道。",
        "",
        "四、时间趋势结论",
        f"- 时间覆盖范围：{earliest_time} 至 {latest_time}",
        f"- 年度峰值：{peak_year} 年（{peak_year_count} 条）",
        f"- 月度峰值：{peak_month}（{peak_month_count} 条）",
        f"- 月度走势判断：{month_trend_desc}",
        "",
        "五、文本长度特征",
        f"- 平均文本长度：{overview['文本长度均值']:.2f} 字符",
        f"- 中位数：{overview['文本长度中位数']:.2f} 字符",
        f"- P90：{overview['文本长度P90']:.2f} 字符",
        "- 文本长度分布用于后续设定截断长度与噪声过滤阈值。",
        "",
        "六、高频词概览",
        f"- 停用词来源：{text_outputs['stopword_source']}",
        f"- 全量 Top10 高频词：{top_words}",
        "- 已过滤长度为1词、停用词与常见口语词，保留更有语义价值的词项。",
        "",
        "七、可用于后续情绪分析与主题建模的发现",
        f"- 平台类别与赛道交叉中，最高组合为：{top_combo}。",
        "- 不同赛道、不同平台类别在月度趋势上存在节奏差异，可作为分层建模依据。",
        "- 高频词可作为情绪词典扩展和主题候选词的先验输入。",
        "",
    ]
    return "\n".join(report_lines)


def build_summary_json(
    overview: Dict[str, object],
    distributions: Dict[str, pd.Series],
    trends: Dict[str, pd.DataFrame | pd.Series],
    text_outputs: Dict[str, pd.DataFrame | str],
) -> Dict[str, object]:
    """生成轻量 JSON 摘要，便于应用快速展示。"""
    overall_top50 = text_outputs["overall_top50"]
    top_words = overall_top50["词语"].head(10).tolist() if not overall_top50.empty else []

    summary = {
        "total_comments": int(overview["总行数"]),
        "total_columns": int(overview["总字段数"]),
        "time_parse_failed": int(overview["时间解析失败数"]),
        "avg_text_length": round(float(overview["文本长度均值"]), 2),
        "platform_category_distribution": {str(k): int(v) for k, v in distributions["platform_dist"].items()},
        "track_distribution": {str(k): int(v) for k, v in distributions["track_dist"].items()},
        "year_distribution": {str(k): int(v) for k, v in distributions["year_dist"].items()},
        "month_distribution": {str(k): int(v) for k, v in distributions["month_dist"].items()},
        "peak_year": int(trends["yearly_trend"].idxmax()) if not trends["yearly_trend"].empty else None,
        "peak_month": str(trends["monthly_trend"].idxmax()) if not trends["monthly_trend"].empty else None,
        "top_words": top_words,
    }
    return summary


def run_eda(df: Optional[pd.DataFrame] = None) -> Dict[str, object]:
    """执行完整 EDA 流程。"""
    ensure_eda_dirs()
    font_name = setup_matplotlib_chinese_font(plt, fm)

    # 支持两种运行方式：
    # 1) 外部传入 DataFrame（兼容 run.py 串联调用）
    # 2) 本函数自动读取 data/processed/comments_clean.xlsx/csv
    if df is None:
        raw_df, source_file = load_input_data()
        source_text = format_project_path(source_file)
    else:
        raw_df = df.copy()
        source_text = "传入的内存 DataFrame"

    validate_columns(raw_df)
    work_df = build_working_df(raw_df)

    # 一、基础概览
    overview = compute_basic_overview(work_df)

    # 二、分布统计
    distributions = compute_distributions(work_df)

    # 三、时间趋势
    trends = build_time_trends(work_df)

    # 四、交叉分析
    cross_tables = build_cross_tables(work_df)

    # 五、文本分析
    text_outputs = run_text_analysis(work_df)

    # 六、图表输出
    save_all_figures(work_df, distributions, trends, cross_tables)

    # 七、报告输出
    report_text = generate_report_text(
        source_path=source_text,
        font_name=font_name,
        overview=overview,
        distributions=distributions,
        trends=trends,
        cross_tables=cross_tables,
        text_outputs=text_outputs,
    )
    write_text_utf8(EDA_REPORT_FILE, report_text)

    # 额外输出 JSON 摘要（保留兼容性）
    summary = build_summary_json(overview, distributions, trends, text_outputs)
    write_text_utf8(EDA_SUMMARY_FILE, json.dumps(summary, ensure_ascii=False, indent=2))

    # 终端输出关键摘要，便于快速确认
    LOGGER.info("输入数据源: %s", source_text)
    LOGGER.info("数据总量: %s 条", overview["总行数"])
    LOGGER.info("字段列表: %s", overview["字段列表"])
    LOGGER.info("评论时间解析失败: %s 条", overview["时间解析失败数"])
    LOGGER.info("报告已保存: %s", format_project_path(EDA_REPORT_FILE))
    LOGGER.info("图表目录: %s", format_project_path(FIGURES_DIR))
    LOGGER.info("表格目录: %s", format_project_path(TABLES_DIR))
    LOGGER.info("JSON 摘要: %s", format_project_path(EDA_SUMMARY_FILE))
    return summary


def main() -> None:
    """脚本入口。"""
    try:
        run_eda(df=None)
    except Exception as exc:
        LOGGER.exception("运行失败: %s", exc)
        raise


if __name__ == "__main__":
    main()
