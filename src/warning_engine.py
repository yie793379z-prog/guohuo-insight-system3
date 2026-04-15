"""趋势预警脚本：基于评论量、负向占比与负向主题热度进行多层级预警。"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.io_utils import load_tabular_data, save_csv_utf8, save_excel_file, write_text_utf8
from src.utils.log_utils import get_logger
from src.utils.platform_utils import (
    PLATFORM_CATEGORY_ORDER as PLATFORM_ORDER,
    ensure_platform_category_column,
)
from src.utils.plot_utils import configure_matplotlib_environment, setup_matplotlib_chinese_font
from src.utils.track_utils import ensure_track_column, reindex_track_axis
from src.utils.time_utils import parse_datetime_series

configure_matplotlib_environment(use_agg=True)

try:
    import numpy as np
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError("缺少 numpy 依赖，请先执行：pip install numpy") from exc

try:
    import pandas as pd
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError("缺少 pandas 依赖，请先执行：pip install pandas") from exc

try:
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError("缺少 matplotlib 依赖，请先执行：pip install matplotlib") from exc

from config import (
    COMMENTS_WITH_TOPICS_PARQUET,
    FIGURES_DIR,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    ensure_directories,
    format_project_path,
)
from settings import TOPIC_MODEL_SETTINGS, WARNING_SETTINGS

LOGGER = get_logger("warning_engine")


# =========================
# 1) 路径与常量配置
# =========================
INPUT_XLSX = PROCESSED_DATA_DIR / "comments_with_topics.xlsx"
INPUT_CSV = PROCESSED_DATA_DIR / "comments_with_topics.csv"

TABLES_DIR = OUTPUTS_DIR / "tables"

WARNING_RESULTS_CSV = TABLES_DIR / "warning_results.csv"
WARNING_RESULTS_XLSX = TABLES_DIR / "warning_results.xlsx"

WARNING_REPORT_TXT = REPORTS_DIR / "warning_report.txt"
WARNING_CASE_SAMPLES_TXT = REPORTS_DIR / "warning_case_samples.txt"
WARNING_REPORT_JSON = REPORTS_DIR / "warning_report.json"  # 为兼容旧流程保留

FIG_MONTHLY_NEG_RATIO = FIGURES_DIR / "warning_monthly_negative_ratio_trend.png"
FIG_PLATFORM_NEG_RATIO = FIGURES_DIR / "warning_platform_negative_ratio_trend.png"
FIG_TRACK_NEG_RATIO = FIGURES_DIR / "warning_track_negative_ratio_trend.png"
FIG_WARNING_TIMELINE = FIGURES_DIR / "warning_events_timeline.png"
FIG_NEG_TOPIC_TREND = FIGURES_DIR / "warning_negative_topic_trend.png"

REQUIRED_COLUMNS = ["平台", "评论时间", "细分赛道", "评论文本", "情绪标签", "情绪预测置信度"]

TOPIC_OVERALL_CANDIDATES = [
    "topic_overall",
    "主题_全量ID",
    "topic",
    "主题ID",
]
TOPIC_NEGATIVE_CANDIDATES = [
    "topic_negative",
    "主题_负向ID",
    "negative_topic",
]
TOPIC_NEGATIVE_NAME_CANDIDATES = [
    "主题_负向名称建议",
    "topic_negative_name",
]

LABEL_CN_MAP = {"positive": "正向", "neutral": "中性", "negative": "负向"}
TOPIC_EMPTY_VALUE = TOPIC_MODEL_SETTINGS.empty_topic_value
TOPIC_EMPTY_DISPLAY = TOPIC_MODEL_SETTINGS.empty_topic_display
FREQ_TO_COL = {
    "日": "时间_日",
    "周": "时间_周",
    "月": "时间_月",
}

WARNING_COLUMNS = [
    "时间窗口",
    "时间粒度",
    "预警层级",
    "平台类别",
    "细分赛道",
    "预警类型",
    "指标值",
    "历史均值",
    "环比变化",
    "涉及主题",
    "解释说明",
    "严重程度分",
]


@dataclass
class WarningConfig:
    """预警阈值配置（可按业务实际调整）。"""

    history_window: int = WARNING_SETTINGS.history_window
    min_history_points: int = WARNING_SETTINGS.min_history_points
    std_k: float = WARNING_SETTINGS.std_k
    mom_threshold: float = WARNING_SETTINGS.mom_threshold
    ratio_abs_increase: float = WARNING_SETTINGS.ratio_abs_increase
    min_total_count: int = WARNING_SETTINGS.min_total_count
    min_negative_count: int = WARNING_SETTINGS.min_negative_count
    min_topic_count: int = WARNING_SETTINGS.min_topic_count
    consultation_ratio_threshold: float = WARNING_SETTINGS.consultation_ratio_threshold
    consultation_min_count: int = WARNING_SETTINGS.consultation_min_count
    max_topics_per_group: int = WARNING_SETTINGS.max_topics_per_group
    max_tracks_for_plot: int = WARNING_SETTINGS.max_tracks_for_plot
    max_events_for_case_samples: int = WARNING_SETTINGS.max_events_for_case_samples
    sample_per_event: int = WARNING_SETTINGS.sample_per_event


@dataclass
class WarningDetectStats:
    """预警检测统计（含噪声过滤统计）。"""

    pre_filter_warning_count: int = 0
    post_filter_warning_count: int = 0
    filtered_consultation_event_count: int = 0


CONSULTATION_PATTERNS = [
    r"在哪(里)?买",
    r"哪里(有店|买|购买|下单)",
    r"多少(钱)?",
    r"价格(多少|咋样|怎么样)",
    r"求(个)?链接",
    r"(有|还有)货吗",
    r"怎么买",
    r"哪里有店吗",
    r"有店吗",
    r"(店铺|门店)在哪",
    r"链接(呢|吗|有吗)?",
]
CONSULTATION_REGEX = re.compile("|".join(CONSULTATION_PATTERNS))


def is_consultation_text(text: object) -> bool:
    """识别咨询型评论（价格/购买/链接/门店等问询）。"""
    t = str(text).strip().lower()
    if not t:
        return False
    t = re.sub(r"\s+", "", t)
    if CONSULTATION_REGEX.search(t):
        return True
    # 补充规则：问句与交易意图词共同出现时，视为咨询型文本。
    if "?" in t or "？" in t:
        if any(k in t for k in ["买", "店", "链接", "有货", "价格", "多少钱"]):
            return True
    return False


def ensure_warning_dirs() -> None:
    """创建预警流程所需目录。"""
    ensure_directories()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_input_data() -> Tuple[pd.DataFrame, Path]:
    """读取输入数据：优先 xlsx，不存在回退 csv。"""
    return load_tabular_data(
        INPUT_XLSX,
        INPUT_CSV,
        "未找到 comments_with_topics 数据：",
        parquet_path=COMMENTS_WITH_TOPICS_PARQUET,
    )


def _find_first_existing_column(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    """从候选列名中返回第一个存在的列。"""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def normalize_sentiment_label(value: object) -> str:
    """统一情绪标签到中文三类。"""
    if pd.isna(value):
        return "中性"
    text = str(value).strip()
    if not text:
        return "中性"
    lower_text = text.lower()
    if lower_text in LABEL_CN_MAP:
        return LABEL_CN_MAP[lower_text]
    if text in {"正向", "中性", "负向"}:
        return text
    if text in {"正面", "积极"}:
        return "正向"
    if text in {"中立"}:
        return "中性"
    if text in {"负面", "消极"}:
        return "负向"
    return text


def format_topic_for_display(value: object) -> str:
    """将内部主题占位值转换为更专业的展示文案。"""
    if pd.isna(value):
        return TOPIC_EMPTY_DISPLAY
    text = str(value).strip()
    if not text or text == TOPIC_EMPTY_VALUE:
        return TOPIC_EMPTY_DISPLAY
    return text


def format_time_window(time_point: pd.Timestamp, granularity: str) -> str:
    """把时间点格式化为友好窗口文本。"""
    if pd.isna(time_point):
        return "未知时间"
    if granularity == "月":
        return pd.Timestamp(time_point).strftime("%Y-%m")
    if granularity == "周":
        start = pd.Timestamp(time_point)
        end = start + pd.Timedelta(days=6)
        return f"{start:%Y-%m-%d}~{end:%Y-%m-%d}"
    return pd.Timestamp(time_point).strftime("%Y-%m-%d")


def prepare_data(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """数据准备：字段检查、时间清洗、平台/主题字段标准化。"""
    missing = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing:
        raise KeyError(
            "输入数据缺少关键字段，无法执行预警。"
            f"\n缺失字段：{missing}"
            f"\n当前字段：{list(raw_df.columns)}"
        )

    df = raw_df.copy()
    df["评论文本"] = df["评论文本"].fillna("").astype(str)
    df["情绪标签"] = df["情绪标签"].apply(normalize_sentiment_label)
    df["情绪预测置信度"] = pd.to_numeric(df["情绪预测置信度"], errors="coerce")

    # 平台类别
    df = ensure_platform_category_column(df, inplace=True)
    df = ensure_track_column(df, inplace=True)

    # 缺失主题列时保留内部占位符；展示层可映射为“无有效主题（文本信息不足）”。
    topic_overall_col = _find_first_existing_column(df, TOPIC_OVERALL_CANDIDATES)
    if topic_overall_col:
        df["topic_overall_std"] = df[topic_overall_col].astype(str)
        df.loc[df[topic_overall_col].isna(), "topic_overall_std"] = TOPIC_EMPTY_VALUE
    else:
        df["topic_overall_std"] = TOPIC_EMPTY_VALUE

    topic_negative_col = _find_first_existing_column(df, TOPIC_NEGATIVE_CANDIDATES)
    topic_negative_name_col = _find_first_existing_column(df, TOPIC_NEGATIVE_NAME_CANDIDATES)

    if topic_negative_col:
        df["topic_negative_std"] = df[topic_negative_col].astype(str)
        df.loc[df[topic_negative_col].isna(), "topic_negative_std"] = pd.NA
    else:
        df["topic_negative_std"] = pd.NA

    # 如果负向主题缺失，负向样本回退到全量主题
    neg_mask = df["情绪标签"] == "负向"
    fill_mask = neg_mask & (df["topic_negative_std"].isna() | df["topic_negative_std"].astype(str).str.strip().eq(""))
    df.loc[fill_mask, "topic_negative_std"] = df.loc[fill_mask, "topic_overall_std"]

    if topic_negative_name_col:
        df["topic_negative_name_std"] = df[topic_negative_name_col].astype(str)
        df.loc[df[topic_negative_name_col].isna(), "topic_negative_name_std"] = pd.NA
    else:
        df["topic_negative_name_std"] = pd.NA

    # 时间解析
    df["评论时间_解析"] = parse_datetime_series(df["评论时间"])
    valid_df = df[df["评论时间_解析"].notna()].copy()
    valid_count = len(valid_df)

    if valid_df.empty:
        raise ValueError("评论时间全部无法解析，无法进行趋势预警。")

    # 日/周/月时间粒度字段
    valid_df["时间_日"] = valid_df["评论时间_解析"].dt.to_period("D").dt.to_timestamp()
    valid_df["时间_周"] = valid_df["评论时间_解析"].dt.to_period("W").apply(lambda p: p.start_time)
    valid_df["时间_月"] = valid_df["评论时间_解析"].dt.to_period("M").dt.to_timestamp()
    valid_df["是否负向"] = (valid_df["情绪标签"] == "负向").astype(int)
    valid_df["是否咨询型"] = valid_df["评论文本"].apply(is_consultation_text).astype(int)

    return valid_df, valid_count


def _calc_growth(current: float, previous: float) -> float:
    """计算环比增幅，前值为 0 时做平滑处理。"""
    if pd.isna(previous):
        return np.nan
    if previous == 0:
        if current == 0:
            return 0.0
        return 1.0  # 从 0 到正值，视为 100% 增长
    return float((current - previous) / previous)


def scan_metric_warnings(
    series: pd.Series,
    granularity: str,
    level: str,
    platform: str,
    track: str,
    warning_type: str,
    config: WarningConfig,
    involved_topic: str = "无",
    min_current_value: float = 0.0,
    ratio_metric: bool = False,
) -> List[Dict[str, object]]:
    """
    对一条时间序列执行预警扫描。

    触发规则：
    1) 当前值 > 历史均值 + std_k * 历史标准差
    或
    2) 环比增幅 > mom_threshold
    """
    rows: List[Dict[str, object]] = []
    if series.empty:
        return rows

    series = series.sort_index().astype(float)
    points = list(series.index)

    for idx in range(len(series)):
        current = float(series.iloc[idx])
        if current < min_current_value:
            continue

        hist = series.iloc[max(0, idx - config.history_window) : idx].dropna()
        if len(hist) < config.min_history_points:
            continue

        hist_mean = float(hist.mean())
        hist_std = float(hist.std(ddof=0))
        upper = hist_mean + config.std_k * hist_std

        prev = float(series.iloc[idx - 1]) if idx - 1 >= 0 else np.nan
        growth = _calc_growth(current, prev)

        cond_std = current > upper
        cond_growth = pd.notna(growth) and growth > config.mom_threshold
        cond_ratio = True
        if ratio_metric:
            cond_ratio = (current - hist_mean) >= config.ratio_abs_increase

        if not ((cond_std or cond_growth) and cond_ratio):
            continue

        if hist_std < 1e-6:
            zscore = (current - hist_mean) / max(abs(hist_mean), 1.0)
        else:
            zscore = (current - hist_mean) / hist_std

        growth_component = max(0.0, float(growth) if pd.notna(growth) else 0.0)
        growth_component = min(growth_component, 3.0)  # 环比贡献上限 300%
        zscore_component = min(max(0.0, zscore), 12.0)  # z 分数贡献封顶，避免异常放大
        sev = zscore_component + growth_component * 1.5

        trigger_notes: List[str] = []
        if cond_std:
            trigger_notes.append(f"当前值高于历史均值+{config.std_k}倍标准差")
        if cond_growth:
            trigger_notes.append(f"环比增幅>{config.mom_threshold * 100:.0f}%")

        growth_str = f"{growth:.4f}" if pd.notna(growth) else "NA"
        explanation = (
            f"{warning_type}触发；"
            f"当前={current:.4f}，历史均值={hist_mean:.4f}，"
            f"环比={growth_str}。"
            f"触发条件：{'、'.join(trigger_notes)}。"
        )

        time_point = pd.Timestamp(points[idx])
        rows.append(
            {
                "时间窗口": format_time_window(time_point, granularity),
                "时间粒度": granularity,
                "预警层级": level,
                "平台类别": platform,
                "细分赛道": track,
                "预警类型": warning_type,
                "指标值": round(current, 6),
                "历史均值": round(hist_mean, 6),
                "环比变化": round(float(growth), 6) if pd.notna(growth) else np.nan,
                "涉及主题": involved_topic,
                "解释说明": explanation,
                "严重程度分": round(float(sev), 4),
                "时间点": time_point,
            }
        )

    return rows


def detect_warnings(data_df: pd.DataFrame, config: WarningConfig) -> Tuple[pd.DataFrame, WarningDetectStats]:
    """按全局/平台/赛道/平台×赛道多层级检测预警事件。"""
    warning_rows: List[Dict[str, object]] = []
    detect_stats = WarningDetectStats()

    level_defs = [
        ("全局", []),
        ("平台", ["平台类别"]),
        ("赛道", ["细分赛道"]),
        ("平台×赛道", ["平台类别", "细分赛道"]),
    ]

    for granularity, time_col in FREQ_TO_COL.items():
        for level_name, group_cols in level_defs:
            if not group_cols:
                grouped = [("全部", "全部", data_df)]
            elif len(group_cols) == 1 and group_cols[0] == "平台类别":
                grouped = [(str(g), "全部", gdf) for g, gdf in data_df.groupby("平台类别", dropna=False)]
            elif len(group_cols) == 1 and group_cols[0] == "细分赛道":
                grouped = [("全部", str(g), gdf) for g, gdf in data_df.groupby("细分赛道", dropna=False)]
            else:
                grouped = [(str(p), str(t), gdf) for (p, t), gdf in data_df.groupby(group_cols, dropna=False)]

            for platform, track, gdf in grouped:
                # 主聚合：总量/负向量/负向占比
                agg = (
                    gdf.groupby(time_col)
                    .agg(
                        评论总量=("评论文本", "size"),
                        负向评论量=("是否负向", "sum"),
                        咨询型评论量=("是否咨询型", "sum"),
                    )
                    .sort_index()
                )
                if agg.empty:
                    continue
                agg["负向评论占比"] = agg["负向评论量"] / agg["评论总量"].replace(0, np.nan)
                agg["负向评论占比"] = agg["负向评论占比"].fillna(0.0)
                agg["咨询型占比"] = agg["咨询型评论量"] / agg["评论总量"].replace(0, np.nan)
                agg["咨询型占比"] = agg["咨询型占比"].fillna(0.0)

                total_warnings = scan_metric_warnings(
                    series=agg["评论总量"],
                    granularity=granularity,
                    level=level_name,
                    platform=platform,
                    track=track,
                    warning_type="评论总量异常上升",
                    config=config,
                    min_current_value=config.min_total_count,
                )
                for row in total_warnings:
                    tp = row["时间点"]
                    consult_ratio = float(agg.loc[tp, "咨询型占比"]) if tp in agg.index else 0.0
                    consult_count = float(agg.loc[tp, "咨询型评论量"]) if tp in agg.index else 0.0
                    row["咨询型占比"] = round(consult_ratio, 6)
                    row["咨询型评论量"] = int(consult_count)
                    row["解释说明"] = (
                        f"{row['解释说明']} 咨询型评论占比={consult_ratio:.2%}（咨询数={int(consult_count)}）。"
                    )
                warning_rows.extend(total_warnings)

                warning_rows.extend(
                    scan_metric_warnings(
                        series=agg["负向评论量"],
                        granularity=granularity,
                        level=level_name,
                        platform=platform,
                        track=track,
                        warning_type="负向评论量异常上升",
                        config=config,
                        min_current_value=config.min_negative_count,
                    )
                )
                warning_rows.extend(
                    scan_metric_warnings(
                        series=agg["负向评论占比"],
                        granularity=granularity,
                        level=level_name,
                        platform=platform,
                        track=track,
                        warning_type="负向评论占比异常上升",
                        config=config,
                        min_current_value=0.0,
                        ratio_metric=True,
                    )
                )

                # 负向主题热度异常
                neg_df = gdf[gdf["是否负向"] == 1].copy()
                if neg_df.empty:
                    continue

                topic_count_series = neg_df["topic_negative_std"].value_counts(dropna=True)
                if topic_count_series.empty:
                    continue
                top_topics = topic_count_series.head(config.max_topics_per_group).index.tolist()

                # 构造主题命名映射（如果存在主题名称建议字段）
                topic_name_map = (
                    neg_df.groupby("topic_negative_std")["topic_negative_name_std"]
                    .agg(lambda x: x.dropna().astype(str).mode().iloc[0] if not x.dropna().empty else "")
                    .to_dict()
                )

                timeline_index = agg.index
                for topic_id in top_topics:
                    tdf = neg_df[neg_df["topic_negative_std"] == topic_id]
                    ts = tdf.groupby(time_col).size().reindex(timeline_index, fill_value=0)
                    topic_name = str(topic_name_map.get(topic_id, "")).strip()
                    involved_topic = f"{topic_id}({topic_name})" if topic_name else str(topic_id)
                    warning_rows.extend(
                        scan_metric_warnings(
                            series=ts,
                            granularity=granularity,
                            level=level_name,
                            platform=platform,
                            track=track,
                            warning_type="负向主题热度异常上升",
                            config=config,
                            involved_topic=involved_topic,
                            min_current_value=config.min_topic_count,
                        )
                    )

    if not warning_rows:
        return pd.DataFrame(columns=WARNING_COLUMNS + ["时间点"]), detect_stats

    raw_warning_df = pd.DataFrame(warning_rows)
    raw_warning_df["咨询型占比"] = pd.to_numeric(raw_warning_df.get("咨询型占比", 0.0), errors="coerce").fillna(0.0)
    raw_warning_df["咨询型评论量"] = pd.to_numeric(raw_warning_df.get("咨询型评论量", 0), errors="coerce").fillna(0.0)

    detect_stats.pre_filter_warning_count = int(len(raw_warning_df))

    # 噪声过滤：对“评论总量异常上升”事件，排除咨询型评论占比过高的事件
    consultation_noise_mask = (
        (raw_warning_df["预警类型"] == "评论总量异常上升")
        & (raw_warning_df["咨询型占比"] >= config.consultation_ratio_threshold)
        & (raw_warning_df["咨询型评论量"] >= config.consultation_min_count)
    )
    detect_stats.filtered_consultation_event_count = int(consultation_noise_mask.sum())

    warning_df = raw_warning_df.loc[~consultation_noise_mask].copy()
    detect_stats.post_filter_warning_count = int(len(warning_df))
    warning_df = warning_df.sort_values(by=["严重程度分", "时间点"], ascending=[False, False]).reset_index(drop=True)
    return warning_df, detect_stats


def save_warning_results(warning_df: pd.DataFrame) -> None:
    """输出预警结果表（CSV + XLSX）。"""
    export_cols = WARNING_COLUMNS
    if warning_df.empty:
        empty_df = pd.DataFrame(columns=export_cols)
        save_csv_utf8(empty_df, WARNING_RESULTS_CSV, index=False)
        save_excel_file(empty_df, WARNING_RESULTS_XLSX, index=False)
        return

    out_df = warning_df.copy()
    out_df = out_df[export_cols]
    save_csv_utf8(out_df, WARNING_RESULTS_CSV, index=False)
    save_excel_file(out_df, WARNING_RESULTS_XLSX, index=False)


def _plot_empty_canvas(title: str, output_path: Path, msg: str = "暂无可绘制数据") -> None:
    """无数据时输出占位图，保证文件完整。"""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=12)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_monthly_negative_ratio(data_df: pd.DataFrame) -> None:
    """月度负向占比趋势图。"""
    agg = (
        data_df.groupby("时间_月")
        .agg(评论总量=("评论文本", "size"), 负向评论量=("是否负向", "sum"))
        .sort_index()
    )
    if agg.empty:
        _plot_empty_canvas("月度负向占比趋势", FIG_MONTHLY_NEG_RATIO)
        return
    agg["负向占比"] = agg["负向评论量"] / agg["评论总量"].replace(0, np.nan)
    agg["负向占比"] = agg["负向占比"].fillna(0.0)

    x = agg.index.strftime("%Y-%m")
    y = agg["负向占比"].values

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x, y, marker="o", linewidth=2, color="#D62728")
    ax.fill_between(x, y, alpha=0.15, color="#D62728")
    ax.set_title("月度负向占比趋势", fontsize=14)
    ax.set_xlabel("月份")
    ax.set_ylabel("负向占比")
    ax.grid(alpha=0.25, linestyle="--")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    fig.savefig(FIG_MONTHLY_NEG_RATIO, dpi=300)
    plt.close(fig)


def plot_platform_negative_ratio(data_df: pd.DataFrame) -> None:
    """各平台月度负向占比趋势图。"""
    agg = (
        data_df.groupby(["时间_月", "平台类别"])
        .agg(评论总量=("评论文本", "size"), 负向评论量=("是否负向", "sum"))
        .reset_index()
    )
    if agg.empty:
        _plot_empty_canvas("各平台月度负向占比趋势", FIG_PLATFORM_NEG_RATIO)
        return
    agg["负向占比"] = agg["负向评论量"] / agg["评论总量"].replace(0, np.nan)
    pivot = agg.pivot(index="时间_月", columns="平台类别", values="负向占比").fillna(0.0)

    ordered_cols = [c for c in PLATFORM_ORDER if c in pivot.columns] + [c for c in pivot.columns if c not in PLATFORM_ORDER]
    pivot = pivot[ordered_cols]
    x = pivot.index.strftime("%Y-%m")

    fig, ax = plt.subplots(figsize=(13, 6))
    for col in pivot.columns:
        ax.plot(x, pivot[col].values, marker="o", linewidth=1.8, label=col)
    ax.set_title("各平台月度负向占比趋势", fontsize=14)
    ax.set_xlabel("月份")
    ax.set_ylabel("负向占比")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False, ncol=3)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    fig.savefig(FIG_PLATFORM_NEG_RATIO, dpi=300)
    plt.close(fig)


def plot_track_negative_ratio(data_df: pd.DataFrame, max_tracks: int) -> None:
    """各赛道月度负向占比趋势图（默认展示样本量最大的若干赛道）。"""
    agg = (
        data_df.groupby(["时间_月", "细分赛道"])
        .agg(评论总量=("评论文本", "size"), 负向评论量=("是否负向", "sum"))
        .reset_index()
    )
    if agg.empty:
        _plot_empty_canvas("各赛道月度负向占比趋势", FIG_TRACK_NEG_RATIO)
        return

    agg["负向占比"] = agg["负向评论量"] / agg["评论总量"].replace(0, np.nan)
    top_tracks = (
        agg.groupby("细分赛道")["评论总量"]
        .sum()
        .sort_values(ascending=False)
        .head(max_tracks)
        .index.tolist()
    )
    agg = agg[agg["细分赛道"].isin(top_tracks)]
    pivot = agg.pivot(index="时间_月", columns="细分赛道", values="负向占比").fillna(0.0)
    pivot = reindex_track_axis(pivot, axis="columns", fill_value=0.0)
    x = pivot.index.strftime("%Y-%m")

    fig, ax = plt.subplots(figsize=(13, 6))
    for col in pivot.columns:
        ax.plot(x, pivot[col].values, marker="o", linewidth=1.6, label=col)
    ax.set_title("各赛道月度负向占比趋势", fontsize=14)
    ax.set_xlabel("月份")
    ax.set_ylabel("负向占比")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False, ncol=2)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    fig.savefig(FIG_TRACK_NEG_RATIO, dpi=300)
    plt.close(fig)


def plot_warning_timeline(warning_df: pd.DataFrame) -> None:
    """预警事件时间线图。"""
    if warning_df.empty:
        _plot_empty_canvas("预警事件时间线", FIG_WARNING_TIMELINE, msg="未检测到预警事件")
        return

    plot_df = warning_df.copy()
    plot_df["预警类型编码"] = plot_df["预警类型"].astype("category").cat.codes
    plot_df = plot_df.sort_values("时间点")

    fig, ax = plt.subplots(figsize=(13, 5))
    scatter = ax.scatter(
        plot_df["时间点"],
        plot_df["严重程度分"],
        c=plot_df["预警类型编码"],
        cmap="tab10",
        alpha=0.8,
        s=45,
    )
    ax.set_title("预警事件时间线", fontsize=14)
    ax.set_xlabel("时间")
    ax.set_ylabel("严重程度分")
    ax.grid(alpha=0.25, linestyle="--")

    # 自定义图例
    type_to_code = plot_df[["预警类型", "预警类型编码"]].drop_duplicates().sort_values("预警类型编码")
    handles = []
    labels = []
    cmap = plt.get_cmap("tab10")
    for _, row in type_to_code.iterrows():
        code = int(row["预警类型编码"])
        handles.append(plt.Line2D([], [], marker="o", linestyle="", color=cmap(code), markersize=7))
        labels.append(str(row["预警类型"]))
    ax.legend(handles, labels, title="预警类型", frameon=False, ncol=2)

    plt.tight_layout()
    fig.savefig(FIG_WARNING_TIMELINE, dpi=300)
    plt.close(fig)


def plot_negative_topic_trend(data_df: pd.DataFrame, top_n: int = 5) -> None:
    """重点负向主题月度趋势图。"""
    neg_df = data_df[data_df["是否负向"] == 1].copy()
    if neg_df.empty:
        _plot_empty_canvas("重点负向主题月度趋势", FIG_NEG_TOPIC_TREND)
        return

    topic_counts = neg_df["topic_negative_std"].value_counts(dropna=True)
    if topic_counts.empty:
        _plot_empty_canvas("重点负向主题月度趋势", FIG_NEG_TOPIC_TREND)
        return

    top_topics = topic_counts.head(top_n).index.tolist()
    neg_df = neg_df[neg_df["topic_negative_std"].isin(top_topics)]
    trend = neg_df.groupby(["时间_月", "topic_negative_std"]).size().reset_index(name="评论量")
    pivot = trend.pivot(index="时间_月", columns="topic_negative_std", values="评论量").fillna(0.0)

    x = pivot.index.strftime("%Y-%m")
    fig, ax = plt.subplots(figsize=(13, 6))
    for col in pivot.columns:
        ax.plot(x, pivot[col].values, marker="o", linewidth=1.8, label=str(col))
    ax.set_title("重点负向主题月度趋势", fontsize=14)
    ax.set_xlabel("月份")
    ax.set_ylabel("负向评论量")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(title="负向主题", frameon=False, ncol=2)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    fig.savefig(FIG_NEG_TOPIC_TREND, dpi=300)
    plt.close(fig)


def build_warning_report(
    warning_df: pd.DataFrame,
    valid_count: int,
    config: WarningConfig,
    font_name: str,
    detect_stats: WarningDetectStats,
) -> str:
    """生成预警分析报告文本。"""
    lines: List[str] = []
    lines.append("趋势预警分析报告")
    lines.append("=" * 70)
    lines.append(f"有效时间样本数：{valid_count}")
    lines.append(f"检测预警总数：{len(warning_df)}")
    lines.append(f"图表字体：{font_name}")
    lines.append("")

    lines.append("一、预警总览")
    if warning_df.empty:
        lines.append("- 本轮未触发预警。")
    else:
        type_counts = warning_df["预警类型"].value_counts().to_dict()
        lines.append(f"- 各类型预警数量：{type_counts}")
    lines.append(
        f"- 噪声过滤前后预警数：{detect_stats.pre_filter_warning_count} -> "
        f"{detect_stats.post_filter_warning_count}"
    )
    lines.append(f"- 过滤掉的咨询型事件数量：{detect_stats.filtered_consultation_event_count}")
    lines.append("")

    lines.append("二、最严重预警事件")
    if warning_df.empty:
        lines.append("- 无。")
    else:
        worst = warning_df.sort_values("严重程度分", ascending=False).iloc[0]
        lines.append(
            f"- 时间：{worst['时间窗口']} | 层级：{worst['预警层级']} | "
            f"平台：{worst['平台类别']} | 赛道：{worst['细分赛道']}"
        )
        lines.append(
            f"- 类型：{worst['预警类型']} | 指标值={worst['指标值']} | "
            f"历史均值={worst['历史均值']} | 环比={worst['环比变化']}"
        )
        lines.append(f"- 涉及主题：{format_topic_for_display(worst['涉及主题'])}")
    lines.append("")

    lines.append("三、预警集中平台")
    if warning_df.empty:
        lines.append("- 无。")
    else:
        platform_focus = (
            warning_df[warning_df["平台类别"] != "全部"]["平台类别"].value_counts().head(5).to_dict()
        )
        lines.append(f"- Top 平台：{platform_focus if platform_focus else '无明显集中'}")
    lines.append("")

    lines.append("四、预警集中赛道")
    if warning_df.empty:
        lines.append("- 无。")
    else:
        track_focus = (
            warning_df[warning_df["细分赛道"] != "全部"]["细分赛道"].value_counts().head(5).to_dict()
        )
        lines.append(f"- Top 赛道：{track_focus if track_focus else '无明显集中'}")
    lines.append("")

    lines.append("五、负向主题与预警关系")
    if warning_df.empty:
        lines.append("- 无。")
    else:
        topic_related = warning_df[
            (warning_df["预警类型"] == "负向主题热度异常上升") & (warning_df["涉及主题"] != "无")
        ]
        topic_counts = topic_related["涉及主题"].apply(format_topic_for_display).value_counts().head(8).to_dict()
        lines.append(f"- 高风险负向主题：{topic_counts if topic_counts else '无'}")
    lines.append("")

    lines.append("六、对品牌运营的启示")
    if warning_df.empty:
        lines.append("- 当前风险波动可控，建议保持常规监测频率。")
    else:
        lines.append("- 对触发频次高的平台与赛道，建议建立周度复盘机制。")
        lines.append("- 对负向主题持续升温的组合，建议建立专项整改闭环（产品/客服/价格策略）。")
        lines.append("- 对环比突增事件，建议在 24 小时内完成原因归因和响应。")
    lines.append("")

    lines.append("七、当前阈值配置")
    lines.append(f"- {asdict(config)}")
    lines.append("")
    lines.append("八、输出文件")
    lines.append(f"- 预警表：{format_project_path(WARNING_RESULTS_CSV)}")
    lines.append(f"- 预警表：{format_project_path(WARNING_RESULTS_XLSX)}")
    lines.append(f"- 案例：{format_project_path(WARNING_CASE_SAMPLES_TXT)}")
    lines.append(f"- 图表：{format_project_path(FIG_MONTHLY_NEG_RATIO)}")
    lines.append(f"- 图表：{format_project_path(FIG_PLATFORM_NEG_RATIO)}")
    lines.append(f"- 图表：{format_project_path(FIG_TRACK_NEG_RATIO)}")
    lines.append(f"- 图表：{format_project_path(FIG_WARNING_TIMELINE)}")
    lines.append(f"- 图表：{format_project_path(FIG_NEG_TOPIC_TREND)}")
    return "\n".join(lines)


def extract_warning_case_samples(
    data_df: pd.DataFrame,
    warning_df: pd.DataFrame,
    config: WarningConfig,
) -> str:
    """为重点预警事件抽取代表性评论样本。"""
    lines: List[str] = []
    lines.append("预警事件代表样本")
    lines.append("=" * 70)
    lines.append(f"预警总数：{len(warning_df)}")
    lines.append("")

    if warning_df.empty:
        lines.append("未检测到预警事件，暂无样本。")
        return "\n".join(lines)

    top_events = warning_df.sort_values("严重程度分", ascending=False).head(config.max_events_for_case_samples)
    for idx, row in top_events.iterrows():
        gran = row["时间粒度"]
        time_col = FREQ_TO_COL.get(gran)
        if time_col is None:
            continue
        time_point = row["时间点"]

        mask = data_df[time_col] == time_point
        if row["平台类别"] != "全部":
            mask &= data_df["平台类别"] == row["平台类别"]
        if row["细分赛道"] != "全部":
            mask &= data_df["细分赛道"] == row["细分赛道"]

        # 主题热度事件：进一步按主题筛选
        topic_val = str(row["涉及主题"])
        if row["预警类型"] == "负向主题热度异常上升" and topic_val not in {"", "无", "nan"}:
            topic_id = topic_val.split("(")[0]
            mask &= data_df["topic_negative_std"].astype(str) == topic_id

        # 负向相关事件优先取负向评论
        if row["预警类型"] in {"负向评论量异常上升", "负向评论占比异常上升", "负向主题热度异常上升"}:
            mask &= data_df["情绪标签"] == "负向"

        sub = data_df[mask].copy()
        sub = sub.sort_values(by=["情绪预测置信度"], ascending=False)

        lines.append(
            f"[事件 {idx + 1}] {row['时间窗口']} | {row['预警层级']} | "
            f"{row['平台类别']} | {row['细分赛道']} | {row['预警类型']} | 严重程度={row['严重程度分']}"
        )
        lines.append(f"解释：{row['解释说明']}")
        lines.append("-" * 70)
        if sub.empty:
            lines.append("无匹配样本。")
            lines.append("")
            continue

        for n, (_, srow) in enumerate(sub.head(config.sample_per_event).iterrows(), start=1):
            text = str(srow["评论文本"]).replace("\n", " ").strip()
            if len(text) > 150:
                text = text[:147] + "..."
            conf = srow.get("情绪预测置信度", np.nan)
            conf_str = f"{float(conf):.4f}" if pd.notna(conf) else "NA"
            lines.append(
                f"{n:02d}. [情绪={srow['情绪标签']} | 置信度={conf_str} | "
                f"主题={format_topic_for_display(srow.get('topic_negative_std', ''))}] {text}"
            )
        lines.append("")
    return "\n".join(lines)


def build_warning_summary_json(
    warning_df: pd.DataFrame,
    valid_count: int,
) -> Dict[str, object]:
    """输出结构化摘要（兼容旧流程读取）。"""
    if warning_df.empty:
        return {
            "valid_time_rows": int(valid_count),
            "warning_count": 0,
            "warnings": ["当前未触发高风险预警，建议持续监控。"],
        }

    top_rows = warning_df.sort_values("严重程度分", ascending=False).head(5)
    warning_texts = [
        f"{row['时间窗口']} | {row['预警层级']} | {row['预警类型']} | {row['平台类别']} | {row['细分赛道']}"
        for _, row in top_rows.iterrows()
    ]
    return {
        "valid_time_rows": int(valid_count),
        "warning_count": int(len(warning_df)),
        "warning_type_distribution": warning_df["预警类型"].value_counts().to_dict(),
        "warnings": warning_texts,
    }


def run_warning_engine(
    sentiment_summary: Optional[Dict[str, object]] = None,
    topic_summary: Optional[Dict[str, object]] = None,
    data_df: Optional[pd.DataFrame] = None,
    config_overrides: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """
    执行趋势预警主流程。

    兼容说明：
    - run.py 旧流程会传入 sentiment_summary/topic_summary，本函数保留参数以兼容；
      但预警计算以 comments_with_topics 数据为准。
    """
    _ = sentiment_summary, topic_summary  # 为兼容旧签名，保留但不直接使用

    ensure_warning_dirs()
    font_name = setup_matplotlib_chinese_font(plt, fm)

    cfg = WarningConfig()
    if config_overrides:
        for key, value in config_overrides.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)

    if data_df is None:
        raw_df, input_path = load_input_data()
    else:
        raw_df = data_df.copy()
        input_path = Path("来自函数参数 data_df")

    prepared_df, valid_count = prepare_data(raw_df)
    LOGGER.info("输入文件：%s", format_project_path(input_path))
    LOGGER.info("有效时间样本数：%s", valid_count)

    warning_df, detect_stats = detect_warnings(prepared_df, cfg)
    save_warning_results(warning_df)

    # 图表
    plot_monthly_negative_ratio(prepared_df)
    plot_platform_negative_ratio(prepared_df)
    plot_track_negative_ratio(prepared_df, max_tracks=cfg.max_tracks_for_plot)
    plot_warning_timeline(warning_df)
    plot_negative_topic_trend(prepared_df, top_n=cfg.max_topics_per_group)

    # 报告
    report_text = build_warning_report(
        warning_df=warning_df,
        valid_count=valid_count,
        config=cfg,
        font_name=font_name,
        detect_stats=detect_stats,
    )
    write_text_utf8(WARNING_REPORT_TXT, report_text)

    # 案例样本
    case_text = extract_warning_case_samples(
        data_df=prepared_df,
        warning_df=warning_df,
        config=cfg,
    )
    write_text_utf8(WARNING_CASE_SAMPLES_TXT, case_text)

    # JSON 摘要（兼容旧流程）
    summary_json = build_warning_summary_json(warning_df, valid_count=valid_count)
    write_text_utf8(WARNING_REPORT_JSON, json.dumps(summary_json, ensure_ascii=False, indent=2))

    LOGGER.info("预警表：%s", format_project_path(WARNING_RESULTS_CSV))
    LOGGER.info("预警表：%s", format_project_path(WARNING_RESULTS_XLSX))
    LOGGER.info("报告：%s", format_project_path(WARNING_REPORT_TXT))
    LOGGER.info("案例：%s", format_project_path(WARNING_CASE_SAMPLES_TXT))
    LOGGER.info("图表目录：%s", format_project_path(FIGURES_DIR))
    return summary_json


def main() -> None:
    """脚本入口。"""
    try:
        run_warning_engine()
    except Exception as exc:
        LOGGER.exception("运行失败：%s", exc)
        raise


if __name__ == "__main__":
    main()
