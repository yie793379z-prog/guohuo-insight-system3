"""Streamlit 应用：国货品牌口碑洞察与趋势预警系统。"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pandas._libs.tslibs.nattype import NaTType

from config import (
    COMMENTS_WITH_TOPICS_CSV,
    COMMENTS_WITH_TOPICS_PARQUET,
    COMMENTS_WITH_TOPICS_XLSX,
    OUTPUTS_DIR,
    PROJECT_NAME,
    REPORTS_DIR,
    ensure_directories,
    format_project_path,
)
from settings import DISPLAY_SETTINGS, TOPIC_MODEL_SETTINGS
from src.utils.io_utils import dataframe_to_excel_bytes, load_optional_table as load_optional_table_file
from src.utils.io_utils import load_tabular_data, read_text_utf8
from src.utils.log_utils import get_logger
from src.utils.platform_utils import ensure_platform_category_column, ordered_platform_categories
from src.utils.time_utils import parse_datetime_series
from src.utils.track_utils import ensure_track_column, ordered_track_names, reindex_track_axis, sort_by_track_column

LOGGER = get_logger("streamlit_app")


# =========================
# 1) 路径配置
# =========================
TABLES_DIR = OUTPUTS_DIR / "tables"
WARNING_RESULTS_CSV = TABLES_DIR / "warning_results.csv"
WARNING_RESULTS_XLSX = TABLES_DIR / "warning_results.xlsx"
TOPIC_KEYWORDS_OVERALL_CSV = TABLES_DIR / "topic_keywords_overall.csv"
TOPIC_KEYWORDS_NEGATIVE_CSV = TABLES_DIR / "topic_keywords_negative.csv"

REPORT_TOPIC_CASE = REPORTS_DIR / "topic_case_samples.txt"
REPORT_WARNING_CASE = REPORTS_DIR / "warning_case_samples.txt"
REPORT_WARNING_TXT = REPORTS_DIR / "warning_report.txt"
REPORT_SENTIMENT_TXT = REPORTS_DIR / "sentiment_analysis_report.txt"
REPORT_TOPIC_TXT = REPORTS_DIR / "topic_model_report.txt"

LABEL_ORDER = ["正向", "中性", "负向"]
TOPIC_EMPTY_VALUE = TOPIC_MODEL_SETTINGS.empty_topic_value
TOPIC_EMPTY_DISPLAY = TOPIC_MODEL_SETTINGS.empty_topic_display

PLOTLY_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


def _find_first_existing_column(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    """在候选列中返回第一个存在字段。"""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def normalize_sentiment_label(value: object) -> str:
    """统一情绪标签到正向/中性/负向。"""
    if pd.isna(value):
        return "中性"
    text = str(value).strip()
    if not text:
        return "中性"
    lower_text = text.lower()
    if lower_text == "positive":
        return "正向"
    if lower_text == "neutral":
        return "中性"
    if lower_text == "negative":
        return "负向"
    if text in {"正向", "中性", "负向"}:
        return text
    if text in {"正面", "积极"}:
        return "正向"
    if text in {"中立"}:
        return "中性"
    if text in {"负面", "消极"}:
        return "负向"
    return text


def format_topic_label_for_display(value: object) -> str:
    """仅在展示层替换主题占位文案，不改变底层统计口径。"""
    if pd.isna(value):
        return TOPIC_EMPTY_DISPLAY
    text = str(value).strip()
    if not text or text == TOPIC_EMPTY_VALUE:
        return TOPIC_EMPTY_DISPLAY
    return text


def apply_topic_display_name(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """对若干主题列应用统一展示名。"""
    updated = df.copy()
    for column in columns:
        if column in updated.columns:
            updated[column] = updated[column].apply(format_topic_label_for_display)
    return updated


@st.cache_data(show_spinner=False)
def load_main_data() -> Tuple[pd.DataFrame, Path]:
    """加载主数据：优先 parquet，不存在则回退 xlsx/csv。"""
    df, src = load_tabular_data(
        COMMENTS_WITH_TOPICS_XLSX,
        COMMENTS_WITH_TOPICS_CSV,
        "未找到 comments_with_topics 数据文件：",
        parquet_path=COMMENTS_WITH_TOPICS_PARQUET,
    )

    if "评论文本" in df.columns:
        df["评论文本"] = df["评论文本"].fillna("").astype(str)
    else:
        raise KeyError(f"主数据缺少“评论文本”列，当前字段：{list(df.columns)}")

    if "情绪标签" in df.columns:
        df["情绪标签"] = df["情绪标签"].apply(normalize_sentiment_label)
    else:
        df["情绪标签"] = "中性"

    df = ensure_platform_category_column(df, inplace=True)
    df = ensure_track_column(df, inplace=True)
    df["评论时间_解析"] = parse_datetime_series(df.get("评论时间"))
    df["情绪预测置信度"] = pd.to_numeric(df.get("情绪预测置信度"), errors="coerce")

    overall_topic_col = _find_first_existing_column(df, ["topic_overall", "主题_全量ID", "topic", "主题ID"])
    platform_topic_col = _find_first_existing_column(df, ["主题_平台ID", "topic_platform"])
    track_topic_col = _find_first_existing_column(df, ["主题_赛道ID", "topic_track"])
    negative_topic_col = _find_first_existing_column(df, ["topic_negative", "主题_负向ID", "negative_topic"])

    if overall_topic_col:
        df["topic_overall_std"] = df[overall_topic_col].astype(str)
        df.loc[df[overall_topic_col].isna(), "topic_overall_std"] = TOPIC_EMPTY_VALUE
    else:
        df["topic_overall_std"] = TOPIC_EMPTY_VALUE

    df["topic_platform_std"] = df[platform_topic_col].astype(str) if platform_topic_col else df["topic_overall_std"]
    df["topic_track_std"] = df[track_topic_col].astype(str) if track_topic_col else df["topic_overall_std"]

    if negative_topic_col:
        df["topic_negative_std"] = df[negative_topic_col].astype(str)
        missing_negative = df["topic_negative_std"].isna() | df["topic_negative_std"].astype(str).str.strip().eq("")
        df.loc[missing_negative, "topic_negative_std"] = pd.NA
    else:
        df["topic_negative_std"] = pd.NA

    neg_mask = df["情绪标签"] == "负向"
    fill_mask = neg_mask & (df["topic_negative_std"].isna() | df["topic_negative_std"].astype(str).str.strip().eq(""))
    df.loc[fill_mask, "topic_negative_std"] = df.loc[fill_mask, "topic_overall_std"]

    df = apply_topic_display_name(df, ["topic_overall_std", "topic_platform_std", "topic_track_std", "topic_negative_std"])
    LOGGER.info("主数据已加载：%s（%s 条）", format_project_path(src), len(df))
    return df, src


@st.cache_data(show_spinner=False)
def load_warning_results() -> pd.DataFrame:
    """加载预警结果表。"""
    if WARNING_RESULTS_CSV.exists():
        warning_df = load_optional_table_file(WARNING_RESULTS_CSV)
    else:
        warning_df = load_optional_table_file(WARNING_RESULTS_XLSX)
    if warning_df.empty:
        return warning_df
    warning_df = apply_topic_display_name(warning_df, ["涉及主题"])
    warning_df["严重程度分"] = pd.to_numeric(warning_df.get("严重程度分"), errors="coerce")
    return warning_df


@st.cache_data(show_spinner=False)
def load_optional_table(path: Path) -> pd.DataFrame:
    """加载可选表格文件，不存在时返回空表。"""
    return load_optional_table_file(path)


@st.cache_data(show_spinner=False)
def load_text_file(path: Path) -> str:
    """加载文本文件，不存在时返回提示文本。"""
    return read_text_utf8(path, missing_text=f"[文件不存在] {format_project_path(path)}")


def build_plotly_layout(title: str, x_label: str, y_label: str, legend_title: str = "") -> dict:
    """统一 Plotly 布局风格。"""
    return {
        "title": title,
        "template": "plotly_white",
        "font": {"family": DISPLAY_SETTINGS.plotly_font_family},
        "margin": {"l": 40, "r": 20, "t": 60, "b": 40},
        "legend_title_text": legend_title,
        "xaxis_title": x_label,
        "yaxis_title": y_label,
        "hovermode": "x unified",
    }


def render_plotly_chart(fig: go.Figure) -> None:
    """统一渲染 Plotly 图表。"""
    st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)


def build_bar_chart(series: pd.Series, title: str, x_label: str, y_label: str, color: str) -> Optional[go.Figure]:
    """单序列柱状图。"""
    plot_series = series.fillna(0)
    if plot_series.empty:
        return None
    plot_df = pd.DataFrame({"类别": plot_series.index.astype(str), "数值": plot_series.astype(float).values})
    fig = px.bar(plot_df, x="类别", y="数值", text="数值")
    fig.update_traces(marker_color=color, hovertemplate="%{x}<br>%{y}<extra></extra>")
    fig.update_layout(**build_plotly_layout(title, x_label, y_label))
    return fig


def build_stacked_bar_chart(
    table: pd.DataFrame,
    title: str,
    x_label: str,
    y_label: str,
    legend_title: str,
) -> Optional[go.Figure]:
    """堆叠柱状图。"""
    if table.empty:
        return None

    x_col = table.index.name or "分组"
    plot_base = table.fillna(0).copy()
    plot_base.index.name = x_col
    plot_df = plot_base.reset_index().melt(id_vars=x_col, var_name=legend_title, value_name=y_label)
    fig = px.bar(plot_df, x=x_col, y=y_label, color=legend_title, barmode="stack")
    fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: %{y}<extra></extra>")
    fig.update_layout(**build_plotly_layout(title, x_label, y_label, legend_title=legend_title))
    return fig


def build_recent_negative_ratio_chart(df: pd.DataFrame, max_months: int) -> Optional[go.Figure]:
    """当前筛选范围内最近 N 个月负向占比趋势图。"""
    valid_df = df[df["评论时间_解析"].notna()].copy()
    if valid_df.empty:
        return None

    valid_df["时间_月"] = valid_df["评论时间_解析"].dt.to_period("M").dt.to_timestamp()
    monthly = (
        valid_df.groupby("时间_月")
        .agg(评论总量=("评论文本", "size"), 负向评论量=("情绪标签", lambda x: (x == "负向").sum()))
        .sort_index()
        .tail(max_months)
    )
    if monthly.empty:
        return None
    monthly["负向占比"] = monthly["负向评论量"] / monthly["评论总量"].replace(0, 1)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly.index.strftime("%Y-%m"),
            y=monthly["负向占比"],
            mode="lines+markers",
            name="负向占比",
            line={"color": "#D62728", "width": 3},
            fill="tozeroy",
            fillcolor="rgba(214,39,40,0.12)",
            hovertemplate="%{x}<br>负向占比=%{y:.2%}<extra></extra>",
        )
    )
    fig.update_layout(**build_plotly_layout(f"月度负向占比趋势（最近{len(monthly)}个月）", "月份", "负向占比"))
    fig.update_yaxes(tickformat=".0%")
    return fig


def build_group_negative_ratio_chart(
    df: pd.DataFrame,
    group_col: str,
    title: str,
    legend_title: str,
    max_groups: Optional[int] = None,
) -> Optional[go.Figure]:
    """按平台/赛道构建月度负向占比趋势图。"""
    valid_df = df[df["评论时间_解析"].notna()].copy()
    if valid_df.empty:
        return None

    valid_df["时间_月"] = valid_df["评论时间_解析"].dt.to_period("M").dt.to_timestamp()
    agg = (
        valid_df.groupby(["时间_月", group_col])
        .agg(评论总量=("评论文本", "size"), 负向评论量=("情绪标签", lambda x: (x == "负向").sum()))
        .reset_index()
    )
    if agg.empty:
        return None

    agg["负向占比"] = agg["负向评论量"] / agg["评论总量"].replace(0, 1)

    if max_groups is not None:
        top_groups = agg.groupby(group_col)["评论总量"].sum().sort_values(ascending=False).head(max_groups).index.tolist()
        agg = agg[agg[group_col].isin(top_groups)]

    pivot = agg.pivot(index="时间_月", columns=group_col, values="负向占比").fillna(0.0)
    if pivot.empty:
        return None

    if group_col == "平台类别":
        ordered_cols = [x for x in ordered_platform_categories(pivot.columns.tolist()) if x in pivot.columns]
    else:
        ordered_cols = [x for x in ordered_track_names(pivot.columns.tolist()) if x in pivot.columns]
    pivot = pivot.reindex(columns=ordered_cols, fill_value=0.0)

    fig = go.Figure()
    for column in pivot.columns:
        fig.add_trace(
            go.Scatter(
                x=pivot.index.strftime("%Y-%m"),
                y=pivot[column],
                mode="lines+markers",
                name=str(column),
                hovertemplate="%{x}<br>" + str(column) + "=%{y:.2%}<extra></extra>",
            )
        )
    fig.update_layout(**build_plotly_layout(title, "月份", "负向占比", legend_title=legend_title))
    fig.update_yaxes(tickformat=".0%")
    return fig


def build_negative_topic_trend_chart(df: pd.DataFrame, top_n: int = 5) -> Optional[go.Figure]:
    """重点负向主题月度趋势。"""
    neg_df = df[(df["情绪标签"] == "负向") & df["评论时间_解析"].notna()].copy()
    if neg_df.empty:
        return None

    topic_counts = neg_df["topic_negative_std"].value_counts(dropna=True)
    if topic_counts.empty:
        return None

    top_topics = topic_counts.head(top_n).index.tolist()
    neg_df["时间_月"] = neg_df["评论时间_解析"].dt.to_period("M").dt.to_timestamp()
    neg_df = neg_df[neg_df["topic_negative_std"].isin(top_topics)]

    trend = neg_df.groupby(["时间_月", "topic_negative_std"]).size().reset_index(name="负向评论量")
    if trend.empty:
        return None

    fig = px.line(
        trend,
        x="时间_月",
        y="负向评论量",
        color="topic_negative_std",
        markers=True,
    )
    fig.update_traces(hovertemplate="%{x|%Y-%m}<br>%{fullData.name}: %{y}<extra></extra>")
    fig.update_layout(**build_plotly_layout("重点负向主题月度趋势", "月份", "负向评论量", legend_title="负向主题"))
    fig.update_xaxes(tickformat="%Y-%m")
    return fig


def _parse_warning_sort_time(value: object) -> pd.Timestamp | NaTType:
    """把预警时间窗口尽量解析成可排序时间。"""
    text = str(value).strip()
    if not text:
        return pd.NaT
    if "~" in text:
        text = text.split("~", maxsplit=1)[0]
    return pd.to_datetime(text, errors="coerce")


def build_warning_timeline_chart(warning_df: pd.DataFrame) -> Optional[go.Figure]:
    """预警事件交互时间线。"""
    if warning_df.empty:
        return None

    plot_df = warning_df.copy()
    plot_df["排序时间"] = plot_df["时间窗口"].apply(_parse_warning_sort_time)
    plot_df = plot_df.sort_values(["排序时间", "严重程度分"], ascending=[True, False], na_position="last")
    x_col = "排序时间" if plot_df["排序时间"].notna().any() else "时间窗口"

    fig = px.scatter(
        plot_df,
        x=x_col,
        y="严重程度分",
        color="预警类型",
        symbol="预警层级",
        hover_data=["时间窗口", "平台类别", "细分赛道", "涉及主题", "解释说明"],
    )
    fig.update_traces(marker={"size": 11, "opacity": 0.85})
    fig.update_layout(**build_plotly_layout("预警事件时间线", "时间", "严重程度分", legend_title="预警类型"))
    if x_col == "排序时间":
        fig.update_xaxes(tickformat="%Y-%m-%d")
    return fig


def render_export_buttons(df: pd.DataFrame, file_stem: str, label_prefix: str = "导出当前筛选结果") -> None:
    """导出当前筛选结果，默认同时支持 CSV 与 XLSX。"""
    csv_bytes = df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    xlsx_bytes = dataframe_to_excel_bytes(df, index=False)
    c1, c2 = st.columns(2)
    c1.download_button(
        f"{label_prefix} CSV",
        data=csv_bytes,
        file_name=f"{file_stem}.csv",
        mime="text/csv",
        key=f"{file_stem}_csv",
    )
    c2.download_button(
        f"{label_prefix} Excel",
        data=xlsx_bytes,
        file_name=f"{file_stem}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"{file_stem}_xlsx",
    )


def build_sidebar_filters(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """构建全局筛选控件，并返回筛选后的数据。"""
    st.sidebar.header("全局筛选")

    platforms = ordered_platform_categories(df["平台类别"].dropna().astype(str).tolist())
    tracks = ordered_track_names(df["细分赛道"].dropna().astype(str).unique().tolist())
    sentiments = [x for x in LABEL_ORDER if x in df["情绪标签"].astype(str).unique().tolist()] + [
        x for x in sorted(df["情绪标签"].astype(str).unique().tolist()) if x not in LABEL_ORDER
    ]

    sel_platforms = st.sidebar.multiselect("平台类别", platforms, default=platforms)
    sel_tracks = st.sidebar.multiselect("细分赛道", tracks, default=tracks)
    sel_sentiments = st.sidebar.multiselect("情绪标签", sentiments, default=sentiments)

    valid_time = df["评论时间_解析"].dropna()
    min_date: Optional[date] = valid_time.min().date() if not valid_time.empty else None
    max_date: Optional[date] = valid_time.max().date() if not valid_time.empty else None

    if min_date and max_date:
        date_range = st.sidebar.date_input(
            "时间范围",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            date_start, date_end = date_range
        else:
            date_start, date_end = min_date, max_date
    else:
        date_start, date_end = None, None

    mask = pd.Series(True, index=df.index)
    if sel_platforms:
        mask &= df["平台类别"].astype(str).isin(sel_platforms)
    if sel_tracks:
        mask &= df["细分赛道"].astype(str).isin(sel_tracks)
    if sel_sentiments:
        mask &= df["情绪标签"].astype(str).isin(sel_sentiments)
    if date_start and date_end:
        mask &= df["评论时间_解析"].between(
            pd.Timestamp(date_start),
            pd.Timestamp(date_end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1),
            inclusive="both",
        )

    filtered_df = df[mask].copy()
    filter_state = {
        "platforms": sel_platforms,
        "tracks": sel_tracks,
        "sentiments": sel_sentiments,
        "date_start": date_start,
        "date_end": date_end,
    }
    return filtered_df, filter_state


def render_home_page(df: pd.DataFrame, warning_df: pd.DataFrame) -> None:
    """首页总览。"""
    st.subheader("首页总览")
    st.info("本系统面向国货品牌多平台评论数据，提供情绪分析、主题洞察与趋势预警能力。")

    total_comments = int(len(df))
    platform_count = int(df["平台类别"].nunique())
    track_count = int(df["细分赛道"].nunique())
    warning_count = int(len(warning_df))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("总评论数", f"{total_comments:,}")
    c2.metric("平台数", platform_count)
    c3.metric("赛道数", track_count)
    c4.metric("预警总数", f"{warning_count:,}")

    sentiment_counts = df["情绪标签"].value_counts().reindex(LABEL_ORDER, fill_value=0)
    denom = float(sentiment_counts.sum()) if sentiment_counts.sum() else 1.0
    s1, s2, s3 = st.columns(3)
    s1.metric("正向占比", f"{sentiment_counts.get('正向', 0) / denom * 100:.2f}%")
    s2.metric("中性占比", f"{sentiment_counts.get('中性', 0) / denom * 100:.2f}%")
    s3.metric("负向占比", f"{sentiment_counts.get('负向', 0) / denom * 100:.2f}%")

    left, right = st.columns(2)
    with left:
        fig = build_bar_chart(sentiment_counts, "当前筛选下情绪分布", "情绪标签", "评论量", "#2E75B6")
        if fig is not None:
            render_plotly_chart(fig)
        else:
            st.info("当前筛选范围内暂无可展示数据。")
    with right:
        fig = build_recent_negative_ratio_chart(df, max_months=DISPLAY_SETTINGS.max_home_trend_months)
        if fig is not None:
            render_plotly_chart(fig)
        else:
            st.info("当前筛选范围内无有效时间数据。")

    st.markdown("### 当前筛选样本预览")
    preview_cols = [c for c in ["平台", "平台类别", "评论时间", "细分赛道", "情绪标签", "评论文本"] if c in df.columns]
    preview_df = df[preview_cols].head(20)
    st.dataframe(preview_df, width="stretch", hide_index=True)
    render_export_buttons(df[preview_cols], "home_filtered_comments")


def render_platform_page(df: pd.DataFrame) -> None:
    """平台分析页。"""
    st.subheader("平台分析")

    st.markdown("#### 平台分布")
    platform_dist = df["平台类别"].value_counts().reindex(ordered_platform_categories(df["平台类别"].dropna().astype(str).tolist()), fill_value=0)
    fig = build_bar_chart(platform_dist, "平台分布", "平台类别", "评论量", "#4C78A8")
    if fig is not None:
        render_plotly_chart(fig)
    else:
        st.info("当前筛选范围内无平台数据。")

    st.markdown("#### 平台情绪分布")
    platform_sent = pd.crosstab(df["平台类别"], df["情绪标签"])
    platform_sent = platform_sent.reindex(ordered_platform_categories(platform_sent.index.tolist()), fill_value=0)
    fig = build_stacked_bar_chart(platform_sent, "平台情绪分布", "平台类别", "评论量", "情绪标签")
    if fig is not None:
        render_plotly_chart(fig)
    st.dataframe(platform_sent, width="stretch")

    st.markdown("#### 平台主题分布")
    platform_topic = pd.crosstab(df["平台类别"], df["topic_platform_std"])
    platform_topic = platform_topic.reindex(ordered_platform_categories(platform_topic.index.tolist()), fill_value=0)
    fig = build_stacked_bar_chart(platform_topic, "平台主题分布", "平台类别", "评论量", "主题")
    if fig is not None:
        render_plotly_chart(fig)
    st.dataframe(platform_topic, width="stretch")


def render_track_page(df: pd.DataFrame) -> None:
    """赛道分析页。"""
    st.subheader("赛道分析")

    st.markdown("#### 赛道分布")
    track_dist = df["细分赛道"].value_counts().reindex(ordered_track_names(df["细分赛道"].dropna().astype(str).tolist()), fill_value=0)
    fig = build_bar_chart(track_dist, "赛道分布", "细分赛道", "评论量", "#72B7B2")
    if fig is not None:
        render_plotly_chart(fig)
    else:
        st.info("当前筛选范围内无赛道数据。")

    st.markdown("#### 赛道情绪分布")
    track_sent = pd.crosstab(df["细分赛道"], df["情绪标签"])
    track_sent = reindex_track_axis(track_sent, axis="index", fill_value=0)
    fig = build_stacked_bar_chart(track_sent, "赛道情绪分布", "细分赛道", "评论量", "情绪标签")
    if fig is not None:
        render_plotly_chart(fig)
    st.dataframe(track_sent, width="stretch")

    st.markdown("#### 赛道主题分布")
    track_topic = pd.crosstab(df["细分赛道"], df["topic_track_std"])
    track_topic = reindex_track_axis(track_topic, axis="index", fill_value=0)
    fig = build_stacked_bar_chart(track_topic, "赛道主题分布", "细分赛道", "评论量", "主题")
    if fig is not None:
        render_plotly_chart(fig)
    st.dataframe(track_topic, width="stretch")


def render_topic_page(df: pd.DataFrame) -> None:
    """主题分析页。"""
    st.subheader("主题分析")
    tab_all, tab_negative, tab_samples = st.tabs(["全量主题", "负向主题", "主题样本"])

    with tab_all:
        st.markdown("#### 全量主题关键词")
        overall_kw = load_optional_table(TOPIC_KEYWORDS_OVERALL_CSV)
        if overall_kw.empty:
            st.info("未找到全量主题关键词表。")
        else:
            st.dataframe(overall_kw, width="stretch", hide_index=True)

        st.markdown("#### 当前筛选下主题分布")
        fig = build_bar_chart(df["topic_overall_std"].value_counts(), "当前筛选下主题分布", "主题", "评论量", "#54A24B")
        if fig is not None:
            render_plotly_chart(fig)
        else:
            st.info("当前筛选条件下无可展示主题。")

    with tab_negative:
        st.markdown("#### 负向主题关键词")
        neg_kw = load_optional_table(TOPIC_KEYWORDS_NEGATIVE_CSV)
        if neg_kw.empty:
            st.info("未找到负向主题关键词表。")
        else:
            st.dataframe(neg_kw, width="stretch", hide_index=True)

        neg_df = df[df["情绪标签"] == "负向"].copy()
        if neg_df.empty:
            st.info("当前筛选条件下无负向评论。")
        else:
            st.markdown("#### 当前筛选下负向主题分布")
            fig = build_bar_chart(
                neg_df["topic_negative_std"].value_counts(),
                "当前筛选下负向主题分布",
                "负向主题",
                "评论量",
                "#E45756",
            )
            if fig is not None:
                render_plotly_chart(fig)

            trend_fig = build_negative_topic_trend_chart(neg_df, top_n=5)
            if trend_fig is not None:
                render_plotly_chart(trend_fig)

    with tab_samples:
        st.markdown("#### 主题代表评论样本（来自离线报告）")
        topic_case_text = load_text_file(REPORT_TOPIC_CASE)
        st.text_area("topic_case_samples.txt", topic_case_text, height=500)


def render_warning_page(df: pd.DataFrame, warning_df: pd.DataFrame) -> None:
    """预警中心页。"""
    st.subheader("预警中心")
    st.caption("说明：`无有效主题（文本信息不足）` 为展示层名称，对应底层占位值 `未分配主题`，不改变模型结果与统计口径。")

    if warning_df.empty:
        st.warning("未找到预警结果文件，请先运行 `python -m src.warning_engine`。")
        return

    st.markdown("#### 预警事件筛选")
    cols = st.columns(3)
    with cols[0]:
        level_options = ["全部"] + sorted(warning_df["预警层级"].dropna().astype(str).unique().tolist())
        sel_level = st.selectbox("预警层级", level_options, index=0)
    with cols[1]:
        type_options = ["全部"] + sorted(warning_df["预警类型"].dropna().astype(str).unique().tolist())
        sel_type = st.selectbox("预警类型", type_options, index=0)
    with cols[2]:
        gran_options = ["全部"] + sorted(warning_df["时间粒度"].dropna().astype(str).unique().tolist())
        sel_gran = st.selectbox("时间粒度", gran_options, index=0)

    show_df = warning_df.copy()
    if sel_level != "全部":
        show_df = show_df[show_df["预警层级"] == sel_level]
    if sel_type != "全部":
        show_df = show_df[show_df["预警类型"] == sel_type]
    if sel_gran != "全部":
        show_df = show_df[show_df["时间粒度"] == sel_gran]

    st.markdown(f"#### 预警事件表（{len(show_df)} 条）")
    st.dataframe(show_df, width="stretch", hide_index=True)
    render_export_buttons(show_df, "filtered_warning_results")

    timeline_fig = build_warning_timeline_chart(show_df)
    if timeline_fig is not None:
        st.markdown("#### 预警时间线图")
        render_plotly_chart(timeline_fig)

    st.markdown("#### 重点风险趋势")
    col1, col2 = st.columns(2)
    with col1:
        fig = build_recent_negative_ratio_chart(df, max_months=DISPLAY_SETTINGS.max_home_trend_months)
        if fig is not None:
            render_plotly_chart(fig)
    with col2:
        fig = build_group_negative_ratio_chart(df, "平台类别", "各平台月度负向占比趋势", "平台类别", max_groups=None)
        if fig is not None:
            render_plotly_chart(fig)

    col3, col4 = st.columns(2)
    with col3:
        fig = build_group_negative_ratio_chart(df, "细分赛道", "各赛道月度负向占比趋势", "细分赛道", max_groups=8)
        if fig is not None:
            render_plotly_chart(fig)
    with col4:
        fig = build_negative_topic_trend_chart(df, top_n=5)
        if fig is not None:
            render_plotly_chart(fig)

    st.markdown("#### 重点预警案例（来自离线报告）")
    warning_case_text = load_text_file(REPORT_WARNING_CASE)
    st.text_area("warning_case_samples.txt", warning_case_text, height=380)


def render_search_page(df: pd.DataFrame) -> None:
    """评论检索页。"""
    st.subheader("评论检索")

    topic_options = sorted(df["topic_overall_std"].dropna().astype(str).unique().tolist())
    chosen_topics = st.multiselect("主题筛选", topic_options, default=topic_options)
    keyword = st.text_input("关键词检索（评论文本）", value="")
    min_conf = st.slider("最小情绪预测置信度", min_value=0.0, max_value=1.0, value=0.0, step=0.01)

    show_df = df.copy()
    if chosen_topics:
        show_df = show_df[show_df["topic_overall_std"].astype(str).isin(chosen_topics)]
    if keyword.strip():
        show_df = show_df[show_df["评论文本"].str.contains(keyword.strip(), case=False, na=False)]
    show_df = show_df[show_df["情绪预测置信度"].fillna(0) >= min_conf]

    st.markdown(f"#### 命中评论（{len(show_df)} 条）")
    display_cols = [
        c
        for c in [
            "平台类别",
            "平台",
            "评论时间",
            "细分赛道",
            "情绪标签",
            "情绪预测置信度",
            "topic_overall_std",
            "topic_negative_std",
            "评论文本",
        ]
        if c in show_df.columns
    ]
    st.dataframe(show_df[display_cols], width="stretch", hide_index=True)
    render_export_buttons(show_df[display_cols], "filtered_comments_for_review")


def render_insight_page(df: pd.DataFrame, warning_df: pd.DataFrame) -> None:
    """洞察结论页。"""
    st.subheader("洞察结论")

    total = len(df)
    sentiment_dist = df["情绪标签"].value_counts()
    neg_ratio = float(sentiment_dist.get("负向", 0) / total) if total else 0.0

    platform_stats = (
        df.groupby("平台类别")
        .agg(评论量=("评论文本", "size"), 负向量=("情绪标签", lambda x: (x == "负向").sum()))
        .reset_index()
    )
    platform_stats["负向占比"] = platform_stats["负向量"] / platform_stats["评论量"].replace(0, 1)
    platform_stats = platform_stats.sort_values("负向占比", ascending=False)

    track_stats = (
        df.groupby("细分赛道")
        .agg(评论量=("评论文本", "size"), 负向量=("情绪标签", lambda x: (x == "负向").sum()))
        .reset_index()
    )
    track_stats = sort_by_track_column(track_stats, track_col="细分赛道")
    track_stats["负向占比"] = track_stats["负向量"] / track_stats["评论量"].replace(0, 1)
    track_stats = track_stats.sort_values("负向占比", ascending=False)

    st.markdown("### 自动生成主要发现")
    st.markdown(
        f"- 当前筛选样本共 **{total:,}** 条，负向占比约 **{neg_ratio * 100:.2f}%**。\n"
        f"- 负向占比较高的平台（Top3）：**{', '.join(platform_stats.head(3)['平台类别'].astype(str).tolist()) if not platform_stats.empty else '暂无'}**。\n"
        f"- 负向占比较高的赛道（Top3）：**{', '.join(track_stats.head(3)['细分赛道'].astype(str).tolist()) if not track_stats.empty else '暂无'}**。"
    )

    st.markdown("### 平台差异")
    st.dataframe(platform_stats, width="stretch", hide_index=True)

    st.markdown("### 赛道差异")
    st.dataframe(track_stats, width="stretch", hide_index=True)

    st.markdown("### 风险点总结")
    if warning_df.empty:
        st.info("当前未加载到预警表，建议先运行 warning_engine。")
    else:
        top_warn = warning_df.sort_values("严重程度分", ascending=False).head(10)
        st.dataframe(top_warn, width="stretch", hide_index=True)

    st.markdown("### 离线报告摘要（可复制到答辩稿）")
    with st.expander("情绪分析报告摘要"):
        st.text(load_text_file(REPORT_SENTIMENT_TXT))
    with st.expander("主题分析报告摘要"):
        st.text(load_text_file(REPORT_TOPIC_TXT))
    with st.expander("预警分析报告摘要"):
        st.text(load_text_file(REPORT_WARNING_TXT))


def main() -> None:
    """应用入口。"""
    ensure_directories()
    st.set_page_config(page_title=PROJECT_NAME, layout="wide")

    st.title(PROJECT_NAME)
    st.caption("比赛答辩展示版")

    try:
        data_df, data_path = load_main_data()
    except Exception as exc:
        LOGGER.exception("加载主数据失败: %s", exc)
        st.error(f"加载主数据失败：{exc}")
        st.stop()

    warning_df = load_warning_results()

    st.sidebar.success(f"主数据来源：{data_path.name}")
    st.sidebar.info(f"当前主数据条数：{len(data_df):,}")
    if not warning_df.empty:
        st.sidebar.info(f"预警事件条数：{len(warning_df):,}")

    filtered_df, filter_state = build_sidebar_filters(data_df)
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"筛选后样本：**{len(filtered_df):,}**\n\n"
        f"时间范围：**{filter_state['date_start']} ~ {filter_state['date_end']}**"
    )

    page = st.sidebar.radio(
        "页面导航",
        [
            "首页总览",
            "平台分析",
            "赛道分析",
            "主题分析",
            "预警中心",
            "评论检索",
            "洞察结论",
        ],
    )

    if page == "首页总览":
        render_home_page(filtered_df, warning_df)
    elif page == "平台分析":
        render_platform_page(filtered_df)
    elif page == "赛道分析":
        render_track_page(filtered_df)
    elif page == "主题分析":
        render_topic_page(filtered_df)
    elif page == "预警中心":
        render_warning_page(filtered_df, warning_df)
    elif page == "评论检索":
        render_search_page(filtered_df)
    else:
        render_insight_page(filtered_df, warning_df)


if __name__ == "__main__":
    main()
