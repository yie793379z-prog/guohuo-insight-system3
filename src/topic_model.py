"""主题建模脚本：基于 LDA 生成多层级主题结果、图表与报告。"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.io_utils import load_tabular_data, save_csv_utf8, save_standard_outputs, write_text_utf8
from src.utils.log_utils import get_logger
from src.utils.platform_utils import (
    PLATFORM_CATEGORY_ORDER as PLATFORM_ORDER,
    ensure_platform_category_column,
    ordered_platform_categories,
)
from src.utils.plot_utils import configure_matplotlib_environment, setup_matplotlib_chinese_font
from src.utils.track_utils import ensure_track_column, ordered_track_names, reindex_track_axis, sort_by_track_column
from src.utils.time_utils import parse_datetime_series
from settings import GENERAL_SETTINGS, TOPIC_MODEL_SETTINGS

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

try:
    import jieba
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError("缺少 jieba 依赖，请先执行：pip install jieba") from exc

try:
    import jieba.posseg as pseg
except ModuleNotFoundError:  # pragma: no cover
    pseg = None

try:
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError("缺少 scikit-learn 依赖，请先执行：pip install scikit-learn") from exc

from config import (
    COMMENTS_WITH_SENTIMENT_PARQUET,
    COMMENTS_WITH_TOPICS_PARQUET,
    COMMENTS_WITH_SENTIMENT_CSV,
    COMMENTS_WITH_SENTIMENT_XLSX,
    FIGURES_DIR,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
    ensure_directories,
    format_project_path,
)

LOGGER = get_logger("topic_model")


# =========================
# 1) 路径与常量配置
# =========================
INPUT_XLSX = COMMENTS_WITH_SENTIMENT_XLSX
INPUT_CSV = COMMENTS_WITH_SENTIMENT_CSV

OUTPUT_XLSX = PROCESSED_DATA_DIR / "comments_with_topics.xlsx"
OUTPUT_CSV = PROCESSED_DATA_DIR / "comments_with_topics.csv"

TABLES_DIR = OUTPUTS_DIR / "tables"
REPORT_FILE = REPORTS_DIR / "topic_model_report.txt"
CASE_SAMPLE_FILE = REPORTS_DIR / "topic_case_samples.txt"
TOPIC_SUMMARY_JSON = REPORTS_DIR / "topic_summary.json"

KEYWORDS_OVERALL_FILE = TABLES_DIR / "topic_keywords_overall.csv"
KEYWORDS_TRACK_FILE = TABLES_DIR / "topic_keywords_by_track.csv"
KEYWORDS_PLATFORM_FILE = TABLES_DIR / "topic_keywords_by_platform.csv"
KEYWORDS_NEGATIVE_FILE = TABLES_DIR / "topic_keywords_negative.csv"

FIG_OVERALL_FILE = FIGURES_DIR / "topic_distribution_overall_bar.png"
FIG_TRACK_FILE = FIGURES_DIR / "topic_distribution_by_track.png"
FIG_PLATFORM_FILE = FIGURES_DIR / "topic_distribution_by_platform.png"
FIG_NEGATIVE_FILE = FIGURES_DIR / "topic_distribution_negative_bar.png"

STOPWORDS_FILE = RAW_DATA_DIR / "stopwords.txt"

RANDOM_STATE = GENERAL_SETTINGS.random_seed
TOP_N_WORDS = TOPIC_MODEL_SETTINGS.top_n_words

DEFAULT_TOPICS = {
    "overall": TOPIC_MODEL_SETTINGS.overall_topics,
    "track": TOPIC_MODEL_SETTINGS.track_topics,
    "platform": TOPIC_MODEL_SETTINGS.platform_topics,
    "negative": TOPIC_MODEL_SETTINGS.negative_topics,
}

REQUIRED_COLUMNS = ["平台", "评论时间", "细分赛道", "评论文本", "情绪标签", "情绪预测置信度"]
LABEL_CN_MAP = {"positive": "正向", "neutral": "中性", "negative": "负向"}
LABEL_ORDER = ["正向", "中性", "负向"]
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
    "这个",
    "那个",
    "这些",
    "这种",
    "这样",
    "那样",
    "真的",
    "感觉",
    "就是",
    "还是",
    "知道",
    "觉得",
    "现在",
    "已经",
    "一直",
    "还有",
    "不过",
    "东西",
    "这款",
    "款式",
    "很多",
    "不少",
    "然后",
    "一个",
    "一些",
    "比较",
    "非常",
    "特别",
    "以及",
    "因为",
    "所以",
    "可能",
    "已经",
    "如果",
    "但是",
    "而且",
    "并且",
    "没有",
    "不是",
    "可以",
    "不会",
    "不能",
    "我们",
    "你们",
    "他们",
    "自己",
    "大家",
    "时候",
    "一下",
    "有点",
    "一点",
    "一下子",
    "啊",
    "呀",
    "嘛",
    "吧",
    "呗",
    "哦",
    "嗯",
    "哈哈",
    "哈哈哈",
}


def ensure_topic_dirs() -> None:
    """创建主题建模所需目录。"""
    ensure_directories()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_input_data() -> Tuple[pd.DataFrame, Path]:
    """读取输入数据：优先 xlsx，不存在回退 csv。"""
    return load_tabular_data(
        INPUT_XLSX,
        INPUT_CSV,
        "未找到情绪结果文件：",
        parquet_path=COMMENTS_WITH_SENTIMENT_PARQUET,
    )


def normalize_sentiment_label(value: object) -> str:
    """统一情绪标签到中文三类（正向/中性/负向）。"""
    if pd.isna(value):
        return "中性"
    text = str(value).strip()
    if not text:
        return "中性"
    lower_text = text.lower()
    if lower_text in LABEL_CN_MAP:
        return LABEL_CN_MAP[lower_text]
    if text in LABEL_ORDER:
        return text
    if text in {"正面", "积极"}:
        return "正向"
    if text in {"中立"}:
        return "中性"
    if text in {"负面", "消极"}:
        return "负向"
    return text


def validate_and_prepare_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """检查关键字段并构建分析临时数据。"""
    missing = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing:
        raise KeyError(
            "输入数据缺少关键字段，无法进行主题建模。"
            f"\n缺失字段：{missing}"
            f"\n当前字段：{list(raw_df.columns)}"
        )

    df = raw_df.copy()
    df["评论文本"] = df["评论文本"].fillna("").astype(str)
    df["情绪标签"] = df["情绪标签"].apply(normalize_sentiment_label)
    df["情绪预测置信度"] = pd.to_numeric(df["情绪预测置信度"], errors="coerce")

    df = ensure_platform_category_column(df, inplace=True)
    df = ensure_track_column(df, inplace=True)

    # 统一解析时间，便于后续报表使用
    df["评论时间_解析"] = parse_datetime_series(df["评论时间"])
    return df


def load_stopwords() -> set[str]:
    """优先读取外部停用词，若不存在则使用内置停用词。"""
    stopwords = set(BASE_STOPWORDS)
    if STOPWORDS_FILE.exists():
        with STOPWORDS_FILE.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                word = line.strip()
                if word:
                    stopwords.add(word)
    return stopwords


def basic_clean_text(text: str) -> str:
    """
    文本基础清洗：
    - 保留原语义，不做激进清理
    - 去除多余空白和控制字符
    """
    cleaned = str(text).replace("\u3000", " ")
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def tokenize_text(text: str, stopwords: set[str]) -> List[str]:
    """
    使用 jieba 分词并过滤无意义词：
    - 过滤长度为 1 的词
    - 过滤停用词
    - 过滤纯符号
    """
    kept: List[str] = []
    if TOPIC_MODEL_SETTINGS.use_pos_filter and pseg is not None:
        token_iter = ((item.word, item.flag) for item in pseg.cut(text))
    else:
        token_iter = ((token, "") for token in jieba.lcut(text, cut_all=False))

    for token, flag in token_iter:
        t = token.strip()
        if not t:
            continue
        if len(t) < TOPIC_MODEL_SETTINGS.min_token_length:
            continue
        if t in stopwords:
            continue
        # 至少包含中文/英文/数字之一
        if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", t):
            continue
        if (
            TOPIC_MODEL_SETTINGS.use_pos_filter
            and flag
            and t not in TOPIC_MODEL_SETTINGS.business_terms_whitelist
            and not any(flag.startswith(prefix) for prefix in TOPIC_MODEL_SETTINGS.allowed_pos_prefixes)
        ):
            continue
        kept.append(t)
    return kept


def suggest_topic_name(keywords: Sequence[str]) -> str:
    """根据主题关键词给出候选命名建议（可人工再修正）。"""
    words = [w for w in keywords if w]
    if not words:
        return "待人工命名主题"

    text = " ".join(words[:8])
    if any(k in text for k in ["价格", "涨价", "贵", "性价比", "优惠"]):
        return "价格与性价比主题"
    if any(k in text for k in ["质量", "做工", "品控", "故障", "生锈", "瑕疵", "翻车"]):
        return "质量与品控主题"
    if any(k in text for k in ["物流", "发货", "快递", "配送", "到货"]):
        return "物流与履约主题"
    if any(k in text for k in ["客服", "售后", "服务", "态度", "退款", "退货"]):
        return "客服与售后主题"
    if any(k in text for k in ["广告", "营销", "宣传", "推广", "种草"]):
        return "营销传播主题"
    if any(k in text for k in ["外观", "颜值", "设计", "包装"]):
        return "外观设计主题"
    if any(k in text for k in ["功能", "性能", "配置", "体验", "使用"]):
        return "功能体验主题"
    return f"{'、'.join(words[:2])}主题"


def _fallback_topic_result(
    df_sub: pd.DataFrame,
    group_name: str,
    level_name: str,
    tokens_col: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    当子集样本过少或词表规模不足时，回退为频次结果。

    返回：
    - assignment_df: 每条评论的主题归属（统一 T1）
    - keywords_df: 关键词表（从词频提取）
    """
    assign = pd.DataFrame(index=df_sub.index)
    assign["主题ID"] = "T1"
    assign["主题置信度"] = 1.0

    token_counter: Counter[str] = Counter()
    for tokens in df_sub[tokens_col]:
        token_counter.update(tokens)
    top_words = [w for w, _ in token_counter.most_common(TOP_N_WORDS)]
    if not top_words:
        top_words = ["样本不足"]

    topic_name = suggest_topic_name(top_words)
    assign["主题名称建议"] = topic_name

    keywords_df = pd.DataFrame(
        [
            {
                "层级": level_name,
                "分组": group_name,
                "主题ID": "T1",
                "主题名称建议": topic_name,
                "关键词": ", ".join(top_words),
                "关键词列表": top_words,
                "评论量": int(len(df_sub)),
                "占比": 1.0,
                "主题数": 1,
            }
        ]
    )
    return assign, keywords_df


def run_lda_for_subset(
    df_sub: pd.DataFrame,
    group_name: str,
    level_name: str,
    n_topics: int,
    tokens_col: str = "分词列表",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    对某个子集执行 LDA 并返回：
    1) 评论主题归属结果
    2) 主题关键词结果
    """
    work_df = df_sub.copy()
    work_df["分词文本"] = work_df[tokens_col].apply(lambda x: " ".join(x) if isinstance(x, list) else "")
    work_df = work_df[work_df["分词文本"].str.strip() != ""].copy()

    if len(work_df) < TOPIC_MODEL_SETTINGS.min_subset_size:
        return _fallback_topic_result(work_df, group_name, level_name, tokens_col)

    vectorizer = CountVectorizer(
        token_pattern=r"(?u)\b\w+\b",
        min_df=1 if len(work_df) < 100 else 2,
        max_df=0.95,
    )

    dtm = vectorizer.fit_transform(work_df["分词文本"])
    vocab_size = int(dtm.shape[1])
    if vocab_size < TOPIC_MODEL_SETTINGS.min_vocab_size:
        return _fallback_topic_result(work_df, group_name, level_name, tokens_col)

    topic_count = max(1, min(int(n_topics), int(dtm.shape[0]), int(vocab_size)))
    lda = LatentDirichletAllocation(
        n_components=topic_count,
        random_state=RANDOM_STATE,
        learning_method="batch",
        max_iter=30,
    )
    topic_matrix = lda.fit_transform(dtm)

    dominant_topic_idx = topic_matrix.argmax(axis=1) + 1
    dominant_conf = topic_matrix.max(axis=1)

    # 提取每个主题关键词
    words = vectorizer.get_feature_names_out()
    topic_name_map: Dict[str, str] = {}
    keyword_rows: List[Dict[str, object]] = []
    topic_volume_counter = Counter(dominant_topic_idx.tolist())

    for i, topic_weights in enumerate(lda.components_, start=1):
        top_indices = topic_weights.argsort()[::-1][:TOP_N_WORDS]
        top_words = [words[idx] for idx in top_indices]
        topic_id = f"T{i}"
        topic_name = suggest_topic_name(top_words)
        topic_name_map[topic_id] = topic_name

        volume = int(topic_volume_counter.get(i, 0))
        ratio = float(volume / len(work_df)) if len(work_df) > 0 else 0.0
        keyword_rows.append(
            {
                "层级": level_name,
                "分组": group_name,
                "主题ID": topic_id,
                "主题名称建议": topic_name,
                "关键词": ", ".join(top_words),
                "关键词列表": top_words,
                "评论量": volume,
                "占比": round(ratio, 4),
                "主题数": topic_count,
            }
        )

    assign_df = pd.DataFrame(index=work_df.index)
    assign_df["主题ID"] = [f"T{i}" for i in dominant_topic_idx]
    assign_df["主题置信度"] = np.round(dominant_conf, 4)
    assign_df["主题名称建议"] = assign_df["主题ID"].map(topic_name_map)

    keyword_df = pd.DataFrame(keyword_rows).sort_values("主题ID").reset_index(drop=True)
    return assign_df, keyword_df


def assign_topics_for_groups(
    df: pd.DataFrame,
    group_col: Optional[str],
    level_name: str,
    n_topics: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    对指定层级进行主题建模：
    - group_col = None：表示全量
    - group_col = 某列：按该列分组分别建模
    """
    result_assign = pd.DataFrame(index=df.index)
    result_assign["主题ID"] = pd.NA
    result_assign["主题置信度"] = np.nan
    result_assign["主题名称建议"] = pd.NA

    keyword_tables: List[pd.DataFrame] = []

    if group_col is None:
        assign_df, keyword_df = run_lda_for_subset(
            df_sub=df,
            group_name="全量",
            level_name=level_name,
            n_topics=n_topics,
        )
        result_assign.loc[assign_df.index, "主题ID"] = assign_df["主题ID"]
        result_assign.loc[assign_df.index, "主题置信度"] = assign_df["主题置信度"]
        result_assign.loc[assign_df.index, "主题名称建议"] = assign_df["主题名称建议"]
        keyword_tables.append(keyword_df)
    else:
        if group_col == "细分赛道":
            group_values = ordered_track_names(df[group_col].dropna().unique().tolist())
        else:
            group_values = list(dict.fromkeys(df[group_col].dropna().astype(str).tolist()))

        for group_value in group_values:
            group_df = df[df[group_col].astype(str) == str(group_value)]
            if group_df.empty:
                continue
            group_name = str(group_value)
            assign_df, keyword_df = run_lda_for_subset(
                df_sub=group_df,
                group_name=group_name,
                level_name=level_name,
                n_topics=n_topics,
            )
            result_assign.loc[assign_df.index, "主题ID"] = assign_df["主题ID"]
            result_assign.loc[assign_df.index, "主题置信度"] = assign_df["主题置信度"]
            result_assign.loc[assign_df.index, "主题名称建议"] = assign_df["主题名称建议"]
            keyword_tables.append(keyword_df)

    keywords_merged = (
        pd.concat(keyword_tables, ignore_index=True)
        if keyword_tables
        else pd.DataFrame(
            columns=["层级", "分组", "主题ID", "主题名称建议", "关键词", "关键词列表", "评论量", "占比", "主题数"]
        )
    )
    return result_assign, keywords_merged


def save_keywords_tables(
    overall_keywords: pd.DataFrame,
    track_keywords: pd.DataFrame,
    platform_keywords: pd.DataFrame,
    negative_keywords: pd.DataFrame,
) -> None:
    """保存主题关键词表。"""
    track_keywords = sort_by_track_column(track_keywords, track_col="分组")
    save_csv_utf8(overall_keywords, KEYWORDS_OVERALL_FILE, index=False)
    save_csv_utf8(track_keywords, KEYWORDS_TRACK_FILE, index=False)
    save_csv_utf8(platform_keywords, KEYWORDS_PLATFORM_FILE, index=False)
    save_csv_utf8(negative_keywords, KEYWORDS_NEGATIVE_FILE, index=False)


def plot_distribution_bar(series: pd.Series, title: str, output_path: Path) -> None:
    """绘制通用柱状图。"""
    if series.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(series.index.astype(str), series.values, color="#4C78A8", edgecolor="white")
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("主题")
    ax.set_ylabel("评论量")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    plt.xticks(rotation=35, ha="right")
    for bar in bars:
        y = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, y, f"{int(y)}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_group_stacked_distribution(
    crosstab_df: pd.DataFrame,
    title: str,
    output_path: Path,
    xlabel: str,
) -> None:
    """绘制分组主题分布堆叠图（用于赛道/平台）。"""
    if crosstab_df.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    crosstab_df.plot(kind="bar", stacked=True, ax=ax, width=0.8, colormap="tab20")
    ax.set_title(title, fontsize=14)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("评论量")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(title="主题ID", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def build_risk_topic_counts(negative_keywords: pd.DataFrame) -> Dict[str, int]:
    """
    从负向主题关键词推断风险主题计数（用于预警模块兼容）。
    warning_engine 目前会读取 topic_counts['quality']。
    """
    risk_dict = {
        "quality": 0,
        "price": 0,
        "service": 0,
        "logistics": 0,
        "marketing": 0,
    }
    if negative_keywords.empty:
        return risk_dict

    for _, row in negative_keywords.iterrows():
        keywords = str(row.get("关键词", ""))
        volume = int(row.get("评论量", 0))
        text = keywords.lower()

        if any(k in text for k in ["质量", "做工", "品控", "故障", "生锈", "瑕疵", "翻车"]):
            risk_dict["quality"] += volume
        if any(k in text for k in ["价格", "涨价", "贵", "性价比", "溢价"]):
            risk_dict["price"] += volume
        if any(k in text for k in ["客服", "售后", "服务", "态度", "退款", "退货"]):
            risk_dict["service"] += volume
        if any(k in text for k in ["物流", "快递", "配送", "发货", "到货"]):
            risk_dict["logistics"] += volume
        if any(k in text for k in ["广告", "营销", "宣传", "推广", "种草"]):
            risk_dict["marketing"] += volume
    return risk_dict


def pick_topic_samples(
    df: pd.DataFrame,
    topic_id_col: str,
    topic_name_col: str,
    topic_conf_col: str,
    sample_per_topic: int = TOPIC_MODEL_SETTINGS.sample_per_topic,
) -> List[str]:
    """抽取每个主题的代表性样本评论。"""
    lines: List[str] = []
    valid_df = df[df[topic_id_col].notna()].copy()
    if valid_df.empty:
        lines.append("无可用主题样本。")
        return lines

    valid_df = valid_df.sort_values(by=[topic_conf_col], ascending=False)
    for topic_id, sub_df in valid_df.groupby(topic_id_col):
        topic_name = str(sub_df[topic_name_col].iloc[0]) if topic_name_col in sub_df.columns else ""
        lines.append(f"[{topic_id}] {topic_name}")
        lines.append("-" * 70)
        top_df = sub_df.head(sample_per_topic)
        for idx, (_, row) in enumerate(top_df.iterrows(), start=1):
            text_preview = str(row["评论文本"]).replace("\n", " ").strip()
            if len(text_preview) > 150:
                text_preview = text_preview[:147] + "..."
            conf = row.get(topic_conf_col, np.nan)
            conf_str = f"{float(conf):.4f}" if pd.notna(conf) else "NA"
            lines.append(f"{idx:02d}. [置信度={conf_str}] {text_preview}")
        lines.append("")
    return lines


def write_case_samples(df: pd.DataFrame) -> None:
    """输出主题代表样本文件。"""
    lines: List[str] = []
    lines.append("主题代表评论样本")
    lines.append("=" * 70)
    lines.append(f"总评论数：{len(df)}")
    lines.append("")

    lines.append("一、全量主题样本")
    lines.append("=" * 70)
    lines.extend(
        pick_topic_samples(
            df=df,
            topic_id_col="主题_全量ID",
            topic_name_col="主题_全量名称建议",
            topic_conf_col="主题_全量置信度",
        )
    )
    lines.append("")

    lines.append("二、负向评论主题样本（重点）")
    lines.append("=" * 70)
    neg_df = df[df["情绪标签"] == "负向"].copy()
    lines.extend(
        pick_topic_samples(
            df=neg_df,
            topic_id_col="主题_负向ID",
            topic_name_col="主题_负向名称建议",
            topic_conf_col="主题_负向置信度",
        )
    )
    lines.append("")

    write_text_utf8(CASE_SAMPLE_FILE, "\n".join(lines))


def build_topic_report(
    input_path: Path,
    df: pd.DataFrame,
    overall_keywords: pd.DataFrame,
    track_keywords: pd.DataFrame,
    platform_keywords: pd.DataFrame,
    negative_keywords: pd.DataFrame,
    selected_font: str,
) -> str:
    """自动生成主题解释报告文本。"""
    lines: List[str] = []
    lines.append("主题建模分析报告")
    lines.append("=" * 70)
    lines.append(f"输入文件：{format_project_path(input_path)}")
    lines.append(f"总评论量：{len(df)}")
    lines.append(f"中文字体：{selected_font}")
    lines.append("")

    # 1) 全量主要主题
    lines.append("一、全量主要主题")
    if overall_keywords.empty:
        lines.append("- 无可用全量主题结果。")
    else:
        for _, row in overall_keywords.sort_values("评论量", ascending=False).iterrows():
            lines.append(
                f"- {row['主题ID']} | 命名建议：{row['主题名称建议']} | "
                f"关键词：{row['关键词']} | 占比：{float(row['占比']) * 100:.2f}%"
            )
    lines.append("")

    # 2) 各平台差异主题
    lines.append("二、各平台差异主题")
    if platform_keywords.empty:
        lines.append("- 无可用平台主题结果。")
    else:
        for platform, sub_df in platform_keywords.groupby("分组"):
            top_row = sub_df.sort_values("评论量", ascending=False).head(1)
            if top_row.empty:
                continue
            row = top_row.iloc[0]
            lines.append(
                f"- {platform}：主导主题 {row['主题ID']}（{row['主题名称建议']}），关键词：{row['关键词']}"
            )
    lines.append("")

    # 3) 各赛道差异主题
    lines.append("三、各赛道差异主题")
    if track_keywords.empty:
        lines.append("- 无可用赛道主题结果。")
    else:
        for track in ordered_track_names(track_keywords["分组"].dropna().astype(str).tolist()):
            sub_df = track_keywords[track_keywords["分组"].astype(str) == track]
            top_row = sub_df.sort_values("评论量", ascending=False).head(1)
            if top_row.empty:
                continue
            row = top_row.iloc[0]
            lines.append(
                f"- {track}：主导主题 {row['主题ID']}（{row['主题名称建议']}），关键词：{row['关键词']}"
            )
    lines.append("")

    # 4) 负向核心问题主题
    lines.append("四、负向评论核心问题主题")
    if negative_keywords.empty:
        lines.append("- 当前未提取到负向评论主题。")
    else:
        for _, row in negative_keywords.sort_values("评论量", ascending=False).iterrows():
            lines.append(
                f"- {row['主题ID']} | 命名建议：{row['主题名称建议']} | "
                f"关键词：{row['关键词']} | 评论量：{int(row['评论量'])}"
            )
    lines.append("")

    # 5) 预警可用主题发现
    risk_counts = build_risk_topic_counts(negative_keywords)
    lines.append("五、可用于后续预警的主题发现")
    lines.append(f"- 风险主题统计：{risk_counts}")
    if risk_counts.get("quality", 0) > 0:
        lines.append("- 质量/品控相关负向主题已出现，建议纳入优先预警。")
    if risk_counts.get("service", 0) > 0:
        lines.append("- 客服/售后相关主题有暴露，建议关注投诉闭环。")
    if risk_counts.get("price", 0) > 0:
        lines.append("- 价格敏感问题明显，建议结合活动节点做价格舆情监控。")
    if sum(risk_counts.values()) == 0:
        lines.append("- 暂未识别出高频风险主题，建议持续观察。")
    lines.append("")

    lines.append("六、输出文件")
    lines.append(f"- 全量主题结果：{format_project_path(OUTPUT_XLSX)}")
    lines.append(f"- 全量主题结果：{format_project_path(OUTPUT_CSV)}")
    lines.append(f"- 全量主题结果：{format_project_path(COMMENTS_WITH_TOPICS_PARQUET)}")
    lines.append(f"- 全量关键词表：{format_project_path(KEYWORDS_OVERALL_FILE)}")
    lines.append(f"- 赛道关键词表：{format_project_path(KEYWORDS_TRACK_FILE)}")
    lines.append(f"- 平台关键词表：{format_project_path(KEYWORDS_PLATFORM_FILE)}")
    lines.append(f"- 负向关键词表：{format_project_path(KEYWORDS_NEGATIVE_FILE)}")
    lines.append(f"- 主题样本：{format_project_path(CASE_SAMPLE_FILE)}")
    return "\n".join(lines)


def run_topic_model(
    df: Optional[pd.DataFrame] = None,
    n_topics_overall: int = DEFAULT_TOPICS["overall"],
    n_topics_track: int = DEFAULT_TOPICS["track"],
    n_topics_platform: int = DEFAULT_TOPICS["platform"],
    n_topics_negative: int = DEFAULT_TOPICS["negative"],
) -> Dict[str, object]:
    """
    执行主题建模主流程。

    说明：
    - 若传入 df 且包含“情绪标签”等关键列，则优先使用传入数据。
    - 否则自动读取 comments_with_sentiment.*。
    """
    ensure_topic_dirs()
    selected_font = setup_matplotlib_chinese_font(plt, fm)

    if df is not None and all(col in df.columns for col in REQUIRED_COLUMNS):
        raw_df = df.copy()
        input_path = Path("来自函数参数 df")
        LOGGER.info("使用函数参数 df 作为输入。")
    else:
        raw_df, input_path = load_input_data()
        LOGGER.info("已读取输入文件：%s", format_project_path(input_path))

    data_df = validate_and_prepare_df(raw_df)
    stopwords = load_stopwords()

    # 文本清洗 + 分词
    data_df["评论文本_清洗"] = data_df["评论文本"].apply(basic_clean_text)
    data_df["分词列表"] = data_df["评论文本_清洗"].apply(lambda x: tokenize_text(x, stopwords))
    data_df["分词数量"] = data_df["分词列表"].apply(len)

    # 全量主题
    overall_assign, overall_keywords = assign_topics_for_groups(
        df=data_df,
        group_col=None,
        level_name="全量",
        n_topics=n_topics_overall,
    )
    data_df["主题_全量ID"] = overall_assign["主题ID"]
    data_df["主题_全量名称建议"] = overall_assign["主题名称建议"]
    data_df["主题_全量置信度"] = overall_assign["主题置信度"]

    # 赛道主题
    track_assign, track_keywords = assign_topics_for_groups(
        df=data_df,
        group_col="细分赛道",
        level_name="赛道",
        n_topics=n_topics_track,
    )
    data_df["主题_赛道ID"] = track_assign["主题ID"]
    data_df["主题_赛道名称建议"] = track_assign["主题名称建议"]
    data_df["主题_赛道置信度"] = track_assign["主题置信度"]

    # 平台主题
    platform_assign, platform_keywords = assign_topics_for_groups(
        df=data_df,
        group_col="平台类别",
        level_name="平台",
        n_topics=n_topics_platform,
    )
    data_df["主题_平台ID"] = platform_assign["主题ID"]
    data_df["主题_平台名称建议"] = platform_assign["主题名称建议"]
    data_df["主题_平台置信度"] = platform_assign["主题置信度"]

    # 负向主题（重点）
    negative_df = data_df[data_df["情绪标签"] == "负向"].copy()
    if negative_df.empty:
        negative_assign = pd.DataFrame(index=data_df.index)
        negative_assign["主题ID"] = pd.NA
        negative_assign["主题名称建议"] = pd.NA
        negative_assign["主题置信度"] = np.nan
        negative_keywords = pd.DataFrame(
            columns=["层级", "分组", "主题ID", "主题名称建议", "关键词", "关键词列表", "评论量", "占比", "主题数"]
        )
    else:
        negative_assign_sub, negative_keywords = assign_topics_for_groups(
            df=negative_df,
            group_col=None,
            level_name="负向",
            n_topics=n_topics_negative,
        )
        negative_assign = pd.DataFrame(index=data_df.index)
        negative_assign["主题ID"] = pd.NA
        negative_assign["主题名称建议"] = pd.NA
        negative_assign["主题置信度"] = np.nan
        negative_assign.loc[negative_assign_sub.index, "主题ID"] = negative_assign_sub["主题ID"]
        negative_assign.loc[negative_assign_sub.index, "主题名称建议"] = negative_assign_sub["主题名称建议"]
        negative_assign.loc[negative_assign_sub.index, "主题置信度"] = negative_assign_sub["主题置信度"]

    data_df["主题_负向ID"] = negative_assign["主题ID"]
    data_df["主题_负向名称建议"] = negative_assign["主题名称建议"]
    data_df["主题_负向置信度"] = negative_assign["主题置信度"]

    # 输出主题结果主表
    output_df = data_df.drop(columns=["分词列表"], errors="ignore").copy()
    saved_paths = save_standard_outputs(
        output_df,
        csv_path=OUTPUT_CSV,
        xlsx_path=OUTPUT_XLSX,
        parquet_path=COMMENTS_WITH_TOPICS_PARQUET,
        index=False,
    )

    # 输出关键词表
    save_keywords_tables(
        overall_keywords=overall_keywords,
        track_keywords=track_keywords,
        platform_keywords=platform_keywords,
        negative_keywords=negative_keywords,
    )

    # 图表输出
    overall_dist = data_df["主题_全量ID"].value_counts().sort_index()
    plot_distribution_bar(overall_dist, "全量主题分布", FIG_OVERALL_FILE)

    track_dist = pd.crosstab(data_df["细分赛道"], data_df["主题_赛道ID"])
    track_dist = reindex_track_axis(track_dist, axis="index", fill_value=0)
    plot_group_stacked_distribution(track_dist, "各细分赛道主题分布", FIG_TRACK_FILE, "细分赛道")

    platform_dist = pd.crosstab(data_df["平台类别"], data_df["主题_平台ID"])
    platform_dist = platform_dist.reindex(ordered_platform_categories(platform_dist.index), fill_value=0)
    plot_group_stacked_distribution(platform_dist, "各平台类别主题分布", FIG_PLATFORM_FILE, "平台类别")

    negative_dist = data_df["主题_负向ID"].value_counts().sort_index()
    plot_distribution_bar(negative_dist, "负向评论主题分布", FIG_NEGATIVE_FILE)

    # 样本案例与报告
    write_case_samples(data_df)
    report_text = build_topic_report(
        input_path=input_path,
        df=data_df,
        overall_keywords=overall_keywords,
        track_keywords=track_keywords,
        platform_keywords=platform_keywords,
        negative_keywords=negative_keywords,
        selected_font=selected_font,
    )
    write_text_utf8(REPORT_FILE, report_text)

    # 兼容 warning_engine 的摘要输出
    risk_topic_counts = build_risk_topic_counts(negative_keywords)
    summary = {
        "total_rows": int(len(data_df)),
        "overall_topic_distribution": {k: int(v) for k, v in overall_dist.to_dict().items()},
        "negative_topic_distribution": {k: int(v) for k, v in negative_dist.to_dict().items()},
        "topic_counts": risk_topic_counts,  # 兼容 warning_engine 的字段名
        "keyword_tables": {
            "overall": format_project_path(KEYWORDS_OVERALL_FILE),
            "track": format_project_path(KEYWORDS_TRACK_FILE),
            "platform": format_project_path(KEYWORDS_PLATFORM_FILE),
            "negative": format_project_path(KEYWORDS_NEGATIVE_FILE),
        },
    }
    write_text_utf8(TOPIC_SUMMARY_JSON, json.dumps(summary, ensure_ascii=False, indent=2))

    LOGGER.info("主题结果已保存：%s", format_project_path(saved_paths["xlsx"] or OUTPUT_XLSX))
    LOGGER.info("主题结果已保存：%s", format_project_path(saved_paths["csv"] or OUTPUT_CSV))
    if saved_paths["parquet"] is not None:
        LOGGER.info("主题结果已保存：%s", format_project_path(saved_paths["parquet"]))
    LOGGER.info("关键词表已保存到：%s", format_project_path(TABLES_DIR))
    LOGGER.info("图表已保存到：%s", format_project_path(FIGURES_DIR))
    LOGGER.info("报告：%s", format_project_path(REPORT_FILE))
    LOGGER.info("样本：%s", format_project_path(CASE_SAMPLE_FILE))
    return summary


def main() -> None:
    """脚本入口。"""
    try:
        run_topic_model()
    except Exception as exc:
        LOGGER.exception("运行失败：%s", exc)
        raise


if __name__ == "__main__":
    main()
