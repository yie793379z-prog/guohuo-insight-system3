"""业务参数集中配置。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class GeneralSettings:
    """全局通用参数。"""

    random_seed: int = 42


@dataclass(frozen=True)
class SamplingSettings:
    """标注抽样相关参数。"""

    total_sample_size: int = 400


@dataclass(frozen=True)
class SentimentModelSettings:
    """情绪模型训练参数。"""

    test_size: float = 0.2


@dataclass(frozen=True)
class TopicModelSettings:
    """主题建模相关参数。"""

    top_n_words: int = 12
    overall_topics: int = 8
    track_topics: int = 4
    platform_topics: int = 4
    negative_topics: int = 5
    sample_per_topic: int = 5
    min_subset_size: int = 5
    min_vocab_size: int = 3
    min_token_length: int = 2
    use_pos_filter: bool = True
    empty_topic_value: str = "未分配主题"
    empty_topic_display: str = "无有效主题（文本信息不足）"
    allowed_pos_prefixes: Tuple[str, ...] = (
        "n",
        "nr",
        "ns",
        "nt",
        "nz",
        "vn",
        "an",
        "a",
        "v",
        "eng",
    )
    business_terms_whitelist: Tuple[str, ...] = (
        "价格",
        "性价比",
        "优惠",
        "质量",
        "品控",
        "做工",
        "物流",
        "发货",
        "配送",
        "到货",
        "客服",
        "售后",
        "退款",
        "退货",
        "外观",
        "颜值",
        "设计",
        "包装",
        "功能",
        "性能",
        "体验",
        "配置",
        "营销",
        "宣传",
        "推广",
        "种草",
        "续航",
        "口感",
        "成分",
        "保湿",
        "香味",
        "效果",
    )


@dataclass(frozen=True)
class WarningSettings:
    """趋势预警阈值参数。"""

    history_window: int = 6
    min_history_points: int = 3
    std_k: float = 2.5
    mom_threshold: float = 0.8
    ratio_abs_increase: float = 0.08
    min_total_count: int = 30
    min_negative_count: int = 8
    min_topic_count: int = 6
    consultation_ratio_threshold: float = 0.15
    consultation_min_count: int = 8
    max_topics_per_group: int = 5
    max_tracks_for_plot: int = 8
    max_events_for_case_samples: int = 12
    sample_per_event: int = 5


@dataclass(frozen=True)
class DisplaySettings:
    """展示层配置。"""

    plotly_font_family: str = "PingFang SC, Microsoft YaHei, SimHei, sans-serif"
    max_home_trend_months: int = 24
    matplotlib_font_candidates: Tuple[str, ...] = (
        "Hiragino Sans GB",
        "PingFang SC",
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
    )


GENERAL_SETTINGS = GeneralSettings()
SAMPLING_SETTINGS = SamplingSettings()
SENTIMENT_MODEL_SETTINGS = SentimentModelSettings()
TOPIC_MODEL_SETTINGS = TopicModelSettings()
WARNING_SETTINGS = WarningSettings()
DISPLAY_SETTINGS = DisplaySettings()
