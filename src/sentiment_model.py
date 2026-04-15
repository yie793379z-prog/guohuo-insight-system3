"""监督式情绪分类脚本：基于人工标注样本训练模型并预测全量评论。"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.io_utils import load_tabular_data, save_standard_outputs
from src.utils.log_utils import get_logger
from src.utils.plot_utils import configure_matplotlib_environment, setup_matplotlib_chinese_font
from src.utils.track_utils import ensure_track_column
from settings import GENERAL_SETTINGS, SENTIMENT_MODEL_SETTINGS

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
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        precision_recall_fscore_support,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ModuleNotFoundError("缺少 scikit-learn 依赖，请先执行：pip install scikit-learn") from exc

from config import (
    COMMENTS_CLEAN_PARQUET,
    COMMENTS_CLEAN_CSV,
    COMMENTS_CLEAN_XLSX,
    COMMENTS_WITH_SENTIMENT_PARQUET,
    COMMENTS_WITH_SENTIMENT_CSV,
    COMMENTS_WITH_SENTIMENT_XLSX,
    FIGURES_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    SENTIMENT_MODEL_REPORT_TXT,
    SENTIMENT_SUMMARY_JSON,
    ensure_directories,
    format_project_path,
)

LOGGER = get_logger("sentiment_model")


# =========================
# 1) 常量与路径配置
# =========================
ANNOTATION_XLSX = PROCESSED_DATA_DIR / "sentiment_annotation_sample_filled.xlsx"
ANNOTATION_CSV = PROCESSED_DATA_DIR / "sentiment_annotation_sample_filled.csv"

ERROR_CASE_FILE = REPORTS_DIR / "sentiment_error_cases.txt"
TYPICAL_SAMPLE_FILE = REPORTS_DIR / "sentiment_prediction_samples.txt"
CONFUSION_MATRIX_FILE = FIGURES_DIR / "sentiment_confusion_matrix.png"
MODEL_METRICS_JSON = REPORTS_DIR / "sentiment_model_metrics.json"

LABEL_ORDER = ["正向", "中性", "负向"]
EN_LABEL_MAP = {"positive": "正向", "neutral": "中性", "negative": "负向"}
CN_TO_EN_LABEL_MAP = {"正向": "positive", "中性": "neutral", "负向": "negative"}

RANDOM_STATE = GENERAL_SETTINGS.random_seed
TEST_SIZE = SENTIMENT_MODEL_SETTINGS.test_size


@dataclass
class ModelResult:
    """保存单个模型的评估结果。"""

    model_name: str
    pipeline: Pipeline
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    classification_report_text: str
    confusion_matrix_array: np.ndarray
    y_pred: np.ndarray
    y_prob: np.ndarray


def _load_file_with_fallback(
    xlsx_path: Path,
    csv_path: Path,
    desc: str,
    parquet_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Path]:
    """优先读取 Parquet，不存在则回退到 xlsx/csv。"""
    return load_tabular_data(
        xlsx_path,
        csv_path,
        f"未找到{desc}文件：",
        parquet_path=parquet_path,
    )


def _normalize_label(value: object) -> Optional[str]:
    """把原始情绪标签统一到“正向/中性/负向”，无法识别则返回 None。"""
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None

    lower_text = text.lower()
    if lower_text in EN_LABEL_MAP:
        return EN_LABEL_MAP[lower_text]

    if text in LABEL_ORDER:
        return text

    # 常见同义词兼容
    if text in {"正面", "积极"}:
        return "正向"
    if text in {"中立"}:
        return "中性"
    if text in {"负面", "消极"}:
        return "负向"
    return None


def _select_text_column(df: pd.DataFrame) -> str:
    """自动识别文本列名。"""
    for col in ["评论文本", "评论内容", "评论", "content", "text"]:
        if col in df.columns:
            return col
    raise KeyError("未找到评论文本列，至少需要以下之一：评论文本/评论内容/评论/content/text")


def _prepare_training_data(annotation_df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """
    清洗训练样本：
    1) 只保留标签非空
    2) 统一三分类标签
    3) 只保留文本非空样本
    """
    if "情绪标签" not in annotation_df.columns:
        raise KeyError(f"标注样本缺少“情绪标签”列。当前字段：{list(annotation_df.columns)}")

    text_col = _select_text_column(annotation_df)

    df = annotation_df.copy()
    df[text_col] = df[text_col].fillna("").astype(str).str.strip()
    df["情绪标签_标准"] = df["情绪标签"].apply(_normalize_label)

    # 只保留文本和标签都有效的样本
    df = df[(df[text_col] != "") & (df["情绪标签_标准"].notna())].copy()

    if df.empty:
        raise ValueError("清洗后没有可用于训练的样本，请检查标注文件中的“评论文本”和“情绪标签”。")

    # 检查是否具备三分类训练能力（至少两个类别，每个类别至少 2 条，才能做 stratify 划分）
    label_counts = df["情绪标签_标准"].value_counts()
    valid_class_count = int((label_counts >= 2).sum())
    if valid_class_count < 2:
        raise ValueError(
            "可训练类别不足：至少需要 2 个类别，且每个类别至少 2 条样本，才能进行 stratify 切分。"
            f"\n当前标签分布：{label_counts.to_dict()}"
        )
    return df, text_col


def _build_model_candidates() -> Dict[str, Pipeline]:
    """构建候选模型：至少两个模型用于对比。"""
    # 使用字符级 TF-IDF，避免中文分词依赖，鲁棒性更好。
    tfidf_params = dict(
        analyzer="char",
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.98,
        sublinear_tf=True,
    )

    candidates = {
        "TFIDF+LogisticRegression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_params)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "TFIDF+MultinomialNB": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_params)),
                ("clf", MultinomialNB(alpha=0.6)),
            ]
        ),
    }
    return candidates


def _extract_confidence(model: Pipeline, texts: pd.Series) -> np.ndarray:
    """
    提取预测置信度：
    - 若模型支持 predict_proba，使用最大类别概率
    - 否则尝试 decision_function 做 softmax 近似
    """
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(texts)
        return probs.max(axis=1)

    if hasattr(model, "decision_function"):
        scores = model.decision_function(texts)
        if scores.ndim == 1:
            # 二分类时 decision_function 返回一维，转成两类概率近似
            pos_prob = 1.0 / (1.0 + np.exp(-scores))
            probs = np.column_stack([1 - pos_prob, pos_prob])
        else:
            exp_scores = np.exp(scores - scores.max(axis=1, keepdims=True))
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        return probs.max(axis=1)

    # 非预期路径返回 NaN，避免误写入置信度。
    return np.full(shape=(len(texts),), fill_value=np.nan)


def _evaluate_one_model(
    model_name: str,
    pipeline: Pipeline,
    x_train: pd.Series,
    y_train: pd.Series,
    x_test: pd.Series,
    y_test: pd.Series,
) -> ModelResult:
    """训练并评估一个模型。"""
    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)
    y_prob = _extract_confidence(pipeline, x_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=LABEL_ORDER,
        average="macro",
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        labels=LABEL_ORDER,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred, labels=LABEL_ORDER)

    return ModelResult(
        model_name=model_name,
        pipeline=pipeline,
        accuracy=accuracy,
        precision_macro=float(precision_macro),
        recall_macro=float(recall_macro),
        f1_macro=float(f1_macro),
        classification_report_text=report_text,
        confusion_matrix_array=cm,
        y_pred=np.array(y_pred),
        y_prob=np.array(y_prob),
    )


def _plot_confusion_matrix(cm: np.ndarray, labels: List[str], output_path: Path) -> None:
    """绘制并保存混淆矩阵图。"""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_title("情绪分类混淆矩阵（测试集）", fontsize=13)
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black", fontsize=11)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("样本数", rotation=270, labelpad=15)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _write_error_cases_file(
    test_df: pd.DataFrame,
    text_col: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    output_path: Path,
) -> None:
    """输出测试集误判样本，便于人工复盘模型错误模式。"""
    result_df = test_df.copy()
    result_df["真实标签"] = y_true
    result_df["预测标签"] = y_pred
    result_df["预测置信度"] = y_prob
    result_df["文本长度"] = result_df[text_col].astype(str).str.len()

    error_df = result_df[result_df["真实标签"] != result_df["预测标签"]].copy()
    error_df = error_df.sort_values(by=["预测置信度", "文本长度"], ascending=[False, False])

    lines: List[str] = []
    lines.append("测试集误判样本报告")
    lines.append("=" * 70)
    lines.append(f"测试样本总数：{len(result_df)}")
    lines.append(f"误判样本数：{len(error_df)}")
    lines.append("")

    if error_df.empty:
        lines.append("未发现误判样本。")
    else:
        # 保留前 120 条典型误判，避免报告过长
        for idx, (_, row) in enumerate(error_df.head(120).iterrows(), start=1):
            text_preview = str(row[text_col]).replace("\n", " ").strip()
            if len(text_preview) > 140:
                text_preview = text_preview[:137] + "..."
            lines.append(
                f"{idx:03d}. [真实={row['真实标签']} | 预测={row['预测标签']} | "
                f"置信度={float(row['预测置信度']):.4f}] {text_preview}"
            )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def _write_typical_samples_file(
    predicted_df: pd.DataFrame,
    text_col: str,
    output_path: Path,
    per_label: int = 20,
) -> None:
    """从全量预测结果中抽取每类典型样本各 20 条，便于人工复查。"""
    df = predicted_df.copy()
    df["文本长度"] = df[text_col].astype(str).str.len()

    lines: List[str] = []
    lines.append("全量预测典型样本（按类别）")
    lines.append("=" * 70)
    lines.append(f"全量样本数：{len(df)}")
    lines.append(f"每类抽样条数：{per_label}")
    lines.append("")

    for label in LABEL_ORDER:
        sub = df[df["情绪标签"] == label].copy()
        sub = sub.sort_values(by=["情绪预测置信度", "文本长度"], ascending=[False, False]).head(per_label)
        lines.append(f"[{label}] 共抽取 {len(sub)} 条")
        lines.append("-" * 70)
        if sub.empty:
            lines.append("无可用样本")
            lines.append("")
            continue
        for idx, (_, row) in enumerate(sub.iterrows(), start=1):
            text_preview = str(row[text_col]).replace("\n", " ").strip()
            if len(text_preview) > 140:
                text_preview = text_preview[:137] + "..."
            lines.append(f"{idx:02d}. [置信度={float(row['情绪预测置信度']):.4f}] {text_preview}")
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def _build_model_report_text(
    annotation_path: Path,
    clean_path: str | Path,
    train_size: int,
    test_size: int,
    train_label_dist: Dict[str, int],
    model_results: List[ModelResult],
    best_result: ModelResult,
    full_pred_counts: Dict[str, int],
) -> str:
    """生成主报告文本。"""
    lines: List[str] = []
    lines.append("情绪模型训练与评估报告")
    lines.append("=" * 70)
    lines.append(f"标注样本来源：{format_project_path(annotation_path)}")
    lines.append(f"全量数据来源：{format_project_path(clean_path)}")
    lines.append("")
    lines.append("一、实际使用的标注样本")
    lines.append(f"- 有效标注样本量：{train_size + test_size}")
    lines.append(f"- 训练集大小：{train_size}")
    lines.append(f"- 测试集大小：{test_size}")
    lines.append(f"- 标签分布：{train_label_dist}")
    lines.append("")
    lines.append("二、模型对比结果")

    for result in model_results:
        lines.append(
            f"- {result.model_name}: "
            f"accuracy={result.accuracy:.4f}, "
            f"precision_macro={result.precision_macro:.4f}, "
            f"recall_macro={result.recall_macro:.4f}, "
            f"f1_macro={result.f1_macro:.4f}"
        )

    lines.append("")
    lines.append("三、最终选用模型")
    lines.append(f"- 最优模型：{best_result.model_name}")
    lines.append(
        "- 选择依据：以 f1_macro 为主指标，若并列则比较 accuracy。"
    )
    lines.append(
        f"- 最终指标：accuracy={best_result.accuracy:.4f}, "
        f"precision_macro={best_result.precision_macro:.4f}, "
        f"recall_macro={best_result.recall_macro:.4f}, "
        f"f1_macro={best_result.f1_macro:.4f}"
    )
    lines.append("")
    lines.append("四、分类评估明细（最佳模型）")
    lines.append(best_result.classification_report_text.rstrip())
    lines.append("")
    lines.append("五、全量预测分布")
    lines.append(f"- 全量情绪分布：{full_pred_counts}")
    total = sum(full_pred_counts.values())
    negative_ratio = (full_pred_counts.get("负向", 0) / total) if total else 0.0
    lines.append(f"- 负向占比：{negative_ratio:.4f}")
    lines.append("")
    lines.append("六、输出文件")
    lines.append(f"- 全量预测 XLSX：{format_project_path(COMMENTS_WITH_SENTIMENT_XLSX)}")
    lines.append(f"- 全量预测 CSV：{format_project_path(COMMENTS_WITH_SENTIMENT_CSV)}")
    lines.append(f"- 混淆矩阵图：{format_project_path(CONFUSION_MATRIX_FILE)}")
    lines.append(f"- 误判样本：{format_project_path(ERROR_CASE_FILE)}")
    lines.append(f"- 典型样本：{format_project_path(TYPICAL_SAMPLE_FILE)}")
    lines.append(f"- 指标 JSON：{format_project_path(MODEL_METRICS_JSON)}")
    lines.append(f"- 摘要 JSON：{format_project_path(SENTIMENT_SUMMARY_JSON)}")
    return "\n".join(lines)


def _load_training_sample() -> Tuple[pd.DataFrame, Path]:
    """读取训练标注样本。"""
    return _load_file_with_fallback(
        xlsx_path=ANNOTATION_XLSX,
        csv_path=ANNOTATION_CSV,
        desc="标注样本",
    )


def _load_full_comments_data() -> Tuple[pd.DataFrame, Path]:
    """读取全量待预测评论数据。"""
    return _load_file_with_fallback(
        xlsx_path=COMMENTS_CLEAN_XLSX,
        csv_path=COMMENTS_CLEAN_CSV,
        desc="清洗后评论",
        parquet_path=COMMENTS_CLEAN_PARQUET,
    )


def run_sentiment_model(full_df: Optional[pd.DataFrame] = None) -> Dict[str, object]:
    """
    执行情绪监督学习流程。

    参数：
    - full_df: 可选。若外部已经传入全量数据（例如 run.py），直接使用；
               若不传则脚本内部自动读取 comments_clean.*
    """
    ensure_directories()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    selected_font = setup_matplotlib_chinese_font(plt, fm)

    # 1) 读取并清洗标注样本
    annotation_raw_df, annotation_path = _load_training_sample()
    train_df, train_text_col = _prepare_training_data(annotation_raw_df)

    label_dist = train_df["情绪标签_标准"].value_counts().reindex(LABEL_ORDER, fill_value=0).to_dict()
    LOGGER.info("实际可训练样本量：%s", len(train_df))
    LOGGER.info("标签分布：%s", label_dist)

    # 2) 分层切分训练集/测试集
    x = train_df[train_text_col]
    y = train_df["情绪标签_标准"]
    train_part, test_part = train_test_split(
        train_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    x_train = train_part[train_text_col]
    y_train = train_part["情绪标签_标准"]
    x_test = test_part[train_text_col]
    y_test = test_part["情绪标签_标准"]

    LOGGER.info("训练集大小：%s，测试集大小：%s", len(train_part), len(test_part))

    # 3) 训练两个候选模型并对比
    model_candidates = _build_model_candidates()
    model_results: List[ModelResult] = []

    for model_name, pipeline in model_candidates.items():
        result = _evaluate_one_model(
            model_name=model_name,
            pipeline=pipeline,
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
        )
        model_results.append(result)
        LOGGER.info(
            "%s -> accuracy=%.4f, f1_macro=%.4f",
            model_name,
            result.accuracy,
            result.f1_macro,
        )

    # 按 f1_macro 优先，accuracy 次优，选出最佳模型
    model_results = sorted(
        model_results,
        key=lambda r: (r.f1_macro, r.accuracy),
        reverse=True,
    )
    best_result = model_results[0]
    best_model = best_result.pipeline
    LOGGER.info("最优模型：%s", best_result.model_name)

    # 4) 保存混淆矩阵
    _plot_confusion_matrix(
        cm=best_result.confusion_matrix_array,
        labels=LABEL_ORDER,
        output_path=CONFUSION_MATRIX_FILE,
    )

    # 5) 输出误判样本
    _write_error_cases_file(
        test_df=test_part,
        text_col=train_text_col,
        y_true=y_test.to_numpy(),
        y_pred=best_result.y_pred,
        y_prob=best_result.y_prob,
        output_path=ERROR_CASE_FILE,
    )

    # 6) 全量预测
    if full_df is None:
        full_raw_df, full_path = _load_full_comments_data()
    else:
        full_raw_df = full_df.copy()
        full_path = "来自函数参数 full_df（通常是 data_cleaning 输出）"

    full_text_col = _select_text_column(full_raw_df)
    full_raw_df[full_text_col] = full_raw_df[full_text_col].fillna("").astype(str)
    if "细分赛道" in full_raw_df.columns:
        full_raw_df = ensure_track_column(full_raw_df, inplace=True)

    pred_labels = best_model.predict(full_raw_df[full_text_col])
    pred_conf = _extract_confidence(best_model, full_raw_df[full_text_col])

    output_df = full_raw_df.copy()
    output_df["情绪标签"] = pred_labels
    output_df["情绪预测置信度"] = np.round(pred_conf, 4)
    output_df["sentiment"] = output_df["情绪标签"].map(CN_TO_EN_LABEL_MAP).fillna("neutral")

    # 导出全量预测结果（供 sentiment_analysis_report.py 使用）
    saved_paths = save_standard_outputs(
        output_df,
        csv_path=COMMENTS_WITH_SENTIMENT_CSV,
        xlsx_path=COMMENTS_WITH_SENTIMENT_XLSX,
        parquet_path=COMMENTS_WITH_SENTIMENT_PARQUET,
        index=False,
    )

    # 输出每类典型样本（全量预测）
    _write_typical_samples_file(
        predicted_df=output_df,
        text_col=full_text_col,
        output_path=TYPICAL_SAMPLE_FILE,
        per_label=20,
    )

    full_pred_counts = output_df["情绪标签"].value_counts().reindex(LABEL_ORDER, fill_value=0).to_dict()
    total_full = int(len(output_df))
    negative_ratio = float(full_pred_counts.get("负向", 0) / total_full) if total_full else 0.0

    # 7) 结构化摘要（兼容 warning_engine 读取）
    summary = {
        "total_rows": total_full,
        "negative_ratio": round(negative_ratio, 4),
        "sentiment_counts_cn": {k: int(v) for k, v in full_pred_counts.items()},
        "sentiment_counts": {CN_TO_EN_LABEL_MAP.get(k, k): int(v) for k, v in full_pred_counts.items()},
        "best_model": best_result.model_name,
        "train_sample_size": int(len(train_df)),
        "train_size": int(len(train_part)),
        "test_size": int(len(test_part)),
        "metrics": {
            "accuracy": round(best_result.accuracy, 6),
            "precision_macro": round(best_result.precision_macro, 6),
            "recall_macro": round(best_result.recall_macro, 6),
            "f1_macro": round(best_result.f1_macro, 6),
        },
        "output_csv": format_project_path(COMMENTS_WITH_SENTIMENT_CSV),
        "output_xlsx": format_project_path(COMMENTS_WITH_SENTIMENT_XLSX),
        "confusion_matrix_figure": format_project_path(CONFUSION_MATRIX_FILE),
    }

    with SENTIMENT_SUMMARY_JSON.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 单独输出模型对比结果（JSON），便于后续画表或复用
    compare_payload = {
        "annotation_path": format_project_path(annotation_path),
        "train_sample_size": int(len(train_df)),
        "train_size": int(len(train_part)),
        "test_size": int(len(test_part)),
        "label_distribution": {k: int(v) for k, v in label_dist.items()},
        "candidates": [
            {
                "model_name": r.model_name,
                "accuracy": round(r.accuracy, 6),
                "precision_macro": round(r.precision_macro, 6),
                "recall_macro": round(r.recall_macro, 6),
                "f1_macro": round(r.f1_macro, 6),
            }
            for r in model_results
        ],
        "best_model": best_result.model_name,
        "best_classification_report": best_result.classification_report_text,
    }
    MODEL_METRICS_JSON.write_text(json.dumps(compare_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 8) 主报告文本
    report_text = _build_model_report_text(
        annotation_path=annotation_path,
        clean_path=full_path,
        train_size=len(train_part),
        test_size=len(test_part),
        train_label_dist={k: int(v) for k, v in label_dist.items()},
        model_results=model_results,
        best_result=best_result,
        full_pred_counts={k: int(v) for k, v in full_pred_counts.items()},
    )
    report_text += f"\n- 混淆矩阵字体：{selected_font}\n"
    SENTIMENT_MODEL_REPORT_TXT.write_text(report_text, encoding="utf-8")

    LOGGER.info("已输出全量预测文件：%s", format_project_path(saved_paths["xlsx"] or COMMENTS_WITH_SENTIMENT_XLSX))
    LOGGER.info("已输出全量预测文件：%s", format_project_path(saved_paths["csv"] or COMMENTS_WITH_SENTIMENT_CSV))
    if saved_paths["parquet"] is not None:
        LOGGER.info("已输出全量预测文件：%s", format_project_path(saved_paths["parquet"]))
    LOGGER.info("混淆矩阵：%s", format_project_path(CONFUSION_MATRIX_FILE))
    LOGGER.info("主报告：%s", format_project_path(SENTIMENT_MODEL_REPORT_TXT))
    LOGGER.info("误判样本：%s", format_project_path(ERROR_CASE_FILE))
    LOGGER.info("典型样本：%s", format_project_path(TYPICAL_SAMPLE_FILE))
    return summary


def main() -> None:
    """脚本入口。"""
    try:
        run_sentiment_model(full_df=None)
    except Exception as exc:
        LOGGER.exception("运行失败: %s", exc)
        raise


if __name__ == "__main__":
    main()
