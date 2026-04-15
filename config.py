"""全局配置文件：统一管理项目路径与基础配置。"""

from __future__ import annotations

from pathlib import Path

# 项目基础信息
PROJECT_NAME = "基于多平台评论数据的国货品牌口碑洞察与趋势预警系统"

# 项目根目录（当前文件所在目录）
BASE_DIR = Path(__file__).resolve().parent

# 功能目录
SRC_DIR = BASE_DIR / "src"
APP_DIR = BASE_DIR / "app"
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
LOGS_DIR = OUTPUTS_DIR / "logs"
DOCS_DIR = BASE_DIR / "docs"
MODELS_DIR = BASE_DIR / "models"

# 常用数据文件路径（统一在这里维护，避免各脚本文件名不一致）
RAW_COMMENTS_XLSX = RAW_DATA_DIR / "comments_raw.xlsx"
RAW_COMMENTS_FALLBACK_XLSX = RAW_DATA_DIR / "原始数据.xlsx"
RAW_COMMENTS_CANDIDATES = [
    RAW_COMMENTS_XLSX,
    RAW_COMMENTS_FALLBACK_XLSX,
]
COMMENTS_CLEAN_PARQUET = PROCESSED_DATA_DIR / "comments_clean.parquet"
COMMENTS_CLEAN_XLSX = PROCESSED_DATA_DIR / "comments_clean.xlsx"
COMMENTS_CLEAN_CSV = PROCESSED_DATA_DIR / "comments_clean.csv"
COMMENTS_WITH_SENTIMENT_PARQUET = PROCESSED_DATA_DIR / "comments_with_sentiment.parquet"
COMMENTS_WITH_SENTIMENT_XLSX = PROCESSED_DATA_DIR / "comments_with_sentiment.xlsx"
COMMENTS_WITH_SENTIMENT_CSV = PROCESSED_DATA_DIR / "comments_with_sentiment.csv"
COMMENTS_WITH_TOPICS_PARQUET = PROCESSED_DATA_DIR / "comments_with_topics.parquet"
COMMENTS_WITH_TOPICS_XLSX = PROCESSED_DATA_DIR / "comments_with_topics.xlsx"
COMMENTS_WITH_TOPICS_CSV = PROCESSED_DATA_DIR / "comments_with_topics.csv"

# 常用报告路径
SENTIMENT_SUMMARY_JSON = REPORTS_DIR / "sentiment_summary.json"
SENTIMENT_MODEL_REPORT_TXT = REPORTS_DIR / "sentiment_model_report.txt"

# 统一维护所有需要自动创建的目录
ALL_DIRS = [
    SRC_DIR,
    APP_DIR,
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    OUTPUTS_DIR,
    FIGURES_DIR,
    REPORTS_DIR,
    LOGS_DIR,
    DOCS_DIR,
    MODELS_DIR,
]


def ensure_directories() -> None:
    """自动创建项目目录（已存在则跳过）。"""
    for directory in ALL_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


def resolve_raw_comments_file() -> Path:
    """返回当前可用的原始评论 Excel 文件路径。"""
    for candidate in RAW_COMMENTS_CANDIDATES:
        if candidate.exists():
            return candidate
    return RAW_COMMENTS_XLSX


def format_project_path(path_like: object) -> str:
    """把绝对路径格式化为相对项目根目录的展示文本。"""
    if path_like is None:
        return ""

    text = str(path_like).strip()
    if not text:
        return text

    # 保留用于说明的非路径文本
    if text.startswith("来自函数参数") or text.startswith("传入的内存"):
        return text

    path = Path(text)
    if path.is_absolute():
        try:
            return str(path.resolve().relative_to(BASE_DIR.resolve()))
        except Exception:
            return text

    return text


if __name__ == "__main__":
    ensure_directories()
    print(f"[{PROJECT_NAME}] 目录初始化完成：{BASE_DIR}")
