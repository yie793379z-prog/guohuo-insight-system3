"""项目主入口：串联最小可运行的数据分析与预警流程。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import PROJECT_NAME, ensure_directories
from src.utils.log_utils import get_logger

LOGGER = get_logger("run")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="运行项目主流程。")
    parser.add_argument(
        "--skip-check",
        action="store_true",
        help="跳过运行前自检（默认会执行 pipeline 自检）",
    )
    return parser.parse_args()


def run_precheck() -> None:
    """Run a lightweight pipeline readiness check before importing heavy modules."""
    from src.system_check import run_system_check

    exit_code = run_system_check(target="pipeline")
    if exit_code != 0:
        raise SystemExit("[run.py] 自检未通过，请先处理 FAIL 项后再运行。")


def main() -> None:
    """执行完整主流程。"""
    args = parse_args()
    ensure_directories()

    if not args.skip_check:
        run_precheck()

    from src.data_cleaning import run_data_cleaning
    from src.eda_analysis import run_eda
    from src.sentiment_model import run_sentiment_model
    from src.topic_model import run_topic_model
    from src.warning_engine import run_warning_engine

    LOGGER.info("开始运行项目：%s", PROJECT_NAME)

    df = run_data_cleaning()
    run_eda(df)
    sentiment_summary = run_sentiment_model(df)
    topic_summary = run_topic_model(df)
    run_warning_engine(sentiment_summary, topic_summary)

    LOGGER.info("流程执行完成，可运行 Streamlit 查看结果。")


if __name__ == "__main__":
    main()
