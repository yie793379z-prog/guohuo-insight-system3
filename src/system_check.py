"""Environment and project readiness checks for local reproduction."""

from __future__ import annotations

import argparse
import importlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (
    APP_DIR,
    BASE_DIR,
    FIGURES_DIR,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    RAW_COMMENTS_CANDIDATES,
    REPORTS_DIR,
    ensure_directories,
    resolve_raw_comments_file,
)
from src.utils.plot_utils import (
    CJK_FONT_CANDIDATES,
    configure_matplotlib_environment,
    resolve_chinese_font,
)
from src.utils.log_utils import get_logger

configure_matplotlib_environment(use_agg=True)

LOGGER = get_logger("system_check")

try:
    import matplotlib.font_manager as fm

    MATPLOTLIB_FONT_MANAGER_AVAILABLE = True
except ModuleNotFoundError:
    fm = None
    MATPLOTLIB_FONT_MANAGER_AVAILABLE = False


TARGET_CHOICES = ("base", "pipeline", "streamlit", "full")

PIPELINE_DEPENDENCIES: Sequence[Tuple[str, str]] = [
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("openpyxl", "openpyxl"),
    ("matplotlib", "matplotlib"),
    ("jieba", "jieba"),
    ("scikit-learn", "sklearn"),
]

STREAMLIT_DEPENDENCIES: Sequence[Tuple[str, str]] = [
    ("streamlit", "streamlit"),
    ("plotly", "plotly"),
    ("pandas", "pandas"),
    ("openpyxl", "openpyxl"),
    ("matplotlib", "matplotlib"),
]


@dataclass
class CheckItem:
    """Single check result."""

    name: str
    status: str
    detail: str


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="项目环境与复现自检。")
    parser.add_argument(
        "--target",
        choices=TARGET_CHOICES,
        default="full",
        help="检查目标：base=基础环境，pipeline=主流程，streamlit=可视化，full=全部",
    )
    return parser.parse_args()


def _unique_dependency_items(items: Iterable[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Deduplicate dependency tuples while preserving order."""
    seen = set()
    result: List[Tuple[str, str]] = []
    for display_name, module_name in items:
        key = (display_name, module_name)
        if key in seen:
            continue
        seen.add(key)
        result.append(key)
    return result


def _target_dependencies(target: str) -> List[Tuple[str, str]]:
    """Return dependency list for a given check target."""
    if target == "pipeline":
        return list(PIPELINE_DEPENDENCIES)
    if target == "streamlit":
        return list(STREAMLIT_DEPENDENCIES)
    return _unique_dependency_items([*PIPELINE_DEPENDENCIES, *STREAMLIT_DEPENDENCIES])


def _format_relative(path: Path) -> str:
    """Format a path relative to the project root when possible."""
    try:
        return str(path.resolve().relative_to(BASE_DIR.resolve()))
    except Exception:
        return str(path)


def _read_recommended_python_version() -> Optional[Tuple[int, int]]:
    """Parse the recommended Python major/minor version from python_version.txt."""
    version_file = BASE_DIR / "python_version.txt"
    if not version_file.exists():
        return None
    text = version_file.read_text(encoding="utf-8", errors="ignore")
    match = re.search(r"(\d+)\.(\d+)", text)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def check_python_version() -> CheckItem:
    """Validate the current Python runtime."""
    major, minor = sys.version_info[:2]
    version_text = f"{major}.{minor}.{sys.version_info.micro}"
    recommended = _read_recommended_python_version()

    if (major, minor) < (3, 10):
        return CheckItem("Python 版本", "FAIL", f"当前版本 {version_text}，需要 Python 3.10 及以上")

    if recommended and (major, minor) != recommended:
        return CheckItem(
            "Python 版本",
            "WARN",
            f"当前版本 {version_text}，推荐版本 {recommended[0]}.{recommended[1]}（见 python_version.txt）",
        )

    return CheckItem("Python 版本", "PASS", f"当前版本 {version_text}")


def check_dependencies(target: str) -> List[CheckItem]:
    """Validate required third-party packages."""
    items: List[CheckItem] = []
    for display_name, module_name in _target_dependencies(target):
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "unknown")
            items.append(CheckItem(f"依赖 {display_name}", "PASS", f"已安装，版本 {version}"))
        except ModuleNotFoundError:
            items.append(CheckItem(f"依赖 {display_name}", "FAIL", "未安装"))
    return items


def check_core_files(target: str) -> List[CheckItem]:
    """Validate key project entry files."""
    required_files = [
        BASE_DIR / "config.py",
        BASE_DIR / "requirements.txt",
        BASE_DIR / "python_version.txt",
        BASE_DIR / "run.py",
        BASE_DIR / "run_pipeline.sh",
        BASE_DIR / "run_pipeline.bat",
        BASE_DIR / "run_pipeline.ps1",
        BASE_DIR / "setup_env.sh",
        BASE_DIR / "readme.txt",
    ]
    if target in {"streamlit", "full"}:
        required_files.append(APP_DIR / "streamlit_app.py")

    items: List[CheckItem] = []
    for file_path in required_files:
        items.append(
            CheckItem(
                f"文件 {_format_relative(file_path)}",
                "PASS" if file_path.exists() else "FAIL",
                _format_relative(file_path),
            )
        )
    return items


def check_project_directories() -> List[CheckItem]:
    """Validate required output directories."""
    ensure_directories()
    directory_targets = [OUTPUTS_DIR, FIGURES_DIR, REPORTS_DIR]
    items: List[CheckItem] = []
    for directory in directory_targets:
        items.append(
            CheckItem(
                f"目录 {_format_relative(directory)}",
                "PASS" if directory.exists() else "FAIL",
                _format_relative(directory),
            )
        )
    return items


def check_write_permission() -> CheckItem:
    """Validate that outputs directory is writable."""
    ensure_directories()
    probe_file = OUTPUTS_DIR / ".system_check_write_probe"
    try:
        probe_file.write_text("ok", encoding="utf-8")
        probe_file.unlink(missing_ok=True)
        return CheckItem("输出目录写权限", "PASS", _format_relative(OUTPUTS_DIR))
    except Exception as exc:
        return CheckItem("输出目录写权限", "FAIL", f"{_format_relative(OUTPUTS_DIR)} | {exc}")


def check_pipeline_inputs() -> List[CheckItem]:
    """Validate files needed by the offline batch pipeline."""
    items: List[CheckItem] = []

    raw_path = resolve_raw_comments_file()
    raw_exists = raw_path.exists()
    raw_detail = (
        f"已找到 {_format_relative(raw_path)}"
        if raw_exists
        else "未找到原始数据文件，支持路径："
        + " / ".join(_format_relative(path) for path in RAW_COMMENTS_CANDIDATES)
    )
    items.append(CheckItem("原始数据文件", "PASS" if raw_exists else "FAIL", raw_detail))

    filled_candidates = [
        PROCESSED_DATA_DIR / "sentiment_annotation_sample_filled.xlsx",
        PROCESSED_DATA_DIR / "sentiment_annotation_sample_filled.csv",
    ]
    labels_json = PROCESSED_DATA_DIR / "sentiment_labels.json"
    filled_path = next((path for path in filled_candidates if path.exists()), None)

    if filled_path is not None:
        items.append(
            CheckItem(
                "情绪标注训练输入",
                "PASS",
                f"已找到 {_format_relative(filled_path)}",
            )
        )
    elif labels_json.exists():
        items.append(
            CheckItem(
                "情绪标注训练输入",
                "PASS",
                f"已找到 {_format_relative(labels_json)}，主流程运行时可自动回填生成 filled 文件",
            )
        )
    else:
        items.append(
            CheckItem(
                "情绪标注训练输入",
                "FAIL",
                "缺少 sentiment_annotation_sample_filled.* 与 sentiment_labels.json，无法继续 sentiment_model",
            )
        )

    stopwords_file = BASE_DIR / "data" / "raw" / "stopwords.txt"
    if stopwords_file.exists():
        items.append(CheckItem("停用词文件", "PASS", _format_relative(stopwords_file)))
    else:
        items.append(
            CheckItem(
                "停用词文件",
                "WARN",
                "未找到 data/raw/stopwords.txt，将回退到脚本内置停用词，不影响主流程运行",
            )
        )

    return items


def check_streamlit_inputs() -> List[CheckItem]:
    """Validate files needed by the Streamlit app."""
    items: List[CheckItem] = []

    main_data_candidates = [
        PROCESSED_DATA_DIR / "comments_with_topics.parquet",
        PROCESSED_DATA_DIR / "comments_with_topics.xlsx",
        PROCESSED_DATA_DIR / "comments_with_topics.csv",
    ]
    main_data_path = next((path for path in main_data_candidates if path.exists()), None)
    if main_data_path is None:
        items.append(
            CheckItem(
                "Streamlit 主数据",
                "FAIL",
                "缺少 comments_with_topics.parquet/xlsx/csv，请先运行主流程至 topic_model",
            )
        )
    else:
        items.append(CheckItem("Streamlit 主数据", "PASS", _format_relative(main_data_path)))

    warning_candidates = [
        OUTPUTS_DIR / "tables" / "warning_results.xlsx",
        OUTPUTS_DIR / "tables" / "warning_results.csv",
    ]
    warning_path = next((path for path in warning_candidates if path.exists()), None)
    if warning_path is None:
        items.append(
            CheckItem(
                "Streamlit 预警表",
                "WARN",
                "未找到 warning_results.xlsx/csv，预警页面可打开但内容会不完整",
            )
        )
    else:
        items.append(CheckItem("Streamlit 预警表", "PASS", _format_relative(warning_path)))

    return items


def check_font_configuration() -> CheckItem:
    """Check whether a preferred Chinese font is available for matplotlib."""
    if not MATPLOTLIB_FONT_MANAGER_AVAILABLE:
        return CheckItem("中文字体", "FAIL", "matplotlib 未安装，无法检测中文字体")
    available_fonts = {font.name for font in fm.fontManager.ttflist}
    selected_font = resolve_chinese_font(available_fonts)
    if selected_font != "DejaVu Sans":
        return CheckItem("中文字体", "PASS", f"可用字体：{selected_font}")
    return CheckItem(
        "中文字体",
        "WARN",
        "未检测到首选中文字体，将回退到 DejaVu Sans。可选字体链："
        + ", ".join(CJK_FONT_CANDIDATES),
    )


def collect_check_items(target: str = "full") -> List[CheckItem]:
    """Collect all check items for a given target."""
    items: List[CheckItem] = [check_python_version()]
    items.extend(check_dependencies(target))
    items.extend(check_core_files(target))
    items.extend(check_project_directories())
    items.append(check_write_permission())

    if target in {"pipeline", "full"}:
        items.extend(check_pipeline_inputs())
    if target in {"streamlit", "full"}:
        items.extend(check_streamlit_inputs())

    items.append(check_font_configuration())
    return items


def print_report(items: List[CheckItem], target: str = "full") -> int:
    """Print a concise readiness report and return the exit code."""
    LOGGER.info("系统自检报告（目标：%s）", target)
    LOGGER.info("%s", "=" * 48)
    for item in items:
        LOGGER.info("[%s] %s: %s", item.status, item.name, item.detail)

    fail_count = sum(1 for item in items if item.status == "FAIL")
    warn_count = sum(1 for item in items if item.status == "WARN")
    LOGGER.info("%s", "-" * 48)
    LOGGER.info("FAIL=%s | WARN=%s | TOTAL=%s", fail_count, warn_count, len(items))

    if fail_count == 0 and warn_count == 0:
        LOGGER.info("结果：通过，可直接进入下一步。")
    elif fail_count == 0:
        LOGGER.info("结果：通过，但存在提示项。")
    else:
        LOGGER.info("结果：未通过，请先处理 FAIL 项。")

    return 1 if fail_count > 0 else 0


def run_system_check(target: str = "full") -> int:
    """Run project readiness checks and return the exit code."""
    items = collect_check_items(target=target)
    return print_report(items, target=target)


def main() -> None:
    """Script entrypoint."""
    args = parse_args()
    raise SystemExit(run_system_check(target=args.target))


if __name__ == "__main__":
    main()
