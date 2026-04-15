"""修复 JSON 并回填情绪标注结果到样本文件。"""

from __future__ import annotations

import ast
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

# 统一导入配置：同时兼容
# 1) python3 -m src.merge_sentiment_labels
# 2) python3 src/merge_sentiment_labels.py
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import PROCESSED_DATA_DIR, REPORTS_DIR, ensure_directories, format_project_path
from src.utils.log_utils import get_logger

LOGGER = get_logger("merge_sentiment_labels")


# ===========================
# 1) 路径与字段常量
# ===========================
SAMPLE_XLSX = PROCESSED_DATA_DIR / "sentiment_annotation_sample.xlsx"
SAMPLE_CSV = PROCESSED_DATA_DIR / "sentiment_annotation_sample.csv"
RAW_LABEL_JSON = PROCESSED_DATA_DIR / "sentiment_labels.json"

CLEANED_LABEL_JSON = PROCESSED_DATA_DIR / "sentiment_labels_cleaned.json"
OUTPUT_FILLED_XLSX = PROCESSED_DATA_DIR / "sentiment_annotation_sample_filled.xlsx"
OUTPUT_FILLED_CSV = PROCESSED_DATA_DIR / "sentiment_annotation_sample_filled.csv"
OUTPUT_REPORT = REPORTS_DIR / "merge_sentiment_labels_report.txt"

REQUIRED_SAMPLE_COLUMNS = ["样本ID", "评论文本"]
FILL_COLUMNS = ["情绪标签", "置信度", "标注理由"]


@dataclass
class MergeStats:
    """用于保存本次合并过程的统计信息。"""

    sample_total_rows: int = 0
    json_raw_text_length: int = 0
    parsed_record_count: int = 0
    matched_count: int = 0
    matched_by_id_count: int = 0
    matched_by_text_count: int = 0
    unmatched_count: int = 0
    duplicate_match_anomaly_count: int = 0
    missing_key_fields_count: int = 0
    skipped_non_dict_count: int = 0


class JsonRepairError(RuntimeError):
    """JSON 修复失败时抛出的异常。"""


def load_annotation_sample() -> Tuple[pd.DataFrame, Path]:
    """读取标注样本：优先 xlsx，不存在则回退 csv。"""
    if SAMPLE_XLSX.exists():
        df = pd.read_excel(SAMPLE_XLSX)
        return df, SAMPLE_XLSX
    if SAMPLE_CSV.exists():
        df = pd.read_csv(SAMPLE_CSV)
        return df, SAMPLE_CSV
    raise FileNotFoundError(
        "未找到标注样本文件："
        f"\n- {format_project_path(SAMPLE_XLSX)}"
        f"\n- {format_project_path(SAMPLE_CSV)}"
    )


def validate_sample_columns(df: pd.DataFrame) -> None:
    """检查样本文件的关键列是否存在。"""
    missing_cols = [c for c in REQUIRED_SAMPLE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise KeyError(
            "标注样本缺少关键字段，无法回填。"
            f"\n缺失字段：{missing_cols}"
            f"\n当前字段：{list(df.columns)}"
        )


def read_raw_json_text(file_path: Path) -> str:
    """读取原始 JSON 文本。"""
    if not file_path.exists():
        raise FileNotFoundError(f"未找到标注结果文件：{format_project_path(file_path)}")
    return file_path.read_text(encoding="utf-8", errors="ignore")


def remove_markdown_fences(text: str) -> str:
    """去掉 markdown 代码块标记（```json/```python/```text/```）。"""
    cleaned = re.sub(r"```(?:json|python|text)?", "", text, flags=re.IGNORECASE)
    cleaned = cleaned.replace("```", "")
    return cleaned


def extract_bracket_spans(text: str) -> List[Tuple[int, int]]:
    """
    提取文本中所有“[]”配对片段范围（用于定位 JSON 数组）。

    返回值是若干 (start, end) 下标，end 为开区间，即 text[start:end]。
    """
    spans: List[Tuple[int, int]] = []
    depth = 0
    start_idx: Optional[int] = None
    in_string = False
    quote_char = ""
    escaped = False

    for idx, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
                continue
            if ch == "\\":
                escaped = True
                continue
            if ch == quote_char:
                in_string = False
                quote_char = ""
            continue

        # 支持单引号/双引号字符串，便于兼容 Python 风格列表文本
        if ch in {'"', "'"}:
            in_string = True
            quote_char = ch
            continue

        if ch == "[":
            if depth == 0:
                start_idx = idx
            depth += 1
            continue

        if ch == "]" and depth > 0:
            depth -= 1
            if depth == 0 and start_idx is not None:
                spans.append((start_idx, idx + 1))
                start_idx = None

    return spans


def normalize_common_json_issues(text: str) -> str:
    """修正常见的 JSON 文本问题。"""
    normalized = text.strip()
    normalized = normalized.lstrip("\ufeff")
    # 去掉多余逗号：{... ,} / [... ,]
    normalized = re.sub(r",(\s*[}\]])", r"\1", normalized)
    # 修复对象之间漏写逗号：}{ -> },{
    normalized = re.sub(r"}\s*{", "},{", normalized)
    return normalized


def _safe_json_loads(text: str):
    """尝试 json.loads，失败时返回异常对象。"""
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, exc


def _convert_dict_to_record_list(obj: object) -> Optional[List[dict]]:
    """
    把解析结果转换为“记录列表”。

    支持：
    - 直接是 list
    - 外层是 dict 且某个常见键为 list（如 data/result/items）
    """
    if isinstance(obj, list):
        return obj

    if isinstance(obj, dict):
        for key in ["data", "result", "results", "items", "records", "labels"]:
            value = obj.get(key)
            if isinstance(value, list):
                return value

    return None


def parse_candidate_to_record_list(candidate_text: str):
    """尝试把候选文本解析成记录列表。"""
    attempts: List[str] = []

    # 方案 1: 直接 JSON
    for variant in [candidate_text, normalize_common_json_issues(candidate_text)]:
        attempts.append(variant)
        obj, err = _safe_json_loads(variant)
        if err is None:
            record_list = _convert_dict_to_record_list(obj)
            if record_list is not None:
                return record_list, None

    # 方案 2: Python 风格文本回退（如单引号、True/False/None）
    for variant in attempts:
        try:
            py_obj = ast.literal_eval(variant)
        except Exception:
            continue
        record_list = _convert_dict_to_record_list(py_obj)
        if record_list is not None:
            return record_list, None

    # 方案 3: 返回最后一次 JSON 错误用于定位
    _, last_err = _safe_json_loads(normalize_common_json_issues(candidate_text))
    return None, last_err


def _build_all_alias_key_pattern() -> str:
    """拼接所有可能字段名的正则片段。"""
    keys: List[str] = []
    for canonical, aliases in FIELD_ALIASES.items():
        keys.append(canonical)
        keys.extend(aliases)
    # 去重后转义，避免正则误判
    escaped = [re.escape(k) for k in sorted(set(keys), key=len, reverse=True)]
    return "|".join(escaped)


def _extract_field_value_by_regex(
    chunk: str,
    aliases: Sequence[str],
    all_keys_pattern: str,
    allow_number: bool = False,
) -> str:
    """
    从对象文本块里用正则提取字段值。

    说明：
    - 字符串值：支持文本中包含未转义英文双引号（通过“下一个键名边界”来收束）
    - 数值值：可选支持直接读取未加引号的数值
    """
    for key in aliases:
        key_escaped = re.escape(key)

        # 先匹配字符串类型值
        str_pattern = (
            rf'"{key_escaped}"\s*:\s*"(?P<val>.*?)"'
            rf"\s*(?=,\s*\"(?:{all_keys_pattern})\"\s*:|\s*}})"
        )
        m = re.search(str_pattern, chunk, flags=re.IGNORECASE | re.DOTALL)
        if m:
            return m.group("val").strip()

        if allow_number:
            num_pattern = (
                rf'"{key_escaped}"\s*:\s*(?P<val>-?\d+(?:\.\d+)?%?)'
                rf"\s*(?=,\s*\"(?:{all_keys_pattern})\"\s*:|\s*}})"
            )
            m2 = re.search(num_pattern, chunk, flags=re.IGNORECASE | re.DOTALL)
            if m2:
                return m2.group("val").strip()

    return ""


def extract_records_by_regex(candidate_text: str) -> List[dict]:
    """
    回退提取器：当标准 JSON 解析失败时，按对象块提取可用记录。

    适用场景：
    - 对象之间漏逗号
    - 文本值里混入未转义双引号
    """
    object_chunks = re.findall(r"\{.*?\}", candidate_text, flags=re.DOTALL)
    if not object_chunks:
        return []

    all_keys_pattern = _build_all_alias_key_pattern()
    extracted: List[dict] = []

    for chunk in object_chunks:
        sample_id = _extract_field_value_by_regex(
            chunk=chunk,
            aliases=["样本ID", "样本id", "sample_id", "sampleid", "id", "sid", "样本编号"],
            all_keys_pattern=all_keys_pattern,
            allow_number=False,
        )
        text = _extract_field_value_by_regex(
            chunk=chunk,
            aliases=["评论文本", "评论内容", "text", "content", "comment", "review"],
            all_keys_pattern=all_keys_pattern,
            allow_number=False,
        )
        sentiment = _extract_field_value_by_regex(
            chunk=chunk,
            aliases=["情绪标签", "情感标签", "情感", "sentiment", "label", "sentiment_label", "sentimentlabel"],
            all_keys_pattern=all_keys_pattern,
            allow_number=False,
        )
        confidence = _extract_field_value_by_regex(
            chunk=chunk,
            aliases=["置信度", "confidence", "score", "prob", "probability", "可信度"],
            all_keys_pattern=all_keys_pattern,
            allow_number=True,
        )
        reason = _extract_field_value_by_regex(
            chunk=chunk,
            aliases=["标注理由", "理由", "reason", "rationale", "explanation"],
            all_keys_pattern=all_keys_pattern,
            allow_number=False,
        )

        if not any([sample_id, text, sentiment, confidence, reason]):
            continue

        extracted.append(
            {
                "样本ID": sample_id,
                "评论文本": text,
                "情绪标签": sentiment,
                "置信度": normalize_confidence(confidence),
                "标注理由": reason,
            }
        )

    return extracted


def extract_and_repair_json_records(raw_text: str) -> Tuple[List[dict], str]:
    """
    从可能混乱的文本中提取并修复 JSON 记录列表。

    返回：
    - records: 解析后的列表对象
    - cleaned_json_text: 标准化后的 JSON 字符串（用于落盘）
    """
    if not raw_text.strip():
        raise JsonRepairError("sentiment_labels.json 内容为空。")

    text_no_fence = remove_markdown_fences(raw_text)
    candidates: List[str] = []

    # 候选 1：整个文本（有些场景本身就是合法 JSON）
    candidates.append(text_no_fence.strip())

    # 候选 2：粗提取（第一个 [ 到最后一个 ]）
    first_bracket = text_no_fence.find("[")
    last_bracket = text_no_fence.rfind("]")
    if first_bracket != -1 and last_bracket != -1 and last_bracket > first_bracket:
        candidates.append(text_no_fence[first_bracket : last_bracket + 1].strip())

    # 候选 3：精确提取所有 [] 配对片段，按长度从大到小尝试
    spans = extract_bracket_spans(text_no_fence)
    spans_sorted = sorted(spans, key=lambda x: x[1] - x[0], reverse=True)
    for s, e in spans_sorted:
        candidates.append(text_no_fence[s:e].strip())

    # 去重保持顺序
    dedup_candidates: List[str] = []
    seen = set()
    for c in candidates:
        if not c:
            continue
        if c in seen:
            continue
        seen.add(c)
        dedup_candidates.append(c)

    parse_errors: List[str] = []
    for idx, candidate in enumerate(dedup_candidates, start=1):
        records, error = parse_candidate_to_record_list(candidate)
        if records is not None:
            # 二次保证：所有记录以 dict 为主，非 dict 先保留，后续统计时会计入跳过项
            cleaned_json_text = json.dumps(records, ensure_ascii=False, indent=2)
            return records, cleaned_json_text

        # 标准解析失败后，尝试正则回退提取
        regex_records = extract_records_by_regex(candidate)
        if regex_records:
            cleaned_json_text = json.dumps(regex_records, ensure_ascii=False, indent=2)
            return regex_records, cleaned_json_text

        if isinstance(error, json.JSONDecodeError):
            snippet_start = max(0, error.pos - 40)
            snippet_end = min(len(candidate), error.pos + 40)
            snippet = candidate[snippet_start:snippet_end].replace("\n", "\\n")
            parse_errors.append(
                f"候选{idx}解析失败: line={error.lineno}, col={error.colno}, pos={error.pos}, "
                f"上下文='{snippet}'"
            )
        else:
            parse_errors.append(f"候选{idx}解析失败: 无法解析为 JSON 数组。")

    detail = "\n".join(parse_errors[:6]) if parse_errors else "未提取到可解析的数组片段。"
    raise JsonRepairError(
        "JSON 清理后仍无法解析。\n"
        "可能原因：数组不完整、引号/逗号错误、或混入未清理的非 JSON 内容。\n"
        f"排错信息：\n{detail}"
    )


def save_cleaned_json(cleaned_json_text: str) -> None:
    """保存清理后的合法 JSON。"""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    CLEANED_LABEL_JSON.write_text(cleaned_json_text, encoding="utf-8")


def normalize_key_name(key: object) -> str:
    """标准化字段名（便于别名匹配）。"""
    text = unicodedata.normalize("NFKC", str(key)).strip().lower()
    text = re.sub(r"[\s_\-:/\\|.。()（）【】\[\]{}]+", "", text)
    return text


FIELD_ALIASES = {
    "样本ID": ["样本id", "sampleid", "sample_id", "id", "sid", "样本编号"],
    "评论文本": ["评论文本", "评论内容", "text", "content", "comment", "review"],
    "情绪标签": ["情绪标签", "情感标签", "情感", "sentiment", "label", "sentimentlabel", "sentiment_label"],
    "置信度": ["置信度", "confidence", "score", "prob", "probability", "可信度"],
    "标注理由": ["标注理由", "理由", "reason", "rationale", "explanation"],
}

FIELD_ALIAS_NORMALIZED: Dict[str, set] = {
    canonical: {normalize_key_name(canonical), *[normalize_key_name(a) for a in aliases]}
    for canonical, aliases in FIELD_ALIASES.items()
}


def _safe_str(value: object) -> str:
    """把值转成字符串（None/NaN 变为空字符串）。"""
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def normalize_confidence(value: object) -> object:
    """
    规范化置信度：
    - 可转 float 时写 float
    - 百分比字符串（如 '92%'）转 0.92
    - 无法解析时保留原文本
    """
    text = _safe_str(value)
    if not text:
        return ""

    if text.endswith("%"):
        num = text[:-1].strip()
        try:
            return round(float(num) / 100.0, 6)
        except ValueError:
            return text

    try:
        return round(float(text), 6)
    except ValueError:
        return text


def normalize_label_record(raw_item: dict) -> Dict[str, object]:
    """把 JSON 单条记录映射到标准字段名。"""
    norm_to_raw_key = {normalize_key_name(k): k for k in raw_item.keys()}

    result: Dict[str, object] = {}
    for canonical, alias_set in FIELD_ALIAS_NORMALIZED.items():
        matched_value = ""
        for alias in alias_set:
            if alias in norm_to_raw_key:
                matched_value = raw_item[norm_to_raw_key[alias]]
                break
        result[canonical] = matched_value

    result["样本ID"] = _safe_str(result.get("样本ID"))
    result["评论文本"] = _safe_str(result.get("评论文本"))
    result["情绪标签"] = _safe_str(result.get("情绪标签"))
    result["标注理由"] = _safe_str(result.get("标注理由"))
    result["置信度"] = normalize_confidence(result.get("置信度"))
    return result


def build_index_map(series: pd.Series) -> Dict[str, List[int]]:
    """把列构建为 value -> row_indexes 映射。"""
    idx_map: Dict[str, List[int]] = {}
    for idx, value in series.items():
        key = _safe_str(value)
        if not key:
            continue
        idx_map.setdefault(key, []).append(int(idx))
    return idx_map


def ensure_fill_columns(df: pd.DataFrame) -> pd.DataFrame:
    """保证回填目标列存在。"""
    result = df.copy()
    for col in FILL_COLUMNS:
        if col not in result.columns:
            result[col] = ""
        # 统一为 object，避免把字符串写入 float 列触发警告
        result[col] = result[col].astype("object")
        result[col] = result[col].where(result[col].notna(), "")
    return result


def merge_labels_to_sample(sample_df: pd.DataFrame, json_records: Sequence[object]) -> Tuple[pd.DataFrame, MergeStats]:
    """将 JSON 标注结果回填到样本数据。"""
    merged_df = ensure_fill_columns(sample_df).copy()
    stats = MergeStats(sample_total_rows=len(merged_df), parsed_record_count=len(json_records))

    id_to_rows = build_index_map(merged_df["样本ID"])
    text_to_rows = build_index_map(merged_df["评论文本"])

    used_rows = set()

    for raw_item in json_records:
        if not isinstance(raw_item, dict):
            stats.skipped_non_dict_count += 1
            continue

        item = normalize_label_record(raw_item)
        rec_id = item["样本ID"]
        rec_text = item["评论文本"]

        if not rec_id and not rec_text:
            stats.missing_key_fields_count += 1
            continue

        target_rows: List[int] = []
        matched_by = ""

        # 8) 优先按样本ID匹配
        if rec_id:
            target_rows = id_to_rows.get(rec_id, [])
            matched_by = "id"
        else:
            # 9) 若没有样本ID，再按评论文本精确匹配
            target_rows = text_to_rows.get(rec_text, [])
            matched_by = "text"

        if not target_rows:
            continue

        # 多行命中属于重复匹配异常（样本ID或文本不唯一）
        if len(target_rows) != 1:
            stats.duplicate_match_anomaly_count += 1
            continue

        row_idx = target_rows[0]
        if row_idx in used_rows:
            # 同一行被多条 JSON 命中，也记为重复异常
            stats.duplicate_match_anomaly_count += 1
            continue

        # 10) 回填目标字段
        if item["情绪标签"] != "":
            merged_df.at[row_idx, "情绪标签"] = item["情绪标签"]
        if item["置信度"] != "":
            merged_df.at[row_idx, "置信度"] = item["置信度"]
        if item["标注理由"] != "":
            merged_df.at[row_idx, "标注理由"] = item["标注理由"]

        used_rows.add(row_idx)
        stats.matched_count += 1
        if matched_by == "id":
            stats.matched_by_id_count += 1
        elif matched_by == "text":
            stats.matched_by_text_count += 1

    stats.unmatched_count = stats.parsed_record_count - stats.matched_count
    return merged_df, stats


def save_outputs(filled_df: pd.DataFrame) -> None:
    """保存回填结果。"""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    filled_df.to_excel(OUTPUT_FILLED_XLSX, index=False)
    filled_df.to_csv(OUTPUT_FILLED_CSV, index=False, encoding="utf-8-sig")


def build_report_text(
    sample_source: Path,
    json_source: Path,
    stats: MergeStats,
) -> str:
    """生成统计报告文本。"""
    lines = [
        "JSON 修复与情绪标注回填报告",
        "=" * 48,
        "",
        "[一] 输入文件",
        f"- 样本文件: {format_project_path(sample_source)}",
        f"- JSON 文件: {format_project_path(json_source)}",
        "",
        "[二] 统计结果",
        f"- 样本文件总行数: {stats.sample_total_rows}",
        f"- JSON 原始文本长度: {stats.json_raw_text_length}",
        f"- JSON 成功解析条数: {stats.parsed_record_count}",
        f"- 成功匹配条数: {stats.matched_count}",
        f"- 按样本ID匹配成功条数: {stats.matched_by_id_count}",
        f"- 按评论文本匹配成功条数: {stats.matched_by_text_count}",
        f"- 未匹配条数: {stats.unmatched_count}",
        f"- 重复匹配异常数: {stats.duplicate_match_anomaly_count}",
        f"- 缺失关键字段条数: {stats.missing_key_fields_count}",
        f"- 非字典记录跳过数: {stats.skipped_non_dict_count}",
        "",
        "[三] 输出文件",
        f"- 清理后 JSON: {format_project_path(CLEANED_LABEL_JSON)}",
        f"- 回填结果 Excel: {format_project_path(OUTPUT_FILLED_XLSX)}",
        f"- 回填结果 CSV: {format_project_path(OUTPUT_FILLED_CSV)}",
        f"- 统计报告: {format_project_path(OUTPUT_REPORT)}",
        "",
    ]
    return "\n".join(lines)


def save_report(report_text: str) -> None:
    """保存统计报告。"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT.write_text(report_text, encoding="utf-8")


def run_merge_sentiment_labels() -> pd.DataFrame:
    """执行完整流程：修复 JSON + 回填样本 + 输出报告。"""
    ensure_directories()

    # 1) 读取样本
    sample_df, sample_path = load_annotation_sample()
    validate_sample_columns(sample_df)
    LOGGER.info("已读取样本文件: %s（%s 行）", format_project_path(sample_path), len(sample_df))

    # 2) 读取 JSON 原始文本
    raw_json_text = read_raw_json_text(RAW_LABEL_JSON)
    LOGGER.info("已读取原始 JSON 文本，长度: %s", len(raw_json_text))

    # 3) 清理并修复 JSON
    records, cleaned_json_text = extract_and_repair_json_records(raw_json_text)
    save_cleaned_json(cleaned_json_text)
    LOGGER.info(
        "JSON 修复成功，解析条数: %s，已保存清理结果: %s",
        len(records),
        format_project_path(CLEANED_LABEL_JSON),
    )

    # 4) 回填
    filled_df, stats = merge_labels_to_sample(sample_df=sample_df, json_records=records)
    stats.json_raw_text_length = len(raw_json_text)
    save_outputs(filled_df)

    # 5) 统计报告
    report_text = build_report_text(
        sample_source=sample_path,
        json_source=RAW_LABEL_JSON,
        stats=stats,
    )
    save_report(report_text)

    LOGGER.info(
        "回填完成：成功匹配 %s 条（样本ID %s / 文本 %s）",
        stats.matched_count,
        stats.matched_by_id_count,
        stats.matched_by_text_count,
    )
    LOGGER.info("报告已保存: %s", format_project_path(OUTPUT_REPORT))
    return filled_df


def main() -> None:
    """脚本入口。"""
    try:
        run_merge_sentiment_labels()
    except Exception as exc:
        LOGGER.exception("运行失败: %s", exc)
        raise


if __name__ == "__main__":
    main()
