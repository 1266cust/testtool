from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Optional

from ..core.models import TestCase

HEADER_ALIASES: dict[str, str] = {
    "用例ID": "case_id", "用例 ID": "case_id", "case_id": "case_id", "case id": "case_id", "id": "case_id",
    "用例模块": "module", "用例 模块": "module", "module": "module", "模块": "module",
    "用例名称": "name", "用例 名称": "name", "name": "name", "名称": "name", "用例标题": "name",
    "验收目的": "acceptance_purpose", "验收 目的": "acceptance_purpose", "acceptance_purpose": "acceptance_purpose", "目的": "acceptance_purpose",
    "预置条件": "preconditions", "预置 条件": "preconditions", "preconditions": "preconditions", "前置条件": "preconditions",
    "操作步骤": "steps", "操作 步骤": "steps", "steps": "steps", "步骤": "steps", "测试步骤": "steps",
    "预期结果": "expected_result", "预期 结果": "expected_result", "expected_result": "expected_result", "结果": "expected_result",
    "用例类型": "case_type", "用例 类型": "case_type", "case_type": "case_type", "类型": "case_type",
    "优先级": "priority", "优先 级": "priority", "priority": "priority",
}

COLUMN_ORDER = ["case_id", "module", "name", "acceptance_purpose", "preconditions", "steps", "expected_result", "case_type", "priority"]


def _detect_encoding(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:3] == b"\xef\xbb\xbf":
        return "utf-8-sig"
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return "utf-16"
    import locale
    preferred = locale.getpreferredencoding()
    for enc in (preferred, "utf-8", "gbk", "gb2312", "gb18030", "latin-1"):
        try:
            raw.decode(enc)
            return enc
        except (UnicodeDecodeError, LookupError):
            continue
    return "utf-8"


def _normalize_header(raw: str) -> Optional[str]:
    cleaned = raw.strip().replace("\ufeff", "")
    return HEADER_ALIASES.get(cleaned)


def _build_case(row: dict) -> TestCase:
    return TestCase(
        case_id=row.get("case_id", "").strip(),
        module=row.get("module", "").strip(),
        name=row.get("name", "").strip(),
        acceptance_purpose=row.get("acceptance_purpose", "").strip(),
        preconditions=row.get("preconditions", "").strip(),
        steps=row.get("steps", "").strip(),
        expected_result=row.get("expected_result", "").strip(),
        case_type=row.get("case_type", "功能测试").strip(),
        priority=(row.get("priority") or "P1").strip(),
    )


def import_cases_from_csv(path: Path) -> List[TestCase]:
    encoding = _detect_encoding(path)
    cases: List[TestCase] = []
    with path.open("r", encoding=encoding, newline="") as f:
        reader = csv.reader(f)
        headers = [_normalize_header(h) for h in next(reader, [])]
        if not any(headers):
            return []

        col_map = {}
        for i, h in enumerate(headers):
            if h:
                col_map[h] = i

        for row in reader:
            if not row or all(c.strip() == "" for c in row):
                continue
            row_dict = {}
            for key, idx in col_map.items():
                row_dict[key] = row[idx] if idx < len(row) else ""
            cases.append(_build_case(row_dict))

    return cases


def import_cases_from_excel(path: Path) -> List[TestCase]:
    from openpyxl import load_workbook

    wb = load_workbook(str(path), read_only=True, data_only=True)
    ws = wb.active
    if ws is None:
        return []

    rows_iter = ws.iter_rows(values_only=True)
    try:
        raw_headers = [str(c) if c is not None else "" for c in next(rows_iter)]
    except StopIteration:
        return []

    headers = [_normalize_header(h) for h in raw_headers]
    col_map = {}
    for i, h in enumerate(headers):
        if h:
            col_map[h] = i

    if not col_map:
        return []

    cases: List[TestCase] = []
    for row_values in rows_iter:
        row_values = [str(v) if v is not None else "" for v in row_values]
        if all(v.strip() == "" for v in row_values):
            continue
        row_dict = {}
        for key, idx in col_map.items():
            row_dict[key] = row_values[idx] if idx < len(row_values) else ""
        cases.append(_build_case(row_dict))

    return cases


def import_cases(path: Path) -> List[TestCase]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return import_cases_from_csv(path)
    if suffix in {".xlsx", ".xlsm"}:
        return import_cases_from_excel(path)
    raise ValueError(f"不支持的导入格式: {suffix}，仅支持 .csv/.xlsx/.xlsm")