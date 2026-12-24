from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator, List, Union

from docx import Document
from docx.document import Document as DocumentObject
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph


def _iter_block_items(parent: Union[DocumentObject, Table]) -> Iterator[Union[Paragraph, Table]]:
    """按文档中的实际顺序遍历段落和表格。"""
    if isinstance(parent, DocumentObject):
        parent_elm = parent.element.body
    else:
        parent_elm = parent._tc
    for child in parent_elm.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, parent)
        elif child.tag == qn("w:tbl"):
            yield Table(child, parent)


def _heading_prefix(paragraph: Paragraph) -> str:
    style_name = ""
    try:
        style_name = (paragraph.style.name or "").strip()
    except Exception:  # noqa: BLE001
        style_name = ""
    lower = style_name.lower()
    if lower.startswith("heading") or "标题" in style_name:
        match = re.search(r"(\d+)", style_name)
        level = int(match.group(1)) if match else 1
        level = max(1, min(level, 6))
        return "#" * level + " "
    return ""


def _table_lines(table: Table) -> List[str]:
    lines: List[str] = []
    for row in table.rows:
        cells: List[str] = []
        seen_merged = set()
        for cell in row.cells:
            # 合并单元格在 row.cells 中会重复出现，这里只保留一次
            cell_id = id(cell._tc)
            if cell_id in seen_merged:
                continue
            seen_merged.add(cell_id)
            text = " ".join(cell.text.split())
            cells.append(text)
        if any(cells):
            lines.append(" | ".join(cells))
    return lines


def read_docx_file(path: Path) -> str:
    doc = Document(str(path))
    parts: List[str] = []

    for block in _iter_block_items(doc):
        if isinstance(block, Paragraph):
            text = block.text.rstrip()
            if not text.strip():
                continue
            prefix = _heading_prefix(block)
            parts.append(prefix + text.strip() if prefix else text)
        else:
            parts.extend(_table_lines(block))

    return "\n".join(parts)
