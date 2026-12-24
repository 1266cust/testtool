from __future__ import annotations

from pathlib import Path

from docx import Document

from test_tool.parsers.docx_parser import read_docx_file


def test_read_docx_includes_tables_and_heading_levels(tmp_path: Path):
    doc = Document()
    doc.add_heading("登录模块需求", level=1)
    doc.add_paragraph("支持账号密码登录。")

    doc.add_heading("已有测试用例", level=2)
    table = doc.add_table(rows=3, cols=4)
    headers = ["用例编号", "用例名称", "操作步骤", "预期结果"]
    for i, h in enumerate(headers):
        table.cell(0, i).text = h
    row1 = ["TC-001", "正确账号登录", "输入正确账号密码并点击登录", "进入首页"]
    row2 = ["TC-002", "错误密码登录", "输入错误密码并点击登录", "提示密码错误"]
    for i, v in enumerate(row1):
        table.cell(1, i).text = v
    for i, v in enumerate(row2):
        table.cell(2, i).text = v

    doc.add_paragraph("补充说明：登录失败需记录日志。")

    path = tmp_path / "需求.docx"
    doc.save(str(path))

    content = read_docx_file(path)

    assert "# 登录模块需求" in content
    assert "## 已有测试用例" in content
    assert "TC-001 | 正确账号登录 | 输入正确账号密码并点击登录 | 进入首页" in content
    assert "TC-002 | 错误密码登录 | 输入错误密码并点击登录 | 提示密码错误" in content
    # 表格内容应保留在 Markdown 标题之后，段落顺序不丢
    assert content.index("登录模块需求") < content.index("TC-001") < content.index("补充说明")


def test_read_docx_empty_table_rows_are_skipped(tmp_path: Path):
    doc = Document()
    table = doc.add_table(rows=2, cols=3)
    table.cell(0, 0).text = "用例编号"
    table.cell(0, 1).text = "实际结果"
    path = tmp_path / "模板.docx"
    doc.save(str(path))

    content = read_docx_file(path)

    assert "用例编号 | 实际结果" in content
    assert "\n\n" not in content.strip()
