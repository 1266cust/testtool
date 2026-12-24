from __future__ import annotations

from test_tool.core.models import RequirementSection
from test_tool.generators.test_point_analyzer import TestPointAnalyzer


class FakeLLM:
    def __init__(self):
        self.calls = []

    def generate_json(self, prompt: str, system_prompt: str = ""):
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt})
        if "文档分析师" in system_prompt:
            return {
                "document_type": "mixed",
                "document_summary": "流程与模板混合",
                "sections": [
                    {"index": 1, "title": "审批流程", "role": "process", "testable": True},
                    {"index": 2, "title": "测试记录模板", "role": "test_record_template", "testable": False},
                ],
            }
        return {
            "test_points": [
                {
                    "point_name": "提交审批",
                    "category": "流程",
                    "dimensions": ["正常场景"],
                    "priority": "P1",
                    "related_requirement": "审批流程",
                    "requirement_evidence": "提交后进入审批",
                }
            ],
            "module_analysis": {},
        }


def test_analyzer_skips_template_sections_and_marks_process_role():
    sections = [
        RequirementSection(level=2, title="审批流程", content=["提交后进入审批"]),
        RequirementSection(level=2, title="测试记录模板", content=["执行结果 | 实际结果 | 备注"]),
    ]
    llm = FakeLLM()
    analyzer = TestPointAnalyzer(llm)

    points, _ = analyzer.analyze_all_sections_parallel(sections)

    assert len(points) == 1
    assert points[0].content_role == "process"
    assert points[0].document_type == "mixed"
    assert points[0].document_context and "流程与模板混合" in points[0].document_context
    # 模板章节不应被送去拆测试点
    analyzed_prompts = [c["prompt"] for c in llm.calls if "文档分析师" not in c["system_prompt"]]
    assert len(analyzed_prompts) == 1
    assert "提交后进入审批" in analyzed_prompts[0]
    # 模板的表格正文不应作为需求内容进入测试点分析
    assert "执行结果 | 实际结果 | 备注" not in analyzed_prompts[0]
    assert analyzer.last_usable_sections == [sections[0]]
