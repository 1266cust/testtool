from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..llm.client import LLMClient
from ..llm.prompts import PromptManager
from ..core.models import RequirementSection, UIAnalysisResult
from ..core.logging import get_logger
from .document_understanding import DocumentUnderstanding, understand_document

logger = get_logger("generators.test_point_analyzer")


@dataclass
class TestPoint:
    """智能拆分的测试点"""
    point_id: str
    point_name: str
    category: str
    dimensions: List[str]
    priority: str
    related_requirement: str
    requirement_evidence: str = ""
    business_rules: List[str] = field(default_factory=list)
    data_requirements: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    test_coverage_suggestions: List[str] = field(default_factory=list)
    document_context: str = ""

    ui_elements_context: Optional[str] = None

    module_name: str = ""
    content_role: str = "mixed"
    document_type: str = "mixed"


@dataclass
class ModuleAnalysis:
    """模块分析结果"""
    module_name: str
    core_functions: List[str] = field(default_factory=list)
    secondary_functions: List[str] = field(default_factory=list)
    risk_areas: List[str] = field(default_factory=list)


class TestPointAnalyzer:
    """测试点智能分析器"""

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
        self.prompt_manager = PromptManager()
        self.last_understanding: Optional[DocumentUnderstanding] = None
        self.last_usable_sections: List[RequirementSection] = []

    def analyze_section(
        self,
        section: RequirementSection,
        ui_result: Optional[UIAnalysisResult] = None,
        document_context: str = "",
        content_role: str = "mixed",
        document_type: str = "mixed",
    ) -> tuple[List[TestPoint], ModuleAnalysis]:
        """分析单个需求章节，拆分测试点"""

        ui_elements_info = self.prompt_manager.build_ui_elements_info(ui_result)

        system_prompt, user_prompt = self.prompt_manager.build_prompt(
            "analyze_test_points",
            module_name=section.title,
            requirement_content="\n".join(section.content),
            ui_elements_info=ui_elements_info,
            document_summary=document_context,
            content_role=content_role,
            document_type=document_type,
        )

        logger.info(f"Analyzing test points for module: {section.title}")

        try:
            result = self.llm.generate_json(user_prompt, system_prompt)
            test_points, module_analysis = self._parse_result(result, section.title)
            for point in test_points:
                point.content_role = content_role
                point.document_type = document_type
            logger.info(f"Generated {len(test_points)} test points")
            return test_points, module_analysis
        except Exception as e:
            logger.error(f"Failed to analyze test points: {e}")
            fallback_points = self._fallback_analysis(section)
            for point in fallback_points:
                point.content_role = content_role
                point.document_type = document_type
            return fallback_points, ModuleAnalysis(module_name=section.title)

    def _prepare_sections(
        self,
        sections: List[RequirementSection],
    ) -> tuple[DocumentUnderstanding, List[RequirementSection]]:
        """先理解整份文档，再挑选适合生成用例的章节。"""
        understanding, usable = understand_document(
            self.llm,
            sections,
            prompt_manager=self.prompt_manager,
        )
        self.last_understanding = understanding
        self.last_usable_sections = usable
        return understanding, usable

    def analyze_all_sections(
        self,
        sections: List[RequirementSection],
        ui_results: Optional[Dict[str, UIAnalysisResult]] = None,
    ) -> tuple[List[TestPoint], Dict[str, ModuleAnalysis]]:
        """分析所有章节"""
        all_points: List[TestPoint] = []
        module_analyses: Dict[str, ModuleAnalysis] = {}
        point_index = 1

        ui_results = ui_results or {}
        filtered_sections = [s for s in sections if s.level <= 3]
        if not filtered_sections:
            self.last_understanding = DocumentUnderstanding()
            self.last_usable_sections = []
            return [], {}

        understanding, usable_sections = self._prepare_sections(filtered_sections)
        section_context = understanding.prompt_context()
        section_index_map = {id(section): idx for idx, section in enumerate(filtered_sections)}

        for section in usable_sections:
            idx = section_index_map.get(id(section), -1)
            role = understanding.role_for(idx, section)
            ui_result = ui_results.get(section.title)
            points, analysis = self.analyze_section(
                section,
                ui_result,
                document_context=section_context,
                content_role=role,
                document_type=understanding.document_type,
            )

            for point in points:
                point.point_id = f"TP-{point_index:04d}"
                point.module_name = section.title
                point.document_context = section_context
                point_index += 1
                all_points.append(point)

            module_analyses[section.title] = analysis

        deduplicated = self._deduplicate_points(all_points)

        logger.info(f"Total test points after deduplication: {len(deduplicated)}")
        return deduplicated, module_analyses

    def analyze_all_sections_parallel(
        self,
        sections: List[RequirementSection],
        ui_results: Optional[Dict[str, UIAnalysisResult]] = None,
        max_workers: int = 4,
    ) -> tuple[List[TestPoint], Dict[str, ModuleAnalysis]]:
        """并行分析所有章节，先做整份文档语义理解"""
        all_points: List[TestPoint] = []
        module_analyses: Dict[str, ModuleAnalysis] = {}
        point_index = 1
        ui_results = ui_results or {}

        filtered_sections = [s for s in sections if s.level <= 3]
        if not filtered_sections:
            self.last_understanding = DocumentUnderstanding()
            self.last_usable_sections = []
            return [], {}

        understanding, usable_sections = self._prepare_sections(filtered_sections)
        section_context = understanding.prompt_context()
        section_index_map = {id(section): idx for idx, section in enumerate(filtered_sections)}

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_section = {}
            for section in usable_sections:
                idx = section_index_map.get(id(section), -1)
                role = understanding.role_for(idx, section)
                ui_result = ui_results.get(section.title)
                future = executor.submit(
                    self.analyze_section,
                    section,
                    ui_result,
                    section_context,
                    role,
                    understanding.document_type,
                )
                future_to_section[future] = section

            for future in as_completed(future_to_section):
                section = future_to_section[future]
                try:
                    points, analysis = future.result()
                except Exception as e:
                    logger.error(f"Failed to analyze section {section.title}: {e}")
                    points = self._fallback_analysis(section)
                    analysis = ModuleAnalysis(module_name=section.title)

                for point in points:
                    point.point_id = f"TP-{point_index:04d}"
                    point.module_name = section.title
                    point.document_context = section_context
                    point_index += 1
                    all_points.append(point)

                module_analyses[section.title] = analysis

        deduplicated = self._deduplicate_points(all_points)
        logger.info(f"Total test points after parallel deduplication: {len(deduplicated)}")
        return deduplicated, module_analyses

    def _understand_document(
        self,
        sections: List[RequirementSection],
    ) -> tuple[str, List[RequirementSection]]:
        """兼容旧调用：返回文档上下文摘要和可生成用例的章节。"""
        understanding, usable_sections = self._prepare_sections(sections)
        return understanding.prompt_context(), usable_sections

    def _parse_result(
        self,
        result: Dict[str, Any],
        module_name: str
    ) -> tuple[List[TestPoint], ModuleAnalysis]:
        """解析LLM返回的结果"""
        points: List[TestPoint] = []

        raw_points = result.get("test_points", [])
        for i, raw in enumerate(raw_points):
            point = TestPoint(
                point_id=f"TP-TEMP-{i}",
                point_name=raw.get("point_name", ""),
                category=raw.get("category", "功能测试"),
                dimensions=raw.get("dimensions", ["正常场景"]),
                priority=raw.get("priority", "P1"),
                related_requirement=raw.get("related_requirement", ""),
                requirement_evidence=raw.get("requirement_evidence", ""),
                business_rules=raw.get("business_rules", []),
                data_requirements=raw.get("data_requirements", []),
                dependencies=raw.get("dependencies", []),
                test_coverage_suggestions=raw.get("test_coverage_suggestions", []),
                module_name=module_name,
            )
            points.append(point)

        raw_analysis = result.get("module_analysis", {})
        module_analysis = ModuleAnalysis(
            module_name=module_name,
            core_functions=raw_analysis.get("core_functions", []),
            secondary_functions=raw_analysis.get("secondary_functions", []),
            risk_areas=raw_analysis.get("risk_areas", []),
        )

        return points, module_analysis

    def _fallback_analysis(
        self,
        section: RequirementSection
    ) -> List[TestPoint]:
        """备用分析：当LLM不可用时使用简单拆分"""
        content_text = "\n".join(section.content)

        points: List[TestPoint] = []
        point_index = 1

        keywords = [
            ("新增", "新增创建"),
            ("编辑", "编辑修改"),
            ("删除", "删除禁用"),
            ("查询", "查询筛选"),
            ("导入", "导入导出"),
            ("导出", "导入导出"),
            ("登录", "登录认证"),
            ("权限", "权限角色"),
            ("审批", "流程审批"),
        ]

        for kw, category in keywords:
            if kw in content_text or kw in section.title:
                point = TestPoint(
                    point_id=f"TP-FALLBACK-{point_index}",
                    point_name=f"{section.title} - {kw}功能",
                    category=category,
                    dimensions=["正常场景", "异常输入", "边界值测试"],
                    priority="P1",
                    related_requirement=section.title,
                    requirement_evidence=content_text[:300],
                    business_rules=[],
                    data_requirements=[],
                    dependencies=[],
                    test_coverage_suggestions=[],
                    module_name=section.title,
                )
                points.append(point)
                point_index += 1

        if not points:
            point = TestPoint(
                point_id="TP-FALLBACK-001",
                point_name=f"{section.title} 功能",
                category="功能测试",
                dimensions=["正常场景", "异常输入"],
                priority="P1",
                related_requirement=section.title,
                requirement_evidence=content_text[:300],
                business_rules=[],
                data_requirements=[],
                dependencies=[],
                test_coverage_suggestions=[],
                module_name=section.title,
            )
            points.append(point)

        return points

    def _deduplicate_points(self, points: List[TestPoint]) -> List[TestPoint]:
        """去除重复的测试点"""
        seen_signatures = set()
        unique: List[TestPoint] = []

        for point in points:
            signature = f"{point.module_name}:{point.point_name}:{point.category}"
            normalized = signature.lower().strip()

            if normalized not in seen_signatures:
                seen_signatures.add(normalized)
                unique.append(point)

        return unique