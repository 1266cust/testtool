from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from datetime import datetime

from ..llm.client import LLMClient
from ..llm.prompts import PromptManager
from ..core.models import TestCase, ReviewResult, ReviewIssue, MissingScenario
from ..core.logging import get_logger

logger = get_logger("review.reviewer")


@dataclass
class ReviewConfig:
    """评审配置"""
    max_cases_per_review: int = 50
    check_redundancy: bool = True
    check_completeness: bool = True
    check_executability: bool = True


class TestCaseReviewer:
    """测试用例评审器"""

    def __init__(self, llm_client: LLMClient, max_workers: int = 4, max_cases_per_review: int = 50):
        self.llm = llm_client
        self.prompt_manager = PromptManager()
        self.max_workers = max(1, max_workers)
        self.max_cases_per_review = max(1, max_cases_per_review)

    def review_cases(
        self,
        cases: List[TestCase],
        requirement_context: str,
        module_name: str,
    ) -> ReviewResult:
        """评审测试用例：超过单批上限时自动分批评审并汇总。"""
        if not cases:
            return self._fallback_review_result(cases)

        batch_size = self.max_cases_per_review
        batches = [cases[i:i + batch_size] for i in range(0, len(cases), batch_size)]

        if len(batches) == 1:
            return self._review_batch(batches[0], requirement_context, module_name, total_cases=len(cases))

        # 多批并行评审后汇总
        from concurrent.futures import ThreadPoolExecutor

        def _run(batch):
            return self._review_batch(batch, requirement_context, module_name, total_cases=len(cases))

        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(batches))) as executor:
            results = list(executor.map(_run, batches))
        return self._merge_review_results(results, total_cases=len(cases))

    def _review_batch(
        self,
        cases: List[TestCase],
        requirement_context: str,
        module_name: str,
        total_cases: int = 0,
    ) -> ReviewResult:
        """评审单批测试用例"""
        cases_content = self._format_cases_for_review(cases)

        system_prompt, user_prompt = self.prompt_manager.build_prompt(
            "review_test_cases",
            module_name=module_name,
            requirement_context=requirement_context,
            cases_content=cases_content,
        )

        logger.info(f"Reviewing {len(cases)} cases for module: {module_name}")

        try:
            result = self.llm.generate_json(user_prompt, system_prompt)
            review_result = self._parse_review_result(result, cases, total_cases=total_cases)

            logger.info(f"Review score: {review_result.overall_score}")
            return review_result
        except Exception as e:
            logger.error(f"Failed to review cases: {e}")
            return self._fallback_review_result(cases)

    def _merge_review_results(self, results: List[ReviewResult], total_cases: int = 0) -> ReviewResult:
        """合并多批评审结果：分数按用例数加权，问题/建议拼接。"""
        if not results:
            return self._fallback_review_result([])
        if len(results) == 1:
            return results[0]

        total_weight = sum(r.total_cases or 1 for r in results)
        overall = sum(
            (r.overall_score or 0) * (r.total_cases or 1) for r in results
        ) / max(total_weight, 1)

        dimension_scores: Dict[str, float] = {}
        for r in results:
            for dim, score in (r.dimension_scores or {}).items():
                dimension_scores[dim] = dimension_scores.get(dim, 0.0) + (score or 0) * (r.total_cases or 1)
        dimension_scores = {d: round(v / max(total_weight, 1), 1) for d, v in dimension_scores.items()}

        issues = [i for r in results for i in r.issues]
        missing = [m for r in results for m in r.missing_scenarios]
        suggestions = list(dict.fromkeys(s for r in results for s in r.improvement_suggestions))

        return ReviewResult(
            overall_score=round(overall, 1),
            dimension_scores=dimension_scores,
            issues=issues,
            missing_scenarios=missing,
            improvement_suggestions=suggestions[:10],
            reviewed_at=datetime.now().isoformat(),
            total_cases=total_cases or sum(r.total_cases for r in results),
            redundant_cases_count=sum(r.redundant_cases_count for r in results),
            missing_scenarios_count=len(missing),
        )

    def review_all_modules(
        self,
        cases: List[TestCase],
        contexts_by_module: Dict[str, str],
    ) -> Dict[str, ReviewResult]:
        """评审所有模块（并行）"""
        cases_by_module: Dict[str, List[TestCase]] = {}
        for case in cases:
            cases_by_module.setdefault(case.module, []).append(case)

        modules = list(cases_by_module.keys())
        if not modules:
            return {}

        from concurrent.futures import ThreadPoolExecutor

        def _run(module_name: str) -> ReviewResult:
            context = contexts_by_module.get(module_name, "")
            return self.review_cases(cases_by_module[module_name], context, module_name)

        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(modules))) as executor:
            results = list(executor.map(_run, modules))
        return dict(zip(modules, results))

    def _format_cases_for_review(self, cases: List[TestCase]) -> str:
        """格式化用例用于评审"""
        lines = []

        for i, case in enumerate(cases):
            pre_preview = case.preconditions[:100] if case.preconditions else "无"
            process_preview = case.steps[:200] if case.steps else "无"
            expected_preview = case.expected_result[:100] if case.expected_result else "无"

            lines.append(f"""
【用例{i+1}】 {case.case_id}
- 名称: {case.name}
- 类型: {case.case_type}
- 预置条件: {pre_preview}
- 测试步骤: {process_preview}
- 预期结果: {expected_preview}
""")
        return "\n".join(lines)

    def _parse_review_result(
        self,
        result: Dict[str, Any],
        cases: List[TestCase],
        total_cases: int = 0,
    ) -> ReviewResult:
        """解析评审结果"""
        issues: List[ReviewIssue] = []

        for raw_issue in result.get("issues", []):
            issue = ReviewIssue(
                case_id=raw_issue.get("case_id", ""),
                issue_type=raw_issue.get("issue_type", "redundant_case"),
                description=raw_issue.get("description", ""),
                suggestion=raw_issue.get("suggestion", ""),
                severity=raw_issue.get("severity", "medium"),
            )
            issues.append(issue)

        missing_scenarios: List[MissingScenario] = []
        for raw_scenario in result.get("missing_scenarios", []):
            missing_scenario = MissingScenario(
                scenario_name=raw_scenario.get("scenario_name", ""),
                priority=raw_scenario.get("priority", "P1"),
                suggestion=raw_scenario.get("suggestion", ""),
            )
            missing_scenarios.append(missing_scenario)

        redundant_count = sum(
            1 for i in issues if i.issue_type == "redundant_case"
        )
        missing_count = len(missing_scenarios)

        return ReviewResult(
            overall_score=result.get("overall_score", 0),
            dimension_scores=result.get("dimension_scores", {}),
            issues=issues,
            missing_scenarios=missing_scenarios,
            improvement_suggestions=result.get("improvement_suggestions", []),
            reviewed_at=datetime.now().isoformat(),
            total_cases=total_cases or len(cases),
            redundant_cases_count=redundant_count,
            missing_scenarios_count=missing_count,
        )

    def _fallback_review_result(self, cases: List[TestCase]) -> ReviewResult:
        """备用评审结果"""
        return ReviewResult(
            overall_score=60,
            dimension_scores={
                "completeness": 70,
                "accuracy": 60,
                "executability": 60,
                "verifiability": 60,
                "non_redundancy": 70,
            },
            issues=[],
            missing_scenarios=[],
            improvement_suggestions=["无法执行智能评审，请配置LLM API Key"],
            reviewed_at=datetime.now().isoformat(),
            total_cases=len(cases),
            redundant_cases_count=0,
            missing_scenarios_count=0,
        )