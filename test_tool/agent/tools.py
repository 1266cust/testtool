from __future__ import annotations

import re
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..core.logging import get_logger
from ..core.models import TestCase

logger = get_logger("agent.tools")


@dataclass
class ToolContext:
    session: Any
    llm_client: Any
    llm_env: Any
    emit: Callable[[str, dict], None]


def _ok(**kwargs) -> dict:
    return {"ok": True, **kwargs}


def _err(message: str) -> dict:
    return {"ok": False, "error": message}


def _case_summary(case: TestCase) -> dict:
    return {
        "case_id": case.case_id,
        "module": case.module,
        "name": case.name,
        "case_type": case.case_type,
        "priority": case.priority,
    }


def _build_generation_config(llm_env, enable_review: bool = False, enable_auto_fix: bool = False):
    from ..core.config import GenerationConfig, LLMGenerationConfig

    llm_config = LLMGenerationConfig(
        enabled=True,
        api_key=getattr(llm_env, "api_key", None),
        base_url=getattr(llm_env, "base_url", None),
        provider=getattr(llm_env, "provider", "deepseek"),
        model_name=getattr(llm_env, "model_name", "deepseek-chat"),
        vision_provider=getattr(llm_env, "vision_provider", None),
        vision_model_name=getattr(llm_env, "vision_model_name", None),
        vision_api_key=getattr(llm_env, "vision_api_key", None),
        vision_base_url=getattr(llm_env, "vision_base_url", None),
    )
    return GenerationConfig(
        llm_config=llm_config,
        review_enabled=enable_review,
        auto_fix_enabled=enable_auto_fix,
    )


def parse_requirements(ctx: ToolContext, paths: Optional[List[str]] = None, text: Optional[str] = None) -> dict:
    """从文件路径或文本中解析需求，累积到会话需求上下文中。"""
    from ..parsers.image_parser import extract_text_from_file
    from ..utils.file_utils import is_supported_file

    chunks: List[str] = []
    used_files: List[str] = []

    for raw_path in paths or []:
        p = Path(raw_path).expanduser()
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and is_supported_file(f):
                    try:
                        chunks.append(extract_text_from_file(f))
                        used_files.append(str(f))
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(f"解析文件失败 {f}: {exc}")
        elif p.is_file():
            try:
                chunks.append(extract_text_from_file(p))
                used_files.append(str(p))
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"解析文件失败 {p}: {exc}")

    if text:
        chunks.append(text)

    combined = "\n\n".join(c for c in chunks if c and c.strip())
    if not combined.strip():
        return _err("未能从给定路径/文本中解析出需求内容。请提供需求文本或受支持的文件路径。")

    ctx.session.requirement_text = (ctx.session.requirement_text + "\n\n" + combined).strip()
    ctx.session.source_files.extend(f for f in used_files if f not in ctx.session.source_files)

    total = len(ctx.session.requirement_text)
    return _ok(
        parsed_files=used_files,
        added_chars=len(combined),
        total_requirement_chars=total,
        preview=combined[:400],
    )


def generate_test_cases(
    ctx: ToolContext,
    mode: str = "smart",
    min_cases: int = 100,
    project_id: str = "",
    requirement_text: Optional[str] = None,
    time_budget: int = 900,
) -> dict:
    """基于会话需求上下文生成测试用例，结果保存在会话中。"""
    import time as _time

    from ..generators import parse_requirement_path

    if requirement_text and requirement_text.strip():
        ctx.session.requirement_text = (
            ctx.session.requirement_text + "\n\n" + requirement_text
        ).strip()

    if not ctx.session.requirement_text.strip():
        return _err("尚无需求内容。请先调用 parse_requirements 提供需求文本或文件。")

    try:
        min_cases = max(1, int(min_cases))
    except (TypeError, ValueError):
        min_cases = 100

    try:
        time_budget = max(60, int(time_budget))
    except (TypeError, ValueError):
        time_budget = 900

    if mode not in {"smart", "template"}:
        mode = "smart"

    req_path = ctx.session.upload_dir / "requirement.txt"
    req_path.write_text(ctx.session.requirement_text, encoding="utf-8")

    has_key = bool(getattr(ctx.llm_env, "api_key", None))
    use_llm = mode == "smart" and has_key and ctx.llm_client is not None
    effective_mode = "smart" if use_llm else "template"

    cfg = _build_generation_config(ctx.llm_env)
    if use_llm:
        # 限制单次 LLM 超时与重试，保证总耗时可控（超时×重试不超过时间预算的一半）
        budget_per_call = max(30, time_budget // 4)
        llm_config = cfg.llm_config
        llm_config.timeout_seconds = min(
            getattr(llm_config, "timeout_seconds", 120) or 120, budget_per_call
        )
        llm_config.retry_count = 1 if budget_per_call < 120 else 2

    # 进度回调：把生成器内部阶段进度透传给前端（SSE progress 事件）
    def _progress(stage: str, current: int, total: int, message: str) -> None:
        try:
            ctx.emit("progress", {
                "tool": "generate_test_cases",
                "stage": stage,
                "current": current,
                "total": total,
                "message": message,
            })
        except Exception:  # noqa: BLE001
            pass

    cfg.progress_callback = _progress

    started = _time.monotonic()
    try:
        cases = parse_requirement_path(
            req_path,
            min_cases=min_cases,
            cfg=cfg,
            use_llm=use_llm,
            project_id=project_id,
        )
    except TimeoutError as exc:
        logger.error(f"生成用例超时: {exc}")
        return _err(f"生成用例超时（预算 {time_budget} 秒），请减少需求内容或降低 min_cases 后重试。")
    except Exception as exc:  # noqa: BLE001
        logger.error(f"生成用例失败: {exc}")
        return _err(f"生成用例失败: {exc}")
    finally:
        elapsed = _time.monotonic() - started
        if elapsed > time_budget:
            logger.warning(f"生成用例耗时 {elapsed:.0f}s 超出预算 {time_budget}s")

    if not cases:
        return _err("未生成任何测试用例，请补充需求内容后重试。")

    ctx.session.cases = cases
    ctx.session.reset_derived()

    modules = list(dict.fromkeys(c.module for c in cases))
    return _ok(
        count=len(cases),
        mode=effective_mode,
        modules=modules,
        elapsed_seconds=round(elapsed, 1),
        sample=[_case_summary(c) for c in cases[:5]],
    )


def list_test_cases(ctx: ToolContext, module: Optional[str] = None, limit: int = 20) -> dict:
    """列出会话中当前的测试用例。"""
    cases = ctx.session.cases
    if not cases:
        return _err("会话中暂无测试用例，请先调用 generate_test_cases。")

    filtered = [c for c in cases if not module or module in c.module]
    try:
        limit = max(1, int(limit))
    except (TypeError, ValueError):
        limit = 20

    return _ok(
        total=len(cases),
        matched=len(filtered),
        cases=[_case_summary(c) for c in filtered[:limit]],
        truncated=len(filtered) > limit,
    )


def _case_detail(case: TestCase) -> dict:
    return {
        "case_id": case.case_id,
        "module": case.module,
        "name": case.name,
        "acceptance_purpose": case.acceptance_purpose,
        "preconditions": case.preconditions,
        "steps": case.steps,
        "expected_result": case.expected_result,
        "case_type": case.case_type,
        "priority": case.priority,
    }


def _find_case(session, case_id: str):
    target = (case_id or "").strip()
    if not target:
        return None
    for c in session.cases:
        if c.case_id == target:
            return c
    return None


def get_test_case_detail(ctx: ToolContext, case_id: str = "") -> dict:
    """查看指定用例ID的完整内容（含步骤、预期结果等全部字段）。"""
    if not ctx.session.cases:
        return _err("会话中暂无测试用例，请先调用 generate_test_cases。")

    case = _find_case(ctx.session, case_id)
    if case is None:
        return _err(f"未找到用例 {case_id or '(空)'}。可先调用 list_test_cases 查看现有用例ID。")
    return _ok(case=_case_detail(case))


def update_test_case(
    ctx: ToolContext,
    case_id: str = "",
    name: Optional[str] = None,
    module: Optional[str] = None,
    acceptance_purpose: Optional[str] = None,
    preconditions: Optional[str] = None,
    steps: Optional[str] = None,
    expected_result: Optional[str] = None,
    case_type: Optional[str] = None,
    priority: Optional[str] = None,
) -> dict:
    """更新指定测试用例的字段，仅更新提供的字段，其余保持不变。"""
    case = _find_case(ctx.session, case_id)
    if case is None:
        return _err(f"未找到用例 {case_id or '(空)'}。可先调用 list_test_cases 查看现有用例ID。")

    updates: Dict[str, str] = {}
    field_values = {
        "name": name,
        "module": module,
        "acceptance_purpose": acceptance_purpose,
        "preconditions": preconditions,
        "steps": steps,
        "expected_result": expected_result,
        "case_type": case_type,
    }
    for field_name, value in field_values.items():
        if value is None:
            continue
        value = str(value).strip()
        if not value:
            continue
        setattr(case, field_name, value)
        updates[field_name] = value

    if priority is not None:
        normalized = str(priority).strip().upper()
        if normalized:
            case.priority = normalized
            updates["priority"] = normalized

    if not updates:
        return _err(
            "未提供任何要更新的字段。可选字段：name/module/acceptance_purpose/"
            "preconditions/steps/expected_result/case_type/priority。"
        )
    return _ok(case_id=case.case_id, updated_fields=sorted(updates.keys()), case=_case_detail(case))


def delete_test_cases(
    ctx: ToolContext,
    case_ids: Optional[List[str]] = None,
    module: Optional[str] = None,
) -> dict:
    """删除测试用例：按用例ID列表删除，或按模块名过滤删除（两者至少提供一个）。"""
    cases = ctx.session.cases
    if not cases:
        return _err("会话中暂无测试用例，请先调用 generate_test_cases。")

    ids = {str(c).strip() for c in (case_ids or []) if str(c).strip()}
    module_filter = (module or "").strip()
    if not ids and not module_filter:
        return _err("请提供 case_ids（用例ID列表）或 module（模块名）。")

    if ids:
        removed = [c for c in cases if c.case_id in ids]
        missing = sorted(ids - {c.case_id for c in cases})
    else:
        removed = [c for c in cases if module_filter in c.module]
        missing = []

    if not removed:
        detail = f"未找到用例ID: {missing}" if missing else f"未找到匹配模块: {module_filter}"
        return _err(f"没有匹配的用例被删除。{detail}")

    removed_ids = {c.case_id for c in removed}
    ctx.session.cases = [c for c in cases if c.case_id not in removed_ids]
    return _ok(
        deleted_count=len(removed_ids),
        deleted_ids=sorted(removed_ids),
        remaining_count=len(ctx.session.cases),
        missing_ids=missing,
    )


def get_case_statistics(ctx: ToolContext) -> dict:
    """统计当前测试用例分布：按模块、用例类型、优先级分组计数。"""
    cases = ctx.session.cases
    if not cases:
        return _err("会话中暂无测试用例，请先调用 generate_test_cases。")

    def _count(key_fn) -> Dict[str, int]:
        counter: Dict[str, int] = {}
        for c in cases:
            key = key_fn(c) or "未分类"
            counter[key] = counter.get(key, 0) + 1
        return dict(sorted(counter.items(), key=lambda kv: -kv[1]))

    return _ok(
        total=len(cases),
        by_module=_count(lambda c: c.module),
        by_case_type=_count(lambda c: c.case_type),
        by_priority=_count(lambda c: c.priority),
    )


def import_test_cases(ctx: ToolContext, path: str = "", mode: str = "append") -> dict:
    """从服务器上的 CSV/Excel 文件导入已有测试用例到会话中。"""
    from ..parsers.case_importer import import_cases

    p = Path((path or "").strip()).expanduser()
    if not p.is_file():
        return _err(f"文件不存在: {path or '(空)'}")

    try:
        imported = import_cases(p)
    except Exception as exc:  # noqa: BLE001
        logger.error(f"导入用例失败: {exc}")
        return _err(f"导入失败: {exc}")

    valid = [c for c in imported if (c.name or "").strip()]
    if not valid:
        return _err("文件中未解析到有效用例（需包含 用例ID/用例模块/用例名称/操作步骤 等表头）。")

    effective_mode = "replace" if (mode or "").lower() == "replace" else "append"
    if effective_mode == "replace":
        ctx.session.cases = []

    max_seq = 0
    for c in ctx.session.cases:
        m = re.match(r"TC-(\d+)$", c.case_id)
        if m:
            max_seq = max(max_seq, int(m.group(1)))

    existing_ids = {c.case_id for c in ctx.session.cases}
    renumbered = 0
    for c in valid:
        if not c.case_id or c.case_id in existing_ids:
            max_seq += 1
            c.case_id = f"TC-{max_seq:06d}"
            renumbered += 1
        existing_ids.add(c.case_id)

    ctx.session.cases.extend(valid)
    modules = list(dict.fromkeys(c.module for c in ctx.session.cases))
    return _ok(
        imported_count=len(valid),
        renumbered_count=renumbered,
        mode=effective_mode,
        total_cases=len(ctx.session.cases),
        modules=modules,
    )


def get_session_status(ctx: ToolContext) -> dict:
    """查看当前会话状态概览：需求上下文、用例、评审、修复与导出情况。"""
    s = ctx.session
    review = s.review_result
    return _ok(
        requirement_chars=len(s.requirement_text),
        source_files=s.source_files,
        total_cases=len(s.cases),
        modules=list(dict.fromkeys(c.module for c in s.cases)),
        reviewed=review is not None,
        review_score=getattr(review, "overall_score", None) if review is not None else None,
        fix_applied=bool(s.fix_summary),
        export_files=s.export_files,
    )


def get_requirement_text(ctx: ToolContext, offset: int = 0, limit: int = 2000) -> dict:
    """分段查看当前会话中累积的需求上下文内容。"""
    text = ctx.session.requirement_text
    if not text.strip():
        return _err("当前会话尚无需求上下文，请先调用 parse_requirements。")

    try:
        offset = max(0, int(offset))
        limit = max(1, int(limit))
    except (TypeError, ValueError):
        offset, limit = 0, 2000

    content = text[offset:offset + limit]
    return _ok(
        total_chars=len(text),
        offset=offset,
        returned_chars=len(content),
        has_more=offset + len(content) < len(text),
        content=content,
    )


def clear_requirement_context(ctx: ToolContext) -> dict:
    """清空会话中的需求上下文、用例与评审结果，用于重新开始新任务。"""
    ctx.session.requirement_text = ""
    ctx.session.source_files = []
    ctx.session.cases = []
    ctx.session.reset_derived()
    return _ok(cleared=True)


def generate_automation_code(
    ctx: ToolContext,
    mode: str = "smart",
    base_url: str = "https://example.com",
    module: Optional[str] = None,
    case_ids: Optional[List[str]] = None,
    max_cases: int = 0,
) -> dict:
    """将会话中的测试用例转化为 Playwright (Python) 自动化测试脚本。

    smart 模式用 LLM 逐条生成可运行脚本；template 模式生成带 TODO 的骨架（无 LLM 也可用）。
    默认全量转换；输出一个整体回归脚本，每条用例对应一个独立测试方法。
    """
    from ..generators.code_generator import (
        generate_code_from_cases_llm,
        generate_code_from_cases_template,
    )

    cases = ctx.session.cases
    if not cases:
        return _err("会话中暂无测试用例，请先调用 generate_test_cases。")

    # 圈选范围：case_ids 精确 > module 模糊 > 全部
    if case_ids:
        id_set = {str(c).strip() for c in case_ids if str(c).strip()}
        selected = [c for c in cases if c.case_id in id_set]
        missing = sorted(id_set - {c.case_id for c in selected})
        if missing:
            return _err(f"未找到用例: {missing[:5]}。可先调用 list_test_cases 查看现有用例ID。")
    elif module:
        selected = [c for c in cases if module in c.module]
        if not selected:
            return _err(f"未找到匹配模块 '{module}' 的用例。可先调用 list_test_cases 查看模块。")
    else:
        selected = cases

    try:
        max_cases = int(max_cases)
    except (TypeError, ValueError):
        max_cases = 0
    if max_cases > 0:
        max_cases = min(max_cases, 50)

    has_key = bool(getattr(ctx.llm_env, "api_key", None))
    use_llm = mode == "smart" and has_key and ctx.llm_client is not None
    effective_mode = "smart" if use_llm else "template"

    def _progress(stage: str, current: int, total: int, message: str) -> None:
        try:
            ctx.emit("progress", {
                "tool": "generate_automation_code",
                "stage": stage,
                "current": current,
                "total": total,
                "message": message,
            })
        except Exception:  # noqa: BLE001
            pass

    _progress("parsing", 0, 0, f"已选定 {len(selected)} 条用例，开始生成脚本...")

    system_name = "目标系统"
    try:
        if use_llm:
            case_total = min(len(selected), max_cases) if max_cases > 0 else len(selected)
            _progress("generating", 0, case_total, "LLM 逐条用例生成中...")

            class _ProgressClient:
                def __init__(self, inner):
                    self._inner = inner
                    self._case = 0

                def generate(self, prompt, system_prompt=None, **kw):
                    self._case += 1
                    _progress("generating", self._case, case_total,
                              f"第 {self._case}/{case_total} 条用例精细生成中...")
                    return self._inner.generate(prompt, system_prompt=system_prompt, **kw)

            result = generate_code_from_cases_llm(
                selected, _ProgressClient(ctx.llm_client),
                base_url=base_url, system_name=system_name, max_cases=max_cases,
            )
        else:
            result = generate_code_from_cases_template(
                selected, base_url=base_url, system_name=system_name, max_cases=max_cases,
            )
    except Exception as exc:  # noqa: BLE001
        logger.error(f"生成自动化代码失败: {exc}")
        return _err(f"生成自动化代码失败: {exc}")

    if not result.code.strip():
        return _err("未生成有效代码，请重试或改用 template 模式。")

    # 保存文件
    out_dir = ctx.session.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_{module}" if module else ""
    code_path = out_dir / f"test_automation{suffix}.py"
    code_path.write_text(result.code, encoding="utf-8")

    item = {
        "name": code_path.name,
        "url": f"/download/{ctx.session.job_id}/{code_path.name}",
        "format": "python",
    }
    if item not in ctx.session.export_files:
        ctx.session.export_files.append(item)

    # 语法自检
    syntax_ok = True
    try:
        compile(result.code, str(code_path), "exec")
    except SyntaxError as exc:
        syntax_ok = False
        logger.warning(f"生成代码语法错误: {exc}")

    return _ok(
        mode=effective_mode,
        selected_cases=len(selected),
        generated_cases=len(result.case_methods),
        code_file=item,
        case_methods=result.case_methods,
        files=ctx.session.export_files,
        syntax_ok=syntax_ok,
        recommended_path=result.recommended_file_path,
        instructions=result.integration_instructions,
        code_preview=result.code[:500],
    )


def _case_id_from_test_name(test_name: str) -> str:
    """从 pytest 方法名还原常见用例ID，如 test_tc_000001 -> TC-000001。"""
    match = re.search(r"test_(tc_[0-9]+)", test_name, re.IGNORECASE)
    if not match:
        return ""
    return match.group(1).replace("_", "-", 1).upper()


def _parse_junit_report(path: Path) -> dict:
    """解析 pytest JUnit XML，形成执行统计和逐用例结果。"""
    root = ET.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find(".//testsuite")
    if suite is None:
        raise ValueError("JUnit 报告中未找到 testsuite")

    def _int(name: str) -> int:
        return int(float(suite.get(name, "0") or 0))

    case_results: List[dict] = []
    for item in suite.findall("testcase"):
        method_name = item.get("name", "")
        if item.find("failure") is not None:
            node = item.find("failure")
            status = "failed"
        elif item.find("error") is not None:
            node = item.find("error")
            status = "error"
        elif item.find("skipped") is not None:
            node = item.find("skipped")
            status = "skipped"
        else:
            node = None
            status = "passed"

        message = ""
        if node is not None:
            message = node.get("message") or (node.text or "").strip()

        case_results.append({
            "case_id": _case_id_from_test_name(method_name),
            "method_name": method_name,
            "class_name": item.get("classname", ""),
            "status": status,
            "duration_seconds": float(item.get("time", "0") or 0),
            "message": message[:1000],
        })

    return {
        "total": _int("tests"),
        "failures": _int("failures"),
        "errors": _int("errors"),
        "skipped": _int("skipped"),
        "duration_seconds": float(suite.get("time", "0") or 0),
        "case_results": case_results,
    }


def run_automation_code(
    ctx: ToolContext,
    module: Optional[str] = None,
    headless: bool = True,
    timeout_seconds: int = 900,
) -> dict:
    """运行当前会话生成的整体回归脚本，并保存执行结果与失败截图/Trace。

    只允许运行会话输出目录中的 test_automation*.py，避免把用户输入当成任意命令执行。
    """
    out_dir = ctx.session.output_dir
    if module:
        if Path(module).name != module or module in {".", ".."}:
            return _err("模块名不合法")
        script_path = out_dir / f"test_automation_{module}.py"
    else:
        script_path = out_dir / "test_automation.py"

    if not script_path.is_file():
        return _err(
            "未找到可执行的整体回归脚本。请先调用 generate_automation_code 生成 test_automation.py。"
        )

    try:
        timeout_seconds = int(timeout_seconds)
    except (TypeError, ValueError):
        timeout_seconds = 900
    timeout_seconds = max(30, min(timeout_seconds, 3600))

    started_at = datetime.now()
    run_id = started_at.strftime("%Y%m%d_%H%M%S_%f")
    prefix = f"execution_{run_id}"
    junit_path = out_dir / f"{prefix}_junit.xml"
    log_path = out_dir / f"{prefix}_pytest.log"
    report_path = out_dir / f"{prefix}_report.json"
    artifacts_dir = out_dir / f"{prefix}_artifacts"
    artifacts_zip = out_dir / f"{prefix}_artifacts.zip"

    command = [
        sys.executable,
        "-m",
        "pytest",
        str(script_path),
        f"--junitxml={junit_path}",
        "--color=no",
    ]
    # playwright 专属参数只在安装了 pytest-playwright 时传入，否则 pytest 会因无法识别参数直接退出
    import importlib.util

    if importlib.util.find_spec("pytest_playwright") is not None:
        command.extend([
            f"--output={artifacts_dir}",
            "--tracing=retain-on-failure",
            "--screenshot=only-on-failure",
            "--video=retain-on-failure",
        ])
        if not headless:
            command.append("--headed")

    try:
        ctx.emit("progress", {
            "tool": "run_automation_code",
            "stage": "executing",
            "current": 0,
            "total": 1,
            "message": f"正在执行整体回归脚本：{script_path.name}",
        })
        with log_path.open("w", encoding="utf-8") as log_file:
            process = subprocess.run(  # noqa: S603
                command,
                cwd=out_dir,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        return_code = process.returncode
        timeout_error = False
    except subprocess.TimeoutExpired:
        return_code = 124
        timeout_error = True
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(f"\n[执行超时] 超过 {timeout_seconds} 秒，已停止本次回归。\n")
    except Exception as exc:  # noqa: BLE001
        logger.error(f"执行自动化脚本失败: {exc}")
        return _err(f"执行自动化脚本失败: {exc}")

    if timeout_error or not junit_path.is_file():
        detail = "执行超时" if timeout_error else "未生成 JUnit 结果"
        log_item = {
            "name": log_path.name,
            "url": f"/download/{ctx.session.job_id}/{log_path.name}",
            "format": "text",
        }
        if log_item not in ctx.session.export_files:
            ctx.session.export_files.append(log_item)
        return _err(
            f"回归执行未完成：{detail}。请下载执行日志排查；"
            "如缺少浏览器，请先运行 playwright install chromium。"
        )

    try:
        parsed = _parse_junit_report(junit_path)
    except Exception as exc:  # noqa: BLE001
        return _err(f"解析执行报告失败: {exc}")

    passed = sum(item["status"] == "passed" for item in parsed["case_results"])
    failed = sum(item["status"] == "failed" for item in parsed["case_results"])
    errors = sum(item["status"] == "error" for item in parsed["case_results"])
    skipped = sum(item["status"] == "skipped" for item in parsed["case_results"])
    finished_at = datetime.now()

    if artifacts_dir.exists() and any(artifacts_dir.iterdir()):
        shutil.make_archive(str(artifacts_zip.with_suffix("")), "zip", artifacts_dir)

    run_record = {
        "run_id": run_id,
        "script": script_path.name,
        "module": module or "",
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "duration_seconds": round((finished_at - started_at).total_seconds(), 3),
        "return_code": return_code,
        "total": parsed["total"],
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "all_passed": return_code == 0 and failed == 0 and errors == 0,
        "case_results": parsed["case_results"],
        "report_file": report_path.name,
        "junit_file": junit_path.name,
        "log_file": log_path.name,
        "artifacts_file": artifacts_zip.name if artifacts_zip.exists() else "",
    }
    report_path.write_text(json.dumps(run_record, ensure_ascii=False, indent=2), encoding="utf-8")
    ctx.session.execution_runs.append(run_record)

    downloadable = [
        {"name": report_path.name, "url": f"/download/{ctx.session.job_id}/{report_path.name}", "format": "json"},
        {"name": junit_path.name, "url": f"/download/{ctx.session.job_id}/{junit_path.name}", "format": "xml"},
        {"name": log_path.name, "url": f"/download/{ctx.session.job_id}/{log_path.name}", "format": "text"},
    ]
    if artifacts_zip.exists():
        downloadable.append({
            "name": artifacts_zip.name,
            "url": f"/download/{ctx.session.job_id}/{artifacts_zip.name}",
            "format": "zip",
        })
    for item in downloadable:
        if item not in ctx.session.export_files:
            ctx.session.export_files.append(item)

    ctx.emit("progress", {
        "tool": "run_automation_code",
        "stage": "executing",
        "current": 1,
        "total": 1,
        "message": (
            f"回归执行完成：通过 {passed}，失败 {failed + errors}，"
            f"跳过 {skipped}，共 {parsed['total']} 条"
        ),
    })

    return _ok(
        run_id=run_id,
        script=script_path.name,
        total=parsed["total"],
        passed=passed,
        failed=failed,
        errors=errors,
        skipped=skipped,
        all_passed=run_record["all_passed"],
        duration_seconds=run_record["duration_seconds"],
        case_results=parsed["case_results"][:50],
        report_file=downloadable[0],
        files=downloadable,
    )


def _make_llm_client(ctx: ToolContext):
    from ..llm.client import LLMConfig, get_shared_llm_client

    if getattr(ctx.llm_env, "api_key", None) is None:
        return None
    return get_shared_llm_client(
        LLMConfig(
            provider=getattr(ctx.llm_env, "provider", "deepseek"),
            model_name=getattr(ctx.llm_env, "model_name", "deepseek-chat"),
            api_key=getattr(ctx.llm_env, "api_key", None),
            base_url=getattr(ctx.llm_env, "base_url", None),
        )
    )


def review_test_cases(ctx: ToolContext) -> dict:
    """对会话中的测试用例执行 LLM 评审，结果保存在会话中。"""
    from ..review.reviewer import TestCaseReviewer

    cases = ctx.session.cases
    if not cases:
        return _err("会话中暂无测试用例，请先调用 generate_test_cases。")

    client = ctx.llm_client or _make_llm_client(ctx)
    if client is None:
        return _err("未配置 LLM API Key，无法执行评审。")

    reviewer = TestCaseReviewer(client)
    module_name = cases[0].module if cases else ""
    try:
        result = reviewer.review_cases(cases, ctx.session.requirement_text[:4000], module_name)
    except Exception as exc:  # noqa: BLE001
        logger.error(f"评审失败: {exc}")
        return _err(f"评审失败: {exc}")

    ctx.session.review_result = result
    return _ok(
        overall_score=result.overall_score,
        dimension_scores=result.dimension_scores,
        total_cases=result.total_cases,
        redundant_cases_count=result.redundant_cases_count,
        missing_scenarios_count=result.missing_scenarios_count,
        issues=[
            {
                "case_id": i.case_id,
                "issue_type": i.issue_type,
                "severity": i.severity,
                "description": i.description,
                "suggestion": i.suggestion,
            }
            for i in result.issues[:10]
        ],
        missing_scenarios=[
            {"scenario_name": s.scenario_name, "priority": s.priority, "suggestion": s.suggestion}
            for s in result.missing_scenarios[:10]
        ],
        improvement_suggestions=result.improvement_suggestions[:5],
    )


def auto_fix_test_cases(ctx: ToolContext) -> dict:
    """基于最近一次评审结果自动修复用例（去重/补全/修复问题用例）。"""
    from ..review.auto_fixer import AutoFixer

    cases = ctx.session.cases
    if not cases:
        return _err("会话中暂无测试用例，请先调用 generate_test_cases。")

    review_result = ctx.session.review_result
    if review_result is None:
        return _err("尚无评审结果。请先调用 review_test_cases 进行评审。")

    client = ctx.llm_client or _make_llm_client(ctx)
    fixer = AutoFixer(client)
    module_name = cases[0].module if cases else ""
    try:
        fixed = fixer.apply_fixes(
            cases, review_result, ctx.session.requirement_text[:4000], module_name
        )
    except Exception as exc:  # noqa: BLE001
        logger.error(f"自动修复失败: {exc}")
        return _err(f"自动修复失败: {exc}")

    ctx.session.cases = fixed.cases
    ctx.session.fix_summary = fixed.fix_summary
    ctx.session.modified_cases = fixed.modified_cases

    return _ok(
        fix_summary=fixed.fix_summary,
        total_after_fix=len(fixed.cases),
        removed_count=len(fixed.removed_case_ids),
        added_count=len(fixed.added_cases),
        modified_count=len(fixed.modified_cases),
        modified_cases=[
            {"case_id": m.case_id, "type": m.modification_type, "summary": m.modification_summary}
            for m in fixed.modified_cases[:10]
        ],
    )


def export_test_cases(ctx: ToolContext, format: str = "markdown") -> dict:
    """导出会话中当前的测试用例，返回下载链接。"""
    from ..exporters import (
        export_cases_to_csv,
        export_cases_to_excel,
        export_cases_to_freemind,
        export_cases_to_markdown,
        export_cases_to_word,
        export_cases_to_xmind,
    )

    cases = ctx.session.cases
    if not cases:
        return _err("会话中暂无测试用例，请先调用 generate_test_cases。")

    fmt = (format or "markdown").lower()
    out_dir = ctx.session.output_dir
    job_id = ctx.session.job_id
    root_title = "测试用例"

    exporters = {
        "markdown": (".md", lambda p: export_cases_to_markdown(cases, p)),
        "excel": (".xlsx", lambda p: export_cases_to_excel(cases, p)),
        "csv": (".csv", lambda p: export_cases_to_csv(cases, p)),
        "word": (".docx", lambda p: export_cases_to_word(cases, p)),
        "xmind": (".xmind", lambda p: export_cases_to_xmind(cases, p, root_title)),
        "freemind": (".mm", lambda p: export_cases_to_freemind(cases, p, root_title)),
    }

    def _export_one(single_fmt: str) -> dict:
        suffix, export_fn = exporters[single_fmt]
        path = export_fn(out_dir / f"test_cases{suffix}")
        item = {"name": path.name, "url": f"/download/{job_id}/{path.name}", "format": single_fmt}
        if item not in ctx.session.export_files:
            ctx.session.export_files.append(item)
        return item

    # all = 全部格式；未知格式回退 Markdown
    targets = list(exporters.keys()) if fmt == "all" else ([fmt] if fmt in exporters else ["markdown"])

    try:
        latest = None
        for single_fmt in targets:
            latest = _export_one(single_fmt)
    except Exception as exc:  # noqa: BLE001
        logger.error(f"导出失败: {exc}")
        return _err(f"导出失败: {exc}")

    return _ok(
        files=ctx.session.export_files,
        latest=latest,
        exported_formats=targets,
        total_cases=len(cases),
    )


TOOL_HANDLERS: Dict[str, Callable[..., dict]] = {
    "parse_requirements": parse_requirements,
    "generate_test_cases": generate_test_cases,
    "list_test_cases": list_test_cases,
    "get_test_case_detail": get_test_case_detail,
    "update_test_case": update_test_case,
    "delete_test_cases": delete_test_cases,
    "get_case_statistics": get_case_statistics,
    "import_test_cases": import_test_cases,
    "review_test_cases": review_test_cases,
    "auto_fix_test_cases": auto_fix_test_cases,
    "export_test_cases": export_test_cases,
    "generate_automation_code": generate_automation_code,
    "run_automation_code": run_automation_code,
    "get_session_status": get_session_status,
    "get_requirement_text": get_requirement_text,
    "clear_requirement_context": clear_requirement_context,
}


TOOL_SCHEMAS: List[dict] = [
    {
        "type": "function",
        "function": {
            "name": "parse_requirements",
            "description": (
                "解析需求来源并累积到会话需求上下文中。可传入一组文件/目录路径（支持 txt/md/docx/pdf/"
                "xlsx/csv/json/html 及图片）或直接传入需求文本。生成用例前必须先准备需求上下文。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "服务器上的文件或目录路径列表（可选）",
                    },
                    "text": {"type": "string", "description": "直接提供的需求文本（可选）"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_test_cases",
            "description": "基于会话中的需求上下文生成测试用例。支持 smart(LLM 智能) 与 template(模板) 两种模式。",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["smart", "template"], "description": "生成模式"},
                    "min_cases": {"type": "integer", "description": "最少生成用例条数，默认 100"},
                    "project_id": {"type": "string", "description": "知识库项目 ID（可选）"},
                    "requirement_text": {"type": "string", "description": "本轮补充的需求文本（可选，会追加到上下文）"},
                    "time_budget": {"type": "integer", "description": "总时间预算（秒），默认 900，范围 60-3600"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_test_cases",
            "description": "列出会话中当前已有的测试用例（可按模块过滤）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "module": {"type": "string", "description": "按模块名过滤（可选）"},
                    "limit": {"type": "integer", "description": "返回条数上限，默认 20"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_test_case_detail",
            "description": "查看指定用例ID的完整内容（含验收目的、预置条件、操作步骤、预期结果等全部字段）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string", "description": "用例ID，如 TC-000001"},
                },
                "required": ["case_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_test_case",
            "description": "更新指定测试用例的字段，仅更新提供的字段，其余保持不变。可用于按用户要求改名、补充步骤、调整优先级等。",
            "parameters": {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string", "description": "要更新的用例ID"},
                    "name": {"type": "string", "description": "新的用例名称（可选）"},
                    "module": {"type": "string", "description": "新的所属模块（可选）"},
                    "acceptance_purpose": {"type": "string", "description": "新的验收目的（可选）"},
                    "preconditions": {"type": "string", "description": "新的预置条件（可选）"},
                    "steps": {"type": "string", "description": "新的操作步骤（可选）"},
                    "expected_result": {"type": "string", "description": "新的预期结果（可选）"},
                    "case_type": {"type": "string", "description": "新的用例类型（可选）"},
                    "priority": {"type": "string", "enum": ["P0", "P1", "P2"], "description": "新的优先级（可选）"},
                },
                "required": ["case_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_test_cases",
            "description": "删除测试用例：按用例ID列表删除，或按模块名过滤删除。case_ids 与 module 至少提供一个。",
            "parameters": {
                "type": "object",
                "properties": {
                    "case_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "要删除的用例ID列表（可选）",
                    },
                    "module": {"type": "string", "description": "按模块名过滤删除该模块全部用例（可选）"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_case_statistics",
            "description": "统计当前测试用例分布：按模块、用例类型、优先级分组计数。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "import_test_cases",
            "description": "从服务器上的 CSV/Excel 用例文件导入已有测试用例到会话中（表头需含 用例ID/用例模块/用例名称 等）。默认追加，mode=replace 时先清空再导入。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "服务器上的用例文件路径（.csv/.xlsx/.xlsm）"},
                    "mode": {"type": "string", "enum": ["append", "replace"], "description": "导入模式，默认 append"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_automation_code",
            "description": (
                "将会话中的测试用例转化为 Playwright (Python) 自动化测试脚本并返回下载链接。"
                "默认全量转换，输出一个整体回归脚本；每条用例对应一个独立测试方法。"
                "smart 模式（LLM）按用例逐条精细生成后组装；template 模式生成带 TODO 注释的骨架。"
                "可按 module/case_ids 圈选，或用 max_cases 设置正数上限。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["smart", "template"], "description": "生成模式，默认 smart（无 API Key 自动回退 template）"},
                    "base_url": {"type": "string", "description": "被测系统基础 URL，默认 https://example.com"},
                    "module": {"type": "string", "description": "仅转换指定模块的用例（可选）"},
                    "case_ids": {"type": "array", "items": {"type": "string"}, "description": "仅转换指定用例ID列表（可选，优先于 module）"},
                    "max_cases": {"type": "integer", "description": "最多转换条数；默认 0 表示全量，正数上限为 50"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_session_status",
            "description": "查看当前会话状态概览：需求上下文规模、用例数量与模块、评审/修复状态、已导出文件。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_automation_code",
            "description": (
                "运行当前会话生成的整体 Playwright 回归脚本，返回通过/失败/跳过统计、"
                "逐用例结果、JUnit/JSON 报告和失败截图 Trace 下载链接。"
                "执行前必须已通过 generate_automation_code 生成 test_automation.py。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "module": {"type": "string", "description": "运行指定模块生成的 test_automation_<module>.py（可选）"},
                    "headless": {"type": "boolean", "description": "是否无头执行，默认 true"},
                    "timeout_seconds": {"type": "integer", "description": "执行超时时间（秒），默认 900，范围 30-3600"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_requirement_text",
            "description": "分段查看当前会话中累积的需求上下文内容。内容较长时可用 offset/limit 分段读取。",
            "parameters": {
                "type": "object",
                "properties": {
                    "offset": {"type": "integer", "description": "起始字符位置，默认 0"},
                    "limit": {"type": "integer", "description": "返回字符数上限，默认 2000"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clear_requirement_context",
            "description": "清空会话中的需求上下文、用例与评审结果，用于重新开始一个全新任务。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "review_test_cases",
            "description": "对会话中的测试用例执行 LLM 评审，返回综合评分、问题清单与缺失场景。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "auto_fix_test_cases",
            "description": "基于最近一次评审结果自动修复用例：删除冗余、修复模糊步骤/不可验证结果、补充缺失场景。必须先完成评审。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "export_test_cases",
            "description": "将会话中的测试用例导出为文件并返回下载链接。默认导出 markdown；用户明确要求时支持 excel/csv/word/xmind（思维导图）/freemind（.mm 导图），或 all（全部格式一次导出）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "format": {
                        "type": "string",
                        "enum": ["markdown", "excel", "csv", "word", "xmind", "freemind", "all"],
                        "description": "导出格式，默认 excel；all 为全部格式",
                    },
                },
            },
        },
    },
]
