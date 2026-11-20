from __future__ import annotations

import re
import textwrap
from typing import Dict, List, Optional, Tuple

from ..core.models import (
    TestCase,
    UIAnalysisResult,
    UIElement,
    UIElementType,
    CodeGenerationResult,
    ProjectContext,
)
from ..core.logging import get_logger
from ..llm.prompts import PromptManager

logger = get_logger("generators.code_generator")


def _sanitize_identifier(text: str) -> str:
    s = re.sub(r"[^\w一-鿿]+", "_", text.strip())
    s = re.sub(r"_+", "_", s).strip("_")
    if not s or s[0].isdigit():
        s = "element_" + s
    return s.lower()


def _escape_py_str(text: str) -> str:
    return text.replace("\\", "\\\\").replace("'", "\\'")


class AutomationCodeGenerator:

    def generate_code(
        self,
        ui_result: UIAnalysisResult,
        page_url: str = "https://example.com",
        page_name: str = "page",
        project_context: Optional[ProjectContext] = None,
    ) -> CodeGenerationResult:
        class_name = _sanitize_identifier(page_name).title().replace("_", "")
        if not class_name:
            class_name = "Page"
        test_class = "Test" + class_name

        lines: List[str] = []

        lines.append('"""')
        lines.append(f"自动生成的 Playwright 测试代码 - {page_name}")
        lines.append(f"目标页面: {page_url}")
        lines.append('"""')
        lines.append("")
        lines.append("import re")
        lines.append("from playwright.sync_api import Page, expect")
        lines.append("import pytest")
        lines.append("")
        lines.append("")

        # Page Object
        lines.append(f"class {class_name}Page:")
        lines.append(f'    """Page Object for {page_name}"""')
        lines.append("")
        lines.append("    def __init__(self, page: Page):")
        lines.append("        self.page = page")
        lines.append(f"        self.url = '{_escape_py_str(page_url)}'")
        lines.append("")

        locators = self._build_locators(ui_result)
        for attr_name, locator_code, element_text, elem_type in locators:
            lines.append(f"        self.{attr_name} = {locator_code}")

        lines.append("")
        lines.append("    def navigate(self):")
        lines.append("        self.page.goto(self.url)")
        lines.append("        self.page.wait_for_load_state('networkidle')")
        lines.append("")

        fill_fields = [
            (attr, txt) for attr, _, txt, et in locators
            if et in (UIElementType.INPUT_FIELD, UIElementType.DROPDOWN)
        ]
        button_fields = [
            (attr, txt) for attr, _, txt, et in locators
            if et == UIElementType.BUTTON
        ]

        if fill_fields:
            params = ", ".join(f"{attr}: str = ''" for attr, _ in fill_fields)
            lines.append(f"    def fill_form(self, {params}):")
            for attr, _ in fill_fields:
                lines.append(f"        if {attr}:")
                lines.append(f"            self.{attr}.fill({attr})")
            lines.append("")

        for attr, txt in button_fields:
            method = "click_" + attr
            lines.append(f"    def {method}(self):")
            lines.append(f"        self.{attr}.click()")
            lines.append("")

        # Test class
        lines.append("")
        lines.append(f"class {test_class}:")
        lines.append("")
        lines.append("    @pytest.fixture(autouse=True)")
        lines.append("    def setup(self, page: Page):")
        lines.append(f"        self.po = {class_name}Page(page)")
        lines.append("        self.po.navigate()")
        lines.append("")

        lines.append("    def test_page_loads(self, page: Page):")
        lines.append(f"        expect(page).to_have_url(re.compile(r'.*'))")
        lines.append("")

        for attr, txt in button_fields:
            safe_name = _sanitize_identifier(txt)
            lines.append(f"    def test_click_{safe_name}(self, page: Page):")
            lines.append(f"        self.po.{attr}.click()")
            lines.append("")

        if fill_fields:
            lines.append("    def test_fill_form(self, page: Page):")
            for attr, txt in fill_fields:
                lines.append(f"        self.po.{attr}.fill('测试数据')")
            lines.append("")

        for attr, txt in fill_fields:
            safe_name = _sanitize_identifier(txt)
            lines.append(f"    def test_{safe_name}_empty_validation(self, page: Page):")
            lines.append(f"        self.po.{attr}.fill('')")
            if button_fields:
                lines.append(f"        self.po.{button_fields[0][0]}.click()")
            lines.append("")

        code = "\n".join(lines)
        logger.info(
            "Generated template code: "
            + str(len(locators)) + " locators, "
            + str(len(button_fields)) + " buttons, "
            + str(len(fill_fields)) + " fields"
        )

        recommended_path = ""
        instructions: List[str] = []
        if project_context and project_context.detected_patterns:
            p = project_context.detected_patterns
            if "page_object_dir" in p:
                po_dir = p["page_object_dir"].split(",")[0].strip()
                recommended_path = f"{po_dir}/{page_name}_page.py"
            if "test_dir" in p:
                test_dir = p["test_dir"].split(",")[0].strip()
                instructions.append(f"将生成的 Page Object 类放入 {po_dir}/ 目录")
                instructions.append(f"将测试类单独提取到 {test_dir}/test_{page_name}.py")
            if "base_class" in p:
                instructions.append(f"建议继承项目基类 {p['base_class']}（模板模式未自动继承，请手动修改）")
            if "fixture_pattern" in p:
                instructions.append(f"项目已有 fixture: {p['fixture_pattern']}，可在测试中直接使用")

        return CodeGenerationResult(
            code=code,
            recommended_file_path=recommended_path,
            integration_instructions=instructions,
        )

    def generate_code_with_llm(
        self,
        ui_result: UIAnalysisResult,
        page_url: str,
        page_name: str,
        llm_client,
        project_context: Optional[ProjectContext] = None,
    ) -> CodeGenerationResult:
        pm = PromptManager()
        ui_info = pm.build_ui_elements_info(ui_result)

        locators_desc = self._describe_locators(ui_result)

        if project_context:
            from .project_analyzer import build_project_context_prompt
            project_info = build_project_context_prompt(project_context)
            system_prompt, user_prompt = pm.build_prompt(
                "generate_automation_code_with_project",
                page_url=page_url,
                page_name=page_name,
                ui_elements_info=ui_info,
                locators_description=locators_desc,
                project_context_info=project_info,
            )
        else:
            system_prompt, user_prompt = pm.build_prompt(
                "generate_automation_code",
                page_url=page_url,
                page_name=page_name,
                ui_elements_info=ui_info,
                locators_description=locators_desc,
            )

        raw = llm_client.generate(user_prompt, system_prompt=system_prompt)

        if project_context:
            result = self._parse_structured_response(raw)
        else:
            code = self._extract_code_block(raw)
            result = CodeGenerationResult(code=code)

        logger.info("Generated LLM code for page: " + page_name)
        return result

    def _build_locators(
        self, ui_result: UIAnalysisResult
    ) -> List[Tuple[str, str, str, UIElementType]]:
        locators: List[Tuple[str, str, str, UIElementType]] = []
        seen_names: set = set()

        for btn in ui_result.action_buttons:
            attr = _sanitize_identifier(btn.text) + "_btn"
            attr = self._unique_name(attr, seen_names)
            text = _escape_py_str(btn.text)
            locator = f"page.get_by_role('button', name='{text}')"
            locators.append((attr, locator, btn.text, UIElementType.BUTTON))

        for field, label in ui_result.form_fields:
            label_text = ""
            if label:
                label_text = label.text
            elif field.associated_label:
                label_text = field.associated_label
            else:
                label_text = field.text

            if not label_text.strip():
                continue

            attr = _sanitize_identifier(label_text) + "_input"
            attr = self._unique_name(attr, seen_names)
            escaped = _escape_py_str(label_text)

            if field.element_type == UIElementType.DROPDOWN:
                locator = f"page.get_by_label('{escaped}')"
                locators.append((attr, locator, label_text, UIElementType.DROPDOWN))
            else:
                locator = f"page.get_by_label('{escaped}')"
                locators.append((attr, locator, label_text, UIElementType.INPUT_FIELD))

        return locators

    def _unique_name(self, base: str, seen: set) -> str:
        name = base
        i = 2
        while name in seen:
            name = base + "_" + str(i)
            i += 1
        seen.add(name)
        return name

    def _describe_locators(self, ui_result: UIAnalysisResult) -> str:
        parts: List[str] = []

        if ui_result.action_buttons:
            parts.append("可操作按钮:")
            for b in ui_result.action_buttons[:15]:
                parts.append(f"  - 按钮 \"{b.text}\" (位置: x={b.bounding_box.x}, y={b.bounding_box.y})")

        if ui_result.form_fields:
            parts.append("表单字段:")
            for field, label in ui_result.form_fields[:15]:
                label_text = label.text if label else (field.associated_label or field.text)
                field_type = field.element_type.value
                parts.append(f"  - 字段 \"{label_text}\" (类型: {field_type})")

        if ui_result.full_text:
            parts.append("页面文本摘要:")
            parts.append("  " + ui_result.full_text[:300])

        return "\n".join(parts)

    def _extract_code_block(self, raw: str) -> str:
        pattern = r"```(?:python)?\s*\n(.*?)```"
        match = re.search(pattern, raw, re.DOTALL)
        if match:
            return match.group(1).strip()
        return raw.strip()

    def _parse_structured_response(self, raw: str) -> CodeGenerationResult:
        code = self._extract_code_block(raw)

        recommended_path = ""
        path_match = re.search(r"RECOMMENDED_PATH:\s*(.+)", raw)
        if path_match:
            recommended_path = path_match.group(1).strip()

        instructions: List[str] = []
        instr_match = re.search(
            r"INTEGRATION_INSTRUCTIONS:\s*\n((?:\d+\.\s*.+\n?)+)", raw
        )
        if instr_match:
            for line in instr_match.group(1).strip().splitlines():
                step = re.sub(r"^\d+\.\s*", "", line.strip())
                if step:
                    instructions.append(step)

        imports_to_add: List[str] = []
        imports_match = re.search(
            r"IMPORTS_TO_ADD:\s*\n((?:-\s*.+\n?)+)", raw
        )
        if imports_match:
            for line in imports_match.group(1).strip().splitlines():
                imp = re.sub(r"^-\s*", "", line.strip())
                if imp:
                    imports_to_add.append(imp)

        return CodeGenerationResult(
            code=code,
            recommended_file_path=recommended_path,
            integration_instructions=instructions,
            imports_to_add=imports_to_add,
        )


# ---------- 测试用例 → Playwright 脚本 ----------


def _format_cases_for_code(cases: List[TestCase], limit: Optional[int] = None) -> str:
    """将测试用例格式化为代码生成的输入描述。"""
    lines: List[str] = []
    for c in (cases if limit is None else cases[:limit]):
        lines.append(f"""
【{c.case_id}】{c.name}
- 模块: {c.module}
- 类型: {c.case_type} / 优先级: {c.priority}
- 验收目的: {c.acceptance_purpose}
- 预置条件: {c.preconditions}
- 操作步骤:
{textwrap.indent(c.steps or "（空）", "  ")}
- 预期结果:
{textwrap.indent(c.expected_result or "（空）", "  ")}
""")
    if limit is not None and len(cases) > limit:
        lines.append(f"\n（仅展示前 {limit} 条，共 {len(cases)} 条）")
    return "\n".join(lines)


def _method_name(case: TestCase, sequence: Optional[int] = None) -> str:
    cid = re.sub(r"[^0-9a-zA-Z_]", "_", case.case_id).lower().strip("_") or "case"
    method = f"test_{cid}"
    if sequence is not None:
        method += f"_case_{sequence}"
    return method


def _assign_method_names(cases: List[TestCase]) -> List[str]:
    """为每条用例生成唯一 pytest 方法名，避免重复用例ID互相覆盖。"""
    seen: Dict[str, int] = {}
    names: List[str] = []
    for index, case in enumerate(cases):
        base = _method_name(case)
        count = seen.get(base, 0) + 1
        seen[base] = count
        names.append(base if count == 1 else f"{base}_case_{count}")
    return names


def _case_template_body(case: TestCase) -> str:
    """把单条用例的步骤和预期结果转换为可编译的 Playwright 骨架。"""
    lines = [
        f"page.goto(BASE_URL)  # TODO: 跳转到 {_escape_py_str(case.module)} 对应页面",
    ]
    for step in (case.steps or "").splitlines():
        step = step.strip()
        if step:
            lines.append(f"# 步骤: {_escape_py_str(step)}")
            lines.append("# TODO: 将上述步骤转为页面操作，如 page.get_by_role('button', name='...').click()")
    for result in (case.expected_result or "").splitlines():
        result = result.strip()
        if result:
            lines.append(f"# 预期: {_escape_py_str(result)}")
            lines.append("# TODO: 转换为 expect 断言")
    return "\n".join(lines)


def _append_case_method(
    lines: List[str],
    case: TestCase,
    body: str,
    method_name: str,
    indent: int = 4,
) -> None:
    prefix = " " * indent
    body_indent = " " * (indent + 4)
    lines.append("")
    lines.append(f"{prefix}def {method_name}(self, page: Page):")
    lines.append(f'{body_indent}"""{case.name}（{case.case_type}/{case.priority}）')
    if case.acceptance_purpose:
        lines.append(f"{body_indent}验收目的: {case.acceptance_purpose}")
    lines.append(f"{body_indent}用例ID: {case.case_id}")
    lines.append(f'{body_indent}"""')
    lines.append(f"{body_indent}# 用例ID: {_escape_py_str(case.case_id)}")
    if case.preconditions and case.preconditions not in ("无", ""):
        precondition_lines = case.preconditions.splitlines() or [""]
        for index, precondition in enumerate(precondition_lines):
            label = "预置条件:" if index == 0 else ""
            content = _escape_py_str(precondition.strip())
            comment = f"{label} {content}".strip()
            lines.append(f"{body_indent}# {comment}".rstrip())
    lines.append(f"{body_indent}# 原始操作步骤:")
    for step in (case.steps or "（空）").splitlines():
        if step.strip():
            lines.append(f"{body_indent}# {_escape_py_str(step.strip())}")
    lines.append(f"{body_indent}# 原始预期结果:")
    for result in (case.expected_result or "（空）").splitlines():
        if result.strip():
            lines.append(f"{body_indent}# {_escape_py_str(result.strip())}")
    lines.append(_indent_code(body, indent + 4))


def _script_header(system_name: str, base_url: str, title: str, case_count: int) -> List[str]:
    return [
        '"""',
        f"{title} - {system_name}",
        f"基础URL: {base_url}",
        f"共 {case_count} 条用例",
        '"""',
        "",
        "import pytest",
        "from playwright.sync_api import Page, expect",
        "",
        f"BASE_URL = '{_escape_py_str(base_url)}'",
        "",
    ]


def _build_combined_script(
    cases_with_bodies: List[Tuple[TestCase, str, str]],
    base_url: str,
    system_name: str,
    title: str,
) -> str:
    cases_by_module: Dict[str, List[Tuple[TestCase, str, str]]] = {}
    for case, method_name, body in cases_with_bodies:
        cases_by_module.setdefault(case.module or "默认模块", []).append((case, method_name, body))

    lines = _script_header(system_name, base_url, title, len(cases_with_bodies))
    for module, module_cases in cases_by_module.items():
        class_name = "Test" + (_sanitize_identifier(module).title().replace("_", "") or "Module")
        lines.append("")
        lines.append(f"class {class_name}:")
        lines.append(f'    """{module} 模块自动化测试（{len(module_cases)} 条用例）"""')
        for case, method_name, body in module_cases:
            _append_case_method(lines, case, body, method_name)
    return "\n".join(lines).rstrip() + "\n"


def _case_methods(cases_with_bodies: List[Tuple[TestCase, str, str]]) -> List[Dict[str, str]]:
    return [
        {
            "case_id": case.case_id,
            "module": case.module or "默认模块",
            "name": case.name,
            "method_name": method_name,
        }
        for case, method_name, body in cases_with_bodies
    ]


def generate_code_from_cases_template(
    cases: List[TestCase],
    base_url: str = "https://example.com",
    system_name: str = "目标系统",
    max_cases: Optional[int] = None,
) -> CodeGenerationResult:
    """模板模式：不依赖 LLM，将用例步骤直接映射为可运行的 Playwright 脚本骨架。

    生成一个整体回归脚本；每条用例对应一个独立 pytest 方法，步骤按序转为 TODO 注释 + 占位调用。
    """
    selected = cases if not max_cases or max_cases <= 0 else cases[:max_cases]
    if not selected:
        raise ValueError("没有可转换的测试用例")

    method_names = _assign_method_names(selected)
    cases_with_bodies: List[Tuple[TestCase, str, str]] = [
        (case, method_names[index], _case_template_body(case))
        for index, case in enumerate(selected)
    ]
    code = _build_combined_script(
        cases_with_bodies,
        base_url=base_url,
        system_name=system_name,
        title="由测试用例自动生成的整体回归测试脚本",
    )
    try:
        compile(code, "<generated-template-code>", "exec")
    except SyntaxError as exc:
        raise ValueError(f"生成的整体回归脚本语法错误: {exc}") from exc
    module_count = len({case.module or "默认模块" for case in selected})
    logger.info(f"Template code generated from {len(selected)} cases ({module_count} modules)")
    return CodeGenerationResult(
        code=code,
        recommended_file_path="tests/test_generated_cases.py",
        case_methods=_case_methods(cases_with_bodies),
        integration_instructions=[
            "生成结果是一个整体回归脚本，每条用例对应一个独立测试方法",
            "运行方式：pytest test_automation.py，可一次回归全部用例",
            "脚本为骨架模式：步骤已按序转为 TODO 注释，需补全定位器与断言",
            "运行前置：pip install pytest-playwright && playwright install chromium",
        ],
    )


def _indent_code(code: str, spaces: int) -> str:
    prefix = " " * spaces
    return "\n".join(prefix + line if line.strip() else line for line in code.splitlines())


def _extract_method_body(raw: str) -> str:
    """从容错角度提取方法体：允许模型偶发带出 def 签名。"""
    body = AutomationCodeGenerator()._extract_code_block(raw)
    lines = [line for line in body.splitlines() if line.strip()]

    # 去掉偶发带出的装饰器
    while lines and lines[0].lstrip().startswith("@"):
        lines = lines[1:]

    if lines and re.match(r"^\s*def\s+\w+", lines[0]):
        signature_end = 0
        for idx, line in enumerate(lines):
            if line.rstrip().endswith(":"):
                signature_end = idx
                break
        else:
            return ""
        inner = "\n".join(lines[signature_end + 1:])
        return textwrap.dedent(inner).strip()

    return textwrap.dedent("\n".join(lines)).strip()


def _is_valid_method_body(body: str) -> bool:
    if not body.strip():
        return False
    # 真实方法会先生成 docstring，再拼接模型返回的方法体。
    # 加上这行可以准确识别“注释后突然多一层缩进”的坏输出。
    candidate = f'def _check(page):\n    """check"""\n{_indent_code(body, 4)}'
    try:
        compile(candidate, "<generated-method>", "exec")
        return True
    except SyntaxError:
        return False


def _case_fallback_body(case: TestCase) -> str:
    """单条用例生成失败时使用的骨架，保证整体文件仍然可编译。"""
    lines = [
        "# LLM 生成的方法体无效，已回退为用例骨架",
        f"page.goto(BASE_URL)  # TODO: 跳转到 {_escape_py_str(case.module)} 对应页面",
    ]
    for step in (case.steps or "").splitlines():
        step = step.strip()
        if step:
            lines.append(f"# 步骤: {_escape_py_str(step)}")
            lines.append("# TODO: 将上述步骤转为页面操作")
    for result in (case.expected_result or "").splitlines():
        result = result.strip()
        if result:
            lines.append(f"# 预期: {_escape_py_str(result)}")
            lines.append("# TODO: 转换为 expect 断言")
    return "\n".join(lines)


def generate_code_from_cases_llm(
    cases: List[TestCase],
    llm_client,
    base_url: str = "https://example.com",
    system_name: str = "目标系统",
    max_cases: Optional[int] = None,
) -> CodeGenerationResult:
    """LLM 模式：逐条用例生成方法体，并组装成一个整体回归脚本。"""
    if not cases:
        raise ValueError("没有可转换的测试用例")

    pm = PromptManager()
    selected = cases if not max_cases or max_cases <= 0 else cases[:max_cases]
    method_names = _assign_method_names(selected)

    # 逐条生成：每次只让模型专注于一个用例，避免批量转换导致细节丢失
    generated: List[Tuple[TestCase, str, str]] = []
    fallback_count = 0
    for index, case in enumerate(selected):
        system_prompt, user_prompt = pm.build_prompt(
            "generate_code_from_single_case",
            system_name=system_name,
            base_url=base_url,
            case_content=_format_cases_for_code([case]),
        )
        raw = llm_client.generate(user_prompt, system_prompt=system_prompt)
        body = _extract_method_body(raw)
        if not _is_valid_method_body(body):
            body = _case_fallback_body(case)
            fallback_count += 1
            logger.warning(f"用例 {case.case_id} 的 LLM 方法体无效，已回退为骨架")
        generated.append((case, method_names[index], body))

    # 统一组装为一个整体回归脚本；每条用例仍有独立方法，便于追溯和单独执行
    code = _build_combined_script(
        generated,
        base_url=base_url,
        system_name=system_name,
        title="由测试用例逐条生成的整体回归测试脚本",
    )
    try:
        compile(code, "<generated-llm-code>", "exec")
    except SyntaxError as exc:
        raise ValueError(f"生成的整体回归脚本语法错误: {exc}") from exc
    logger.info(
        f"LLM code generated case-by-case: {len(selected)} cases, "
        f"{fallback_count} fallbacks"
    )

    instructions = [
        "生成结果是一个整体回归脚本，每条用例对应一个独立测试方法",
        "运行方式：pytest test_automation.py，可一次回归全部用例",
        "每条用例单独请求 LLM 生成，方法内保留原始步骤和预期结果便于核对",
        "运行前置：pip install pytest-playwright && playwright install chromium",
        "定位器不确定处已标注 TODO，需按实际页面补充",
    ]
    if fallback_count:
        instructions.append(f"{fallback_count} 条用例生成结果无效，已回退为 TODO 骨架，请重点检查")

    return CodeGenerationResult(
        code=code,
        recommended_file_path="tests/test_generated_cases.py",
        case_methods=_case_methods(generated),
        integration_instructions=instructions,
    )
