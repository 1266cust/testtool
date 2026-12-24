from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from ..core.models import RequirementSection, UIAnalysisResult, VisionAnalysisResult


@dataclass
class PromptTemplate:
    """Prompt模板"""
    name: str
    system_prompt: str
    user_prompt_template: str
    expected_output_format: str = "json"


SYSTEM_PROMPT_TEST_POINT_ANALYSIS = """你是一名资深测试分析师，必须逐字阅读需求文档，再拆分可测试点。

硬性要求：
1. 只依据输入文档，不臆造页面、字段、权限或业务规则
2. 每个测试点必须给出 requirement_evidence，引用原文中支撑该测试点的关键句
3. 区分“文档明确写了”和“合理推断”，推断必须写进 dependencies 或 test_coverage_suggestions
4. 拆分粒度要可执行，不要把整段需求复制成一个测试点
5. 优先覆盖业务规则、数据约束、状态流转和异常路径
6. 若需求信息不足，不要编造，输出为空或明确标注缺口
7. 若当前章节内容类型为 process（流程/操作说明），必须把流程中的每个节点、分支条件、异常/回退路径转换为可验证的测试点，保留流程顺序
8. 若当前章节内容类型为 mixed，只提取其中明确可验证的行为，忽略背景说明和记录模板文字
9. 已有测试用例只作参考，不要把它当作新需求重复拆分

输出要求：
- 严格 JSON
- 每个测试点必须包含 point_name、category、dimensions、priority、related_requirement、requirement_evidence、business_rules、data_requirements、dependencies、test_coverage_suggestions"""


SYSTEM_PROMPT_DOCUMENT_UNDERSTANDING = """你是一名资深测试文档分析师，必须先通读并理解整份文档的语义和结构，再判断每个章节是什么内容、是否适合生成测试用例。

你需要识别以下内容类型：
1. requirement：明确的功能/业务需求（业务规则、字段约束、状态流转、权限等），可直接生成用例
2. process：流程描述、业务流程或操作说明（按顺序描述谁在什么条件下做什么），可测试，但需要把流程步骤和分支转换成可验证的测试点，不能照抄流程文字
3. existing_case：已有测试用例（包含用例编号/用例名称/前置条件/操作步骤/预期结果等具体内容），只作为参考和查漏补缺，不要当成新需求重复生成
4. test_record_template：测试记录模板/执行记录表/空模板（常见列：用例编号、测试步骤、预期结果、实际结果、执行结果、测试日期、测试人、备注；大量单元格留空或只有占位说明，没有具体业务规则），不适合直接生成用例，不要根据表头臆造业务
5. background：背景、说明、介绍、术语表、修订记录，不生成用例
6. mixed：一个章节里同时混杂以上多种内容，需要拆分判断

判断要点：
- 文档或章节标题不能作为唯一依据，必须结合内容判断；表格行以“ | ”分隔，要把它还原成表头和行内容来理解
- 已有用例和测试记录模板经常以表格形式出现，注意区分：已有用例有具体步骤和预期结果，记录模板是待填写的空表
- 流程描述不是普通背景，它包含可验证的行为，应标记为 process 且 testable=true
- testable 只有在内容包含可观察、可验证的行为或明确业务规则时才为 true

硬性要求：
1. 输入中的每个 [章节 N] 都必须在输出 sections 中给出对应项，index 必须与 [章节 N] 的 N 一致
2. 每个章节必须给出 role 和 testable
3. 不要把已有用例、测试记录模板或背景说明当成新需求
4. 输出必须严格 JSON
"""



SYSTEM_PROMPT_TEST_CASE_GENERATION = """你是一名资深软件测试工程师，必须基于需求原文生成可落地执行的测试用例。

硬性要求：
1. 先定位 requirement_evidence，再设计用例；每条用例都要能对应到这段原文
2. 不允许臆造页面元素、字段名、按钮名、权限、接口或业务规则
3. 文档未说明的信息，不要自行补成确定事实；可写“需求未说明，需补充确认”
4. 测试步骤必须具体到操作对象、输入数据和验证点，不能只写“执行操作”
5. 预期结果必须可观察、可验证，不能只写“功能正常”
6. 每条用例只测一个明确场景，避免大而全
7. 优先使用文档中的原始词，便于追溯
8. 不确定的信息要在 preconditions 或 expected_result 中显式说明，不要默默编造
9. 当前章节内容类型为 process 时，测试步骤必须按流程顺序覆盖每个节点、判断分支和异常/回退路径，预期结果对应流程的产出或状态变化

输出格式：严格 JSON。"""


SYSTEM_PROMPT_CASE_REVIEW = """你是一名资深测试评审专家，负责评估测试用例的质量。

评审维度：
1. 完整性：是否覆盖所有必要场景
2. 准确性：是否准确反映需求意图
3. 可执行性：步骤是否清晰可操作
4. 可验证性：预期结果是否可验证
5. 无冗余性：是否存在重复或无价值用例

输出格式：评审结果JSON，包含评分和改进建议"""


SYSTEM_PROMPT_CASE_FIX = """你是一名专业的测试用例修复专家，负责根据评审意见改进测试用例。

修复原则：
1. 保持用例的核心测试目的不变
2. 根据评审建议针对性地修改问题内容
3. 修改后的内容应具体、明确、可执行、可验证
4. 遵循测试用例编写规范

输出格式：严格遵循JSON格式输出，确保结构正确。"""


SYSTEM_PROMPT_AUTOMATION_CODE = """你是一名专业的自动化测试工程师，擅长使用 Playwright (Python) 编写高质量的 UI 自动化测试脚本。

编码原则：
1. 使用 Page Object 模式组织代码
2. 优先使用 get_by_role、get_by_label、get_by_text 等语义化定位器
3. 合理使用 expect 断言验证操作结果
4. 添加适当的等待策略（wait_for_load_state、wait_for_selector）
5. 生成的代码应可直接运行，基于 pytest-playwright

输出格式：直接输出 Python 代码，不要添加额外说明。代码用 ```python ... ``` 包裹。"""


SYSTEM_PROMPT_CASES_TO_CODE = """你是一名专业的自动化测试工程师，擅长将手工测试用例转化为可执行的 Playwright (Python) UI 自动化测试脚本。

转化原则：
1. 使用 Page Object 模式组织代码，操作步骤抽象为页面对象方法
2. 每条测试用例转化为一个独立的 pytest 测试方法，方法名含用例ID（如 test_tc_000001）
3. 用例的“预置条件”对应 setup/fixture，“操作步骤”对应方法调用序列，“预期结果”对应 expect 断言
4. 优先使用 get_by_role、get_by_label、get_by_text 等语义化定位器；无法确定定位时用注释标注 TODO
5. 测试数据从用例步骤中提取，无法提取时使用合理占位数据并注释说明
6. 异常/边界用例转化为对应的负向断言（如 expect 错误提示出现）
7. 代码基于 pytest-playwright，可直接运行

输出格式：直接输出 Python 代码，不要添加额外说明。代码用 ```python ... ``` 包裹。"""


CASES_TO_CODE_USER_TEMPLATE = """
请将以下测试用例转化为 Playwright (Python) 自动化测试脚本：

【目标系统】: {system_name}
【基础URL】: {base_url}

【测试用例】（共 {cases_count} 条）:
{cases_content}

请生成完整的测试代码，要求：
1. 每条用例一个测试方法，保留用例ID便于追溯
2. 相似模块的用例可合并到同一个测试类
3. 每个测试方法有清晰的 docstring（含用例名称与验收目的）
4. 断言需覆盖用例的预期结果
5. 无法自动化的步骤（如人工审核、第三方操作）用 pytest.mark.skip 标注并说明原因

直接输出 Python 代码：
```python
# 在这里生成代码
```
"""


SYSTEM_PROMPT_SINGLE_CASE_TO_CODE = """你是一名专业的自动化测试工程师，擅长将单条手工测试用例精细转化为 Playwright (Python) 测试方法体。

你只会收到一条测试用例，请专注把这一条用例转化成高质量、可追溯的自动化步骤：
1. 预置条件对应 setup/导航或数据准备，操作步骤按原顺序转为页面操作
2. 预期结果逐条转为 expect 断言，不要遗漏
3. 优先使用 get_by_role、get_by_label、get_by_text、get_by_placeholder 等语义化定位器
4. 无法确定定位或测试数据时，使用合理占位并添加 TODO 注释说明
5. 无法自动化的步骤（如人工审核、第三方操作）使用 pytest.skip 并说明原因
6. 只输出方法体内部的 Python 语句，不要输出方法签名、类定义、import、代码块标记或解释文字
7. 严禁生成与当前用例无关的页面、按钮、输入项或断言；不确定时保留原文并用 TODO 说明

方法体外层由调用方负责生成，你可直接使用 page、expect、pytest、BASE_URL。"""


SINGLE_CASE_TO_CODE_USER_TEMPLATE = """
请只为下面这一条测试用例生成 pytest 测试方法体：

【目标系统】: {system_name}
【基础URL】: {base_url}

【测试用例】:
{case_content}

输出要求：
1. 只输出方法体内部的 Python 语句
2. 不要输出 def、class、import、代码块标记或任何解释文字
3. 操作步骤按用例原始顺序执行
4. 预期结果必须转换为可验证的 expect 断言
5. 保留用例ID对应的业务语义，便于后续追溯
"""


SYSTEM_PROMPT_AUTOMATION_CODE_WITH_PROJECT = """你是一名专业的自动化测试工程师，擅长使用 Playwright (Python) 编写高质量的 UI 自动化测试脚本，并能将新代码无缝集成到已有项目中。

编码原则：
1. 使用 Page Object 模式组织代码
2. 优先使用 get_by_role、get_by_label、get_by_text 等语义化定位器
3. 合理使用 expect 断言验证操作结果
4. 添加适当的等待策略（wait_for_load_state、wait_for_selector）
5. 生成的代码应可直接运行，基于 pytest-playwright

项目集成原则：
1. 严格遵循项目现有的命名规范（类名、方法名、文件名）
2. 使用与项目一致的 import 风格（相对导入或绝对导入）
3. 如果项目有 Page Object 基类，必须继承该基类
4. 使用项目 conftest.py 中已定义的 fixture
5. 匹配项目现有的代码风格（注释语言、缩进、docstring 格式）
6. 将文件放置在项目已有的目录结构中

输出格式要求：
1. 先输出代码，用 ```python ... ``` 包裹
2. 然后输出 RECOMMENDED_PATH: <建议的文件路径，相对于项目根目录>
3. 然后输出集成步骤：
   INTEGRATION_INSTRUCTIONS:
   1. 步骤说明
   2. 步骤说明
4. 如果需要在已有文件中添加 import，输出：
   IMPORTS_TO_ADD:
    - <文件路径>: <import 语句>"""


SYSTEM_PROMPT_UI_INTERACTION = """你是一名专业的UI自动化测试工程师，擅长分析原型图/UI截图，识别页面元素并生成完整的UI交互操作序列。

分析原则：
1. 识别页面中所有可交互元素（按钮、输入框、下拉框、复选框、链接等）
2. 根据元素类型和位置关系，推断合理的操作顺序
3. 为每个操作步骤提供精确的 Playwright 定位策略
4. 填写类操作应提供合理的测试数据
5. 操作序列应覆盖典型用户操作流程

输出格式：严格遵循JSON格式，结构如下：
```json
{
  "steps": [
    {
      "step_number": 1,
      "action": "click/fill/select/hover/scroll/check",
      "target": "元素名称",
      "target_type": "button/input/dropdown/checkbox/link/tab",
      "locator_strategy": "get_by_role/get_by_label/get_by_text/get_by_placeholder/get_by_test_id",
      "locator_value": "定位值",
      "input_value": "输入值（仅fill/select时需要）",
      "description": "操作描述"
    }
  ]
}
```"""


class PromptManager:
    """Prompt模板管理器"""

    ANALYZE_TEST_POINTS = PromptTemplate(
        name="analyze_test_points",
        system_prompt=SYSTEM_PROMPT_TEST_POINT_ANALYSIS,
        user_prompt_template="""
请分析以下需求内容，拆分出测试点：

【需求模块】: {module_name}
【文档类型】: {document_type}
【当前章节内容类型】: {content_role}
【文档整体理解】: {document_summary}
【需求内容】:
{requirement_content}

【UI元素信息】(如有):
{ui_elements_info}

请输出JSON格式的测试点列表：
{{
  "test_points": [
    {{
      "point_name": "测试点名称",
      "category": "功能类型（如：新增/编辑/删除/查询/权限/数据导入等）",
      "dimensions": ["正常场景", "异常场景", "边界场景"],
      "priority": "P0/P1/P2",
      "related_requirement": "关联的需求描述",
      "requirement_evidence": "原文关键句，必须来自输入文档",
      "business_rules": ["文档明确的业务规则或约束"],
      "data_requirements": ["文档明确的数据格式、范围、必填项等"],
      "dependencies": ["依赖的前置条件或上下游模块"],
      "test_coverage_suggestions": ["建议覆盖的测试场景"]
    }}
  ],
  "module_analysis": {{
    "core_functions": ["核心功能列表"],
    "secondary_functions": ["辅助功能列表"],
    "risk_areas": ["风险关注点"]
  }}
}}
""",
        expected_output_format="json"
    )

    UNDERSTAND_DOCUMENT = PromptTemplate(
        name="understand_document",
        system_prompt=SYSTEM_PROMPT_DOCUMENT_UNDERSTANDING,
        user_prompt_template="""
请理解以下文档内容，判断整份文档的类型、每个章节的类型和可测试性。
输入中的每个章节以 [章节 N] 开头，N 就是 section.index。

【文档内容】:
{document_content}

请输出JSON：
{{
  "document_type": "requirement/process/existing_case/test_record_template/mixed/background",
  "document_summary": "整份文档的核心内容，用 1-3 句话概括",
  "sections": [
    {{
      "index": 1,
      "title": "章节标题",
      "role": "requirement/process/existing_case/test_record_template/background/mixed",
      "testable": true,
      "summary": "该章节的核心内容",
      "reason": "为什么这样判断（结合具体内容，而不是只看标题）"
    }}
  ],
  "non_requirements": ["不适合生成用例的内容及原因"],
  "ambiguities": ["文档中不清楚或需要确认的地方"]
}}

注意：
- 必须覆盖输入中的每一个 [章节 N]，不要遗漏
- 表格内容按“ | ”分隔，请按表头和行内容理解；空白的测试记录模板不要当成需求
- 流程说明要标为 process 且 testable=true
""",
        expected_output_format="json"
    )

    GENERATE_TEST_CASES = PromptTemplate(
        name="generate_test_cases",
        system_prompt=SYSTEM_PROMPT_TEST_CASE_GENERATION,
        user_prompt_template="""
请基于下面的需求证据生成测试用例：

【模块名称】: {module_name}
【文档类型】: {document_type}
【当前章节内容类型】: {content_role}
【测试点】: {test_point}
【测试维度】: {dimensions}
【需求原文证据】: {requirement_evidence}
【业务规则】: {business_rules}
【数据要求】: {data_requirements}
【依赖条件】: {dependencies}
【覆盖建议】: {test_coverage_suggestions}
【文档整体理解】: {document_summary}
【完整需求上下文】: {requirement_context}
{knowledge_context}
【系统配置】:
- 系统名称: {system_name}
- 管理员账号: {admin_user}
- 普通用户账号: {normal_user}

输出JSON格式：
{{
  "cases": [
    {{
      "case_name": "用例名称（测试点+具体场景）",
      "scene_name": "测试场景（如：正常操作、异常输入、边界值测试等）",
      "case_type": "用例类型（功能测试/异常测试/边界值测试/安全测试等）",
      "priority": "优先级（P0/P1/P2）",
      "acceptance_purpose": "验收目的",
      "requirement_evidence": "本条用例对应的原文关键句",
      "preconditions": [
        "前置条件1（根据具体功能定制）",
        "前置条件2"
      ],
      "steps": [
        "步骤1（写清操作对象和输入数据）",
        "步骤2"
      ],
      "expected_result": [
        "预期结果1（写清可验证检查点）",
        "预期结果2"
      ],
      "verify_points": ["校验点列表"]
    }}
  ]
}}

注意：
- 只能基于需求原文证据和完整需求上下文生成，不得引入文档外的页面或规则
- 每条用例必须能在 requirement_evidence 中追溯到依据
- preconditions 必须结合实际功能，不允许通用模板
- steps 必须可执行，写清操作对象、输入数据和检查点
- expected_result 必须可验证，不允许只写“功能正常”
- 每个测试点生成2-5条用例，覆盖不同维度
- 默认只生成功能测试/核心功能测试用例；除非需求或用户明确强调性能、安全、兼容性、异常、边界值等类型，否则不要生成其它类型
- 如果有知识库参考内容，只参考风格，不引入知识库中不适用于本需求的内容
- 若当前章节内容类型为 process，则按流程顺序覆盖每个步骤、判断分支和异常/回退路径，预期结果写清流程产出或状态变化
""",
        expected_output_format="json"
    )

    REVIEW_TEST_CASES = PromptTemplate(
        name="review_test_cases",
        system_prompt=SYSTEM_PROMPT_CASE_REVIEW,
        user_prompt_template="""
请评审以下测试用例：

【模块名称】: {module_name}
【需求背景】: {requirement_context}
【测试用例列表】:
{cases_content}

请输出评审结果JSON：
{{
  "overall_score": 85,
  "dimension_scores": {{
    "completeness": 90,
    "accuracy": 85,
    "executability": 80,
    "verifiability": 90,
    "non_redundancy": 80
  }},
  "issues": [
    {{
      "case_id": "TC-000001",
      "issue_type": "redundant_case",
      "description": "与TC-000003测试场景重复",
      "suggestion": "合并或删除其中一个",
      "severity": "medium"
    }}
  ],
  "missing_scenarios": [
    {{
      "scenario_name": "缺失场景名称",
      "priority": "P0/P1/P2",
      "suggestion": "应补充的测试点"
    }}
  ],
  "improvement_suggestions": [
    "建议增加XX场景的测试用例",
    "预置条件建议细化"
  ]
}}

issue_type可选值：redundant_case, missing_scenario, vague_step, unverifiable_result, incorrect_precondition
""",
        expected_output_format="json"
    )

    SUPPLEMENT_MISSING_SCENARIOS = PromptTemplate(
        name="supplement_missing_scenarios",
        system_prompt=SYSTEM_PROMPT_TEST_CASE_GENERATION,
        user_prompt_template="""
请根据评审结果补充缺失的测试场景：

【模块名称】: {module_name}
【现有用例】: {existing_cases_count}条
【缺失场景】:
{missing_scenarios}

【需求上下文】: {requirement_context}

请为缺失场景生成补充用例，输出JSON格式：
{{
  "supplement_cases": [
    {{
      "case_name": "用例名称",
      "scene_name": "测试场景",
      "case_type": "用例类型",
      "priority": "优先级（P0/P1/P2）",
      "acceptance_purpose": "验收目的",
      "preconditions": ["前置条件"],
      "steps": ["操作步骤"],
      "expected_result": ["预期结果"]
    }}
  ]
}}
""",
        expected_output_format="json"
    )

    FIX_VAGUE_STEP = PromptTemplate(
        name="fix_vague_step",
        system_prompt=SYSTEM_PROMPT_CASE_FIX,
        user_prompt_template="""
请根据评审意见修改以下测试用例的步骤描述，使其更具体、更可执行：

【用例ID】: {case_id}
【用例名称】: {case_name}
【模块名称】: {module_name}
【原测试步骤】:
{original_process}

【问题描述】: {description}
【修改建议】: {suggestion}

【需求上下文】: {requirement_context}

请输出修改后的测试步骤（JSON格式）：
{{
  "steps": [
    "步骤1：具体的操作描述",
    "步骤2：具体的操作描述"
  ],
  "modification_summary": "简要描述修改内容"
}}
""",
        expected_output_format="json"
    )

    FIX_UNVERIFIABLE_RESULT = PromptTemplate(
        name="fix_unverifiable_result",
        system_prompt=SYSTEM_PROMPT_CASE_FIX,
        user_prompt_template="""
请根据评审意见修改以下测试用例的预期结果，使其可验证、有明确的检查点：

【用例ID】: {case_id}
【用例名称】: {case_name}
【模块名称】: {module_name}
【原预期结果】:
{original_result}

【测试步骤】: {test_process}
【问题描述】: {description}
【修改建议】: {suggestion}

【需求上下文】: {requirement_context}

请输出修改后的预期结果（JSON格式）：
{{
  "expected_result": [
    "预期结果1：具体的验证点",
    "预期结果2：具体的验证点"
  ],
  "modification_summary": "简要描述修改内容"
}}
""",
        expected_output_format="json"
    )

    FIX_INCORRECT_PRECONDITION = PromptTemplate(
        name="fix_incorrect_precondition",
        system_prompt=SYSTEM_PROMPT_CASE_FIX,
        user_prompt_template="""
请根据评审意见修改以下测试用例的预置条件，使其正确、完整：

【用例ID】: {case_id}
【用例名称】: {case_name}
【模块名称】: {module_name}
【原预置条件】:
{original_preconditions}

【测试步骤】: {test_process}
【问题描述】: {description}
【修改建议】: {suggestion}

【需求上下文】: {requirement_context}

请输出修改后的预置条件（JSON格式）：
{{
  "preconditions": [
    "前置条件1：具体的环境或数据准备要求",
    "前置条件2：具体的账号或权限要求"
  ],
  "modification_summary": "简要描述修改内容"
}}
""",
        expected_output_format="json"
    )

    GENERATE_AUTOMATION_CODE = PromptTemplate(
        name="generate_automation_code",
        system_prompt=SYSTEM_PROMPT_AUTOMATION_CODE,
        user_prompt_template="""
请根据以下网页UI元素信息，生成 Playwright (Python) 自动化测试代码：

【页面名称】: {page_name}
【页面URL】: {page_url}

【UI元素信息】:
{ui_elements_info}

【元素定位详情】:
{locators_description}

请生成完整的测试代码，要求：
1. 使用 Page Object 模式，创建页面对象类
2. 使用 pytest-playwright 框架
3. 为每个可交互元素生成定位器属性
4. 为按钮生成点击测试方法
5. 为表单字段生成填写和验证测试方法
6. 包含页面导航方法
7. 添加合理的 expect 断言
8. 使用 get_by_role、get_by_label、get_by_text 等语义化定位器

直接输出 Python 代码：
```python
# 在这里生成代码
```
""",
        expected_output_format="text"
    )

    GENERATE_AUTOMATION_CODE_WITH_PROJECT = PromptTemplate(
        name="generate_automation_code_with_project",
        system_prompt=SYSTEM_PROMPT_AUTOMATION_CODE_WITH_PROJECT,
        user_prompt_template="""
请根据以下网页UI元素信息和现有项目结构，生成能直接集成到项目中的 Playwright (Python) 自动化测试代码：

【页面名称】: {page_name}
【页面URL】: {page_url}

【UI元素信息】:
{ui_elements_info}

【元素定位详情】:
{locators_description}

【现有项目结构】:
{project_context_info}

请生成能无缝集成到上述项目的测试代码，要求：
1. 遵循项目现有的命名规范和代码风格
2. 使用项目中已有的基类、fixture和工具函数
3. 导入路径与现有文件保持一致
4. 如果项目使用了特定的断言模式或等待策略，请沿用
5. 为每个可交互元素生成定位器属性
6. 为按钮生成点击测试方法
7. 为表单字段生成填写和验证测试方法
8. 添加合理的 expect 断言

输出格式：
```python
# 在这里生成代码
```

RECOMMENDED_PATH: <建议的文件路径，相对于项目根目录>

INTEGRATION_INSTRUCTIONS:
1. <集成步骤1>
2. <集成步骤2>

IMPORTS_TO_ADD:
- <需要在已有文件中添加的import语句，格式: 文件路径: import语句>
""",
        expected_output_format="text"
    )

    GENERATE_CODE_FROM_CASES = PromptTemplate(
        name="generate_code_from_cases",
        system_prompt=SYSTEM_PROMPT_CASES_TO_CODE,
        user_prompt_template=CASES_TO_CODE_USER_TEMPLATE,
        expected_output_format="text",
    )

    GENERATE_CODE_FROM_SINGLE_CASE = PromptTemplate(
        name="generate_code_from_single_case",
        system_prompt=SYSTEM_PROMPT_SINGLE_CASE_TO_CODE,
        user_prompt_template=SINGLE_CASE_TO_CODE_USER_TEMPLATE,
        expected_output_format="text",
    )

    GENERATE_VISION_INTERACTION = PromptTemplate(
        name="generate_vision_interaction",
        system_prompt=SYSTEM_PROMPT_UI_INTERACTION,
        user_prompt_template="""
请根据以下多模态大模型识别的UI元素信息，生成完整的UI交互操作序列：

【页面名称】: {page_name}
【页面URL】: {page_url}

【页面描述】: {page_description}
【页面类型】: {page_type}

【识别到的UI元素】:
{vision_elements_info}

【页面流转关系】:
{page_flows_info}

【用户补充描述】: {user_description}

请生成完整的交互操作序列，要求：
1. 覆盖页面的主要操作流程
2. 为填写类操作提供合理的测试数据
3. 为每个操作提供精确的 Playwright 定位策略
4. 考虑元素之间的依赖关系和操作顺序
5. 包含必要的断言验证步骤

输出格式：严格遵循JSON格式，结构如下：
```json
{{
  "steps": [
    {{
      "step_number": 1,
      "action": "click/fill/select/hover/scroll/check/uncheck/press_key/wait/assert",
      "target": "元素名称",
      "target_type": "button/input/dropdown/checkbox/radio/link/tab",
      "locator_strategy": "get_by_role/get_by_label/get_by_text/get_by_placeholder/get_by_test_id",
      "locator_value": "定位值",
      "input_value": "输入值（仅fill/select时需要）",
      "description": "操作描述"
    }}
  ]
}}
```
""",
        expected_output_format="json"
    )

    def get_template(self, name: str) -> PromptTemplate:
        """获取模板"""
        templates = {
            "understand_document": self.UNDERSTAND_DOCUMENT,
            "analyze_test_points": self.ANALYZE_TEST_POINTS,
            "generate_test_cases": self.GENERATE_TEST_CASES,
            "review_test_cases": self.REVIEW_TEST_CASES,
            "supplement_missing_scenarios": self.SUPPLEMENT_MISSING_SCENARIOS,
            "fix_vague_step": self.FIX_VAGUE_STEP,
            "fix_unverifiable_result": self.FIX_UNVERIFIABLE_RESULT,
            "fix_incorrect_precondition": self.FIX_INCORRECT_PRECONDITION,
            "generate_automation_code": self.GENERATE_AUTOMATION_CODE,
            "generate_automation_code_with_project": self.GENERATE_AUTOMATION_CODE_WITH_PROJECT,
            "generate_code_from_cases": self.GENERATE_CODE_FROM_CASES,
            "generate_code_from_single_case": self.GENERATE_CODE_FROM_SINGLE_CASE,
            "generate_vision_interaction": self.GENERATE_VISION_INTERACTION,
        }
        return templates[name]

    def build_prompt(
        self,
        template_name: str,
        **kwargs
    ) -> tuple[str, str]:
        """构建完整Prompt"""
        template = self.get_template(template_name)

        defaults = {
            "ui_elements_info": "无UI元素信息",
            "system_name": "目标系统",
            "admin_user": "admin",
            "normal_user": "user",
            "requirement_context": "",
            "document_summary": "",
            "document_type": "mixed",
            "content_role": "mixed",
            "requirement_evidence": "",
            "business_rules": "",
            "data_requirements": "",
            "dependencies": "",
            "test_coverage_suggestions": "",
            "cases_content": "",
            "existing_cases_count": 0,
            "missing_scenarios": "",
            "knowledge_context": "",
            "case_id": "",
            "case_name": "",
            "module_name": "",
            "original_process": "",
            "original_result": "",
            "original_preconditions": "",
            "test_process": "",
            "description": "",
            "suggestion": "",
            "page_url": "https://example.com",
            "page_name": "page",
            "system_name": "目标系统",
            "base_url": "https://example.com",
            "cases_count": 0,
            "locators_description": "",
            "project_context_info": "",
            "page_description": "",
            "page_type": "",
            "vision_elements_info": "",
            "page_flows_info": "",
            "user_description": "",
        }

        full_kwargs = {**defaults, **kwargs}
        user_prompt = template.user_prompt_template.format(**full_kwargs)

        return template.system_prompt, user_prompt

    def build_ui_elements_info(
        self,
        ui_result: Optional[UIAnalysisResult]
    ) -> str:
        """构建UI元素信息描述"""
        if not ui_result:
            return "无UI元素信息"

        info_parts = []

        if ui_result.action_buttons:
            buttons = [f"按钮[{b.text}]" for b in ui_result.action_buttons[:10]]
            info_parts.append(f"操作按钮: {', '.join(buttons)}")

        if ui_result.form_fields:
            fields = []
            for field, label in ui_result.form_fields[:10]:
                label_text = label.text if label else field.associated_label or "未知"
                fields.append(f"字段[{label_text}]")
            info_parts.append(f"表单字段: {', '.join(fields)}")

        if ui_result.full_text:
            text_preview = ui_result.full_text[:200]
            info_parts.append(f"界面文本摘要: {text_preview}")

        return "\n".join(info_parts) if info_parts else "无UI元素信息"

    def build_vision_elements_info(
        self,
        vision_result: Optional[VisionAnalysisResult]
    ) -> str:
        """构建多模态大模型识别的UI元素信息描述"""
        if not vision_result or not vision_result.elements:
            return "无多模态识别结果"

        info_parts = []

        if vision_result.page_description:
            info_parts.append(f"页面描述: {vision_result.page_description}")

        if vision_result.page_type:
            info_parts.append(f"页面类型: {vision_result.page_type}")

        interactive = [e for e in vision_result.elements if e.is_interactive]
        if interactive:
            parts = []
            for elem in interactive[:20]:
                desc = f"  - {elem.element_type}[{elem.text}]"
                if elem.suggested_action:
                    desc += f" -> {elem.suggested_action}"
                if elem.locator_strategy and elem.locator_value:
                    desc += f" ({elem.locator_strategy}: {elem.locator_value})"
                parts.append(desc)
            info_parts.append("可交互元素:\n" + "\n".join(parts))

        non_interactive = [e for e in vision_result.elements if not e.is_interactive]
        if non_interactive:
            parts = []
            for elem in non_interactive[:10]:
                parts.append(f"  - {elem.element_type}[{elem.text}]: {elem.description}")
            info_parts.append("其他元素:\n" + "\n".join(parts))

        return "\n".join(info_parts) if info_parts else "无多模态识别结果"

    def build_page_flows_info(
        self,
        vision_result: Optional[VisionAnalysisResult]
    ) -> str:
        """构建页面流转关系描述"""
        if not vision_result or not vision_result.page_flows:
            return "无页面流转信息"

        parts = []
        for flow in vision_result.page_flows:
            desc = f"  {flow.from_page} -> {flow.to_page}"
            desc += f" (触发: {flow.trigger_element} / {flow.trigger_action})"
            if flow.condition:
                desc += f" [条件: {flow.condition}]"
            parts.append(desc)

        return "\n".join(parts)
