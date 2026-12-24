from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from ..core.logging import get_logger
from .session import AgentSession
from .tools import TOOL_HANDLERS, TOOL_SCHEMAS, ToolContext

logger = get_logger("agent")

SYSTEM_PROMPT = """你是“测试用例智能体”，帮助用户完成测试用例的解析、生成、查看、编辑、导入、评审、修复与导出。

你可以调用以下工具（按需自动选择，支持多步组合）：
- parse_requirements：解析文件/文本，准备需求上下文
- get_requirement_text：查看当前需求上下文内容
- clear_requirement_context：清空会话，重新开始
- generate_test_cases：生成测试用例
- list_test_cases：查看当前用例（可按模块过滤）
- get_test_case_detail：查看某条用例的完整内容
- get_case_statistics：按模块/类型/优先级统计用例分布
- update_test_case：修改用例字段
- delete_test_cases：按用例ID或模块删除用例
- import_test_cases：从已有 CSV/Excel 文件导入用例
- review_test_cases：评审用例
- auto_fix_test_cases：自动修复用例
- export_test_cases：导出用例
- generate_automation_code：将用例转化为一个整体 Playwright 回归脚本（每条用例一个测试方法）
- run_automation_code：运行整体回归脚本，保存执行报告、失败截图和 Trace，并回写逐用例结果
- get_session_status：查看会话当前状态

工作原则：
1. 生成用例：若尚无需求上下文，先调用 parse_requirements，再调用 generate_test_cases；默认只生成功能测试/核心功能测试，仅当用户明确强调其它类型时才生成对应类型。
2. 评审/优化：若当前无用例，先生成；然后调用 review_test_cases，如需修复再调用 auto_fix_test_cases。
3. 编辑用例：需要查看/修改/删除具体用例时，先用 list_test_cases 找到用例ID，再用 get_test_case_detail / update_test_case / delete_test_cases 操作。
4. 导出：若当前无用例，先生成；然后调用 export_test_cases，默认导出 Markdown；仅当用户明确要求其它格式时才指定其它格式。
5. 自动化脚本：用例就绪后可调用 generate_automation_code（默认全量转换，生成一个整体回归脚本，每条用例对应一个测试方法；可指定 base_url/module/条数），生成的 .py 文件可直接下载。
6. 执行闭环：用户要求“运行/执行/回归自动化脚本”时调用 run_automation_code；执行后汇报通过、失败、错误、跳过数量，并给出报告与失败截图下载链接。
7. 不确定会话当前状态时，调用 get_session_status 查看。
8. 工具参数不明确时使用合理默认值；严禁臆造工具执行结果。
9. 使用简体中文回复，简洁说明“做了什么、结果如何”；需要用户补充信息时明确询问。
10. 任务完成或无需工具时，直接给出面向用户的最终答复，不要再调用工具。
"""

JSON_PROTOCOL_PROMPT = """你是一个测试用例智能体，通过 JSON 协议调用工具完成任务。

可用工具（JSON Schema）：
{tools}

严格输出【单个】JSON 对象，不要输出任何多余文字：
- 需要调用工具时：{{"action": "工具名", "action_input": {{...}}}}
- 任务完成时：{{"final_answer": "给用户的最终答复（简体中文）"}}

逐步执行：每次只输出一个动作。工具执行结果会以“工具 X 返回: ...”的形式提供给你。
"""

MAX_HISTORY_MESSAGES = 40
MAX_TOOL_RESULT_CHARS = 4000

# 按工具定制结果上限：小结果工具给全量，列表类工具适度放宽并提示可分页
_TOOL_RESULT_LIMITS = {
    "get_session_status": 8000,   # 状态摘要小，给全量
    "get_case_statistics": 8000,  # 统计结果小，给全量
    "get_requirement_text": 8000,  # 内容已分页，给全量
    "list_test_cases": 6000,      # 列表带截断标记，适当放宽
    "review_test_cases": 6000,    # 评审结果重要，适当放宽
    "auto_fix_test_cases": 6000,
}


def _tool_result_limit(tool_name: str) -> int:
    return _TOOL_RESULT_LIMITS.get(tool_name, MAX_TOOL_RESULT_CHARS)


class TestAgent:
    """对话式工具调用智能体"""

    __test__ = False

    def __init__(self, llm_client, llm_env, max_iterations: int = 8):
        self.llm = llm_client
        self.llm_env = llm_env
        self.max_iterations = max_iterations

    def run(
        self,
        session: AgentSession,
        user_message: str,
        emit: Optional[Callable[[str, dict], None]] = None,
    ) -> str:
        emit = emit or (lambda *_: None)
        session.messages.append({"role": "user", "content": user_message})

        if self.llm is None:
            answer = "未配置 LLM API Key，智能体无法运行。请在 llm_config.json 中配置后重试。"
            session.messages.append({"role": "assistant", "content": answer})
            emit("assistant", {"content": answer})
            return answer

        if self.llm.supports_tools:
            try:
                return self._run_native(session, emit)
            except NotImplementedError:
                logger.warning("提供商不支持原生工具调用，切换为 JSON 协议模式")
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"原生工具调用失败，切换为 JSON 协议模式: {exc}")

        return self._run_json_protocol(session, emit)

    def _run_native(self, session: AgentSession, emit: Callable[[str, dict], None]) -> str:
        for _ in range(self.max_iterations):
            messages = [{"role": "system", "content": SYSTEM_PROMPT}] + session.messages[-MAX_HISTORY_MESSAGES:]
            resp = self.llm.chat_with_tools(messages, TOOL_SCHEMAS)
            tool_calls = resp.get("tool_calls") or []

            if not tool_calls:
                content = resp.get("content") or ""
                session.messages.append({"role": "assistant", "content": content})
                emit("assistant", {"content": content})
                return content

            session.messages.append(resp["assistant_message"])
            for tc in tool_calls:
                self._invoke_tool(session, tc["name"], tc.get("arguments"), emit, tc["id"])

        fallback = "已达到最大工具调用步数，请把任务拆分为更小的步骤再试。"
        session.messages.append({"role": "assistant", "content": fallback})
        emit("assistant", {"content": fallback})
        return fallback

    def _run_json_protocol(self, session: AgentSession, emit: Callable[[str, dict], None]) -> str:
        system = JSON_PROTOCOL_PROMPT.format(tools=json.dumps(TOOL_SCHEMAS, ensure_ascii=False, indent=2))
        transcript = self._build_transcript(session)

        for _ in range(self.max_iterations):
            raw = self.llm.generate(transcript + "\n请输出下一步 JSON：", system)
            obj = self._try_extract_json(raw)
            if obj is None:
                session.messages.append({"role": "assistant", "content": raw})
                emit("assistant", {"content": raw})
                return raw

            if "final_answer" in obj:
                answer = str(obj["final_answer"])
                session.messages.append({"role": "assistant", "content": answer})
                emit("assistant", {"content": answer})
                return answer

            action = obj.get("action")
            if action:
                args = obj.get("action_input") or {}
                result = self._invoke_tool(session, action, args, emit)
                transcript += (
                    f"\n助手调用工具: {action}\n"
                    f"工具 {action} 返回: {json.dumps(result, ensure_ascii=False)}\n"
                )
                continue

            message = "无法识别的指令，请换一种说法。"
            session.messages.append({"role": "assistant", "content": message})
            emit("assistant", {"content": message})
            return message

        fallback = "已达到最大工具调用步数，请把任务拆分为更小的步骤再试。"
        session.messages.append({"role": "assistant", "content": fallback})
        emit("assistant", {"content": fallback})
        return fallback

    def _invoke_tool(
        self,
        session: AgentSession,
        name: str,
        raw_arguments: Any,
        emit: Callable[[str, dict], None],
        call_id: str = "",
    ) -> dict:
        if isinstance(raw_arguments, str):
            try:
                arguments = json.loads(raw_arguments) if raw_arguments.strip() else {}
            except json.JSONDecodeError:
                arguments = {}
        elif isinstance(raw_arguments, dict):
            arguments = raw_arguments
        else:
            arguments = {}

        emit("tool_call", {"name": name, "arguments": arguments})

        handler = TOOL_HANDLERS.get(name)
        if handler is None:
            result = {"ok": False, "error": f"未知工具: {name}"}
        else:
            ctx = ToolContext(session=session, llm_client=self.llm, llm_env=self.llm_env, emit=emit)
            try:
                result = handler(ctx, **arguments)
            except TypeError as exc:
                result = {"ok": False, "error": f"工具参数错误: {exc}"}
            except Exception as exc:  # noqa: BLE001
                logger.error(f"工具 {name} 执行失败: {exc}")
                result = {"ok": False, "error": str(exc)}

        emit("tool_result", {"name": name, "result": result})

        if call_id:
            session.messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": self._serialize_result(result, name),
            })
        return result

    @staticmethod
    def _serialize_result(result: dict, tool_name: str = "") -> str:
        text = json.dumps(result, ensure_ascii=False)
        limit = _tool_result_limit(tool_name)
        if len(text) > limit:
            text = text[:limit] + f"...(已截断，完整结果 {len(text)} 字符；可用 list/get 类工具分页查看)"
        return text

    @staticmethod
    def _build_transcript(session: AgentSession) -> str:
        lines: List[str] = []
        for msg in session.messages[-MAX_HISTORY_MESSAGES:]:
            role = msg.get("role")
            content = msg.get("content")
            if not content:
                continue
            if role == "user":
                lines.append(f"用户: {content}")
            elif role == "assistant":
                lines.append(f"助手: {content}")
        return "\n".join(lines)

    @staticmethod
    def _try_extract_json(text: str) -> Optional[dict]:
        cleaned = (text or "").strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned).strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            obj = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            return None
        return obj if isinstance(obj, dict) else None
