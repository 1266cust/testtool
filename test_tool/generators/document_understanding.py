from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..core.logging import get_logger
from ..core.models import RequirementSection
from ..llm.prompts import PromptManager

logger = get_logger("generators.document_understanding")

ROLE_REQUIREMENT = "requirement"
ROLE_PROCESS = "process"
ROLE_EXISTING_CASE = "existing_case"
ROLE_TEST_RECORD_TEMPLATE = "test_record_template"
ROLE_BACKGROUND = "background"
ROLE_MIXED = "mixed"

USABLE_ROLES = {ROLE_REQUIREMENT, ROLE_PROCESS, ROLE_MIXED}
NON_TESTABLE_ROLES = {ROLE_EXISTING_CASE, ROLE_TEST_RECORD_TEMPLATE, ROLE_BACKGROUND}

DEFAULT_MAX_CHARS = 12000

_ROLE_ALIASES = {
    "requirement": ROLE_REQUIREMENT,
    "requirements": ROLE_REQUIREMENT,
    "需求": ROLE_REQUIREMENT,
    "需求说明": ROLE_REQUIREMENT,
    "功能需求": ROLE_REQUIREMENT,
    "process": ROLE_PROCESS,
    "process_description": ROLE_PROCESS,
    "workflow": ROLE_PROCESS,
    "流程": ROLE_PROCESS,
    "流程描述": ROLE_PROCESS,
    "操作流程": ROLE_PROCESS,
    "操作说明": ROLE_PROCESS,
    "existing_case": ROLE_EXISTING_CASE,
    "existing_cases": ROLE_EXISTING_CASE,
    "existing_test_case": ROLE_EXISTING_CASE,
    "existing_test_cases": ROLE_EXISTING_CASE,
    "testcase": ROLE_EXISTING_CASE,
    "test_case": ROLE_EXISTING_CASE,
    "已有用例": ROLE_EXISTING_CASE,
    "已有测试用例": ROLE_EXISTING_CASE,
    "测试用例": ROLE_EXISTING_CASE,
    "用例": ROLE_EXISTING_CASE,
    "test_record_template": ROLE_TEST_RECORD_TEMPLATE,
    "record_template": ROLE_TEST_RECORD_TEMPLATE,
    "test_template": ROLE_TEST_RECORD_TEMPLATE,
    "template": ROLE_TEST_RECORD_TEMPLATE,
    "测试记录模板": ROLE_TEST_RECORD_TEMPLATE,
    "测试记录表": ROLE_TEST_RECORD_TEMPLATE,
    "记录模板": ROLE_TEST_RECORD_TEMPLATE,
    "测试模板": ROLE_TEST_RECORD_TEMPLATE,
    "background": ROLE_BACKGROUND,
    "background_info": ROLE_BACKGROUND,
    "背景": ROLE_BACKGROUND,
    "背景说明": ROLE_BACKGROUND,
    "说明": ROLE_BACKGROUND,
    "mixed": ROLE_MIXED,
    "混合": ROLE_MIXED,
}


def _normalize_title(title: str) -> str:
    cleaned = (title or "").strip().lower()
    for ch in " \t\r\n#*:：、.。()（）[]【】-—_":
        cleaned = cleaned.replace(ch, "")
    return cleaned


def normalize_role(raw: Any) -> str:
    text = str(raw or "").strip()
    key = text.lower()
    if key in _ROLE_ALIASES:
        return _ROLE_ALIASES[key]
    compact = _normalize_title(text)
    for alias, role in _ROLE_ALIASES.items():
        if _normalize_title(alias) == compact:
            return role
    if any(token in text for token in ("记录模板", "记录表", "template")):
        return ROLE_TEST_RECORD_TEMPLATE
    if any(token in text for token in ("已有用例", "测试用例", "existing", "test case", "testcase")):
        return ROLE_EXISTING_CASE
    if any(token in text for token in ("流程", "process", "workflow")):
        return ROLE_PROCESS
    if any(token in text for token in ("背景", "background")):
        return ROLE_BACKGROUND
    if any(token in text for token in ("需求", "requirement")):
        return ROLE_REQUIREMENT
    return ROLE_MIXED


def _parse_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "是", "可测试", "testable"}:
        return True
    if text in {"false", "0", "no", "n", "否", "不可测试", "non-testable", "untestable"}:
        return False
    return default


@dataclass
class SectionUnderstanding:
    index: int
    title: str
    role: str = ROLE_MIXED
    testable: bool = True
    summary: str = ""
    reason: str = ""


@dataclass
class DocumentUnderstanding:
    document_type: str = ROLE_MIXED
    summary: str = ""
    sections: Dict[int, SectionUnderstanding] = field(default_factory=dict)
    non_requirements: List[str] = field(default_factory=list)
    ambiguities: List[str] = field(default_factory=list)
    llm_used: bool = False
    _chunk_types: List[str] = field(default_factory=list, repr=False)

    def role_for(self, index: int, section: Optional[RequirementSection] = None) -> str:
        info = self.sections.get(index)
        if info is not None:
            return info.role
        if self.document_type in NON_TESTABLE_ROLES:
            return self.document_type
        return ROLE_MIXED

    def is_usable(self, index: int, section: Optional[RequirementSection] = None) -> bool:
        info = self.sections.get(index)
        if info is not None:
            return info.role in USABLE_ROLES and info.testable
        if self.document_type in NON_TESTABLE_ROLES:
            return False
        return True

    def prompt_context(self) -> str:
        lines = [
            f"文档类型: {self.document_type}",
            f"文档摘要: {self.summary or '文档内容较复杂，未生成明确摘要。'}",
        ]
        skipped = [
            f"{info.title}（{info.role}）"
            for info in self.sections.values()
            if info.role not in USABLE_ROLES or not info.testable
        ]
        if skipped:
            lines.append("已识别但不会作为新需求生成用例的章节: " + "、".join(skipped))
        if self.non_requirements:
            lines.append("非需求内容: " + "；".join(self.non_requirements[:5]))
        if self.ambiguities:
            lines.append("待确认信息: " + "；".join(self.ambiguities[:5]))
        return "\n".join(lines)


@dataclass
class _Chunk:
    text: str
    section_indices: List[int]


def _split_text(text: str, limit: int) -> List[str]:
    if len(text) <= limit:
        return [text] if text else [""]
    pieces: List[str] = []
    current: List[str] = []
    current_len = 0
    for line in text.splitlines():
        if current and current_len + len(line) + 1 > limit:
            pieces.append("\n".join(current))
            current = []
            current_len = 0
        while len(line) > limit:
            if current:
                pieces.append("\n".join(current))
                current = []
                current_len = 0
            pieces.append(line[:limit])
            line = line[limit:]
        current.append(line)
        current_len += len(line) + 1
    if current:
        pieces.append("\n".join(current))
    return pieces or [""]


def _build_chunks(sections: List[RequirementSection], max_chars: int) -> List[_Chunk]:
    chunks: List[_Chunk] = []
    current_text = ""
    current_indices: List[int] = []

    def flush():
        nonlocal current_text, current_indices
        if current_text.strip():
            chunks.append(_Chunk(text=current_text.strip(), section_indices=list(current_indices)))
        current_text = ""
        current_indices = []

    for idx, section in enumerate(sections):
        header = f"[章节 {idx + 1}] {section.title}"
        body = "\n".join(section.content).strip()
        piece_limit = max(1000, max_chars - len(header) - 4)
        pieces = _split_text(body, piece_limit)
        for piece_no, piece in enumerate(pieces, start=1):
            suffix = f"（第{piece_no}/{len(pieces)}段）" if len(pieces) > 1 else ""
            block = f"{header}{suffix}\n{piece}".strip()
            if current_text and len(current_text) + len(block) + 2 > max_chars:
                flush()
            if len(block) > max_chars:
                block = block[:max_chars]
            if current_text:
                current_text += "\n\n" + block
            else:
                current_text = block
            if idx not in current_indices:
                current_indices.append(idx)
    flush()
    return chunks or [_Chunk(text="", section_indices=[])]


def _collect_unique(target: List[str], values: Any) -> None:
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        return
    for value in values:
        text = str(value).strip()
        if text and text not in target:
            target.append(text)


def _merge_chunk_result(
    understanding: DocumentUnderstanding,
    result: Dict[str, Any],
    chunk: _Chunk,
    sections: List[RequirementSection],
) -> None:
    raw_type = str(result.get("document_type", "")).strip()
    doc_type = normalize_role(raw_type)
    if not understanding.sections and not understanding._chunk_types:
        understanding.document_type = doc_type
    understanding._chunk_types.append(doc_type)

    block_summary = str(result.get("document_summary", "")).strip()
    if block_summary and block_summary not in understanding.summary:
        understanding.summary = (understanding.summary + " " + block_summary).strip()

    _collect_unique(understanding.non_requirements, result.get("non_requirements", []))
    _collect_unique(understanding.ambiguities, result.get("ambiguities", []))

    title_map = {}
    for idx in chunk.section_indices:
        if 0 <= idx < len(sections):
            title_map[_normalize_title(sections[idx].title)] = idx

    raw_sections = result.get("sections", [])
    if not isinstance(raw_sections, list):
        return

    for raw in raw_sections:
        if not isinstance(raw, dict):
            continue
        idx: Optional[int] = None
        raw_index = raw.get("index")
        try:
            parsed = int(raw_index)
            if 1 <= parsed <= len(sections):
                idx = parsed - 1
        except (TypeError, ValueError):
            idx = None
        if idx is None:
            title_key = _normalize_title(str(raw.get("title", "")))
            idx = title_map.get(title_key)
        if idx is None:
            continue

        role = normalize_role(raw.get("role", ""))
        default_testable = role in USABLE_ROLES
        testable = _parse_bool(raw.get("testable"), default_testable)
        block_summary = str(raw.get("summary", "")).strip()
        reason = str(raw.get("reason", "")).strip()

        existing = understanding.sections.get(idx)
        if existing is None:
            understanding.sections[idx] = SectionUnderstanding(
                index=idx,
                title=sections[idx].title,
                role=role,
                testable=testable,
                summary=block_summary,
                reason=reason,
            )
        else:
            if existing.role != role:
                existing.role = ROLE_MIXED
                existing.testable = True
            else:
                existing.testable = existing.testable or testable
            if block_summary and block_summary not in existing.summary:
                existing.summary = (existing.summary + " " + block_summary).strip()
            if reason and reason not in existing.reason:
                existing.reason = (existing.reason + " " + reason).strip()


def understand_document(
    llm_client: Any,
    sections: List[RequirementSection],
    prompt_manager: Optional[PromptManager] = None,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> Tuple[DocumentUnderstanding, List[RequirementSection]]:
    """先通读并理解整份文档，返回文档理解结果与可生成用例的章节。"""
    if not sections:
        return DocumentUnderstanding(), []

    prompt_manager = prompt_manager or PromptManager()
    understanding = DocumentUnderstanding()
    chunks = _build_chunks(sections, max_chars)
    succeeded = 0

    for chunk in chunks:
        system_prompt, user_prompt = prompt_manager.build_prompt(
            "understand_document",
            document_content=chunk.text,
        )
        try:
            result = llm_client.generate_json(user_prompt, system_prompt)
            if not isinstance(result, dict):
                raise ValueError("document understanding result is not JSON object")
            succeeded += 1
            _merge_chunk_result(understanding, result, chunk, sections)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Document understanding chunk failed: {exc}")

    if succeeded == 0:
        logger.warning("Document understanding failed, fallback to all sections")
        fallback = DocumentUnderstanding(
            document_type=ROLE_MIXED,
            summary="文档理解失败，按原章节内容处理。",
            llm_used=False,
        )
        return fallback, list(sections)

    chunk_types = [t for t in understanding._chunk_types if t]
    if chunk_types and len(set(chunk_types)) == 1:
        understanding.document_type = chunk_types[0]
    elif chunk_types:
        understanding.document_type = ROLE_MIXED
    understanding.llm_used = True

    # LLM 未提到某个章节时：文档整体是模板/已有用例/背景时保守跳过，否则按混合内容保留
    for idx, section in enumerate(sections):
        if idx in understanding.sections:
            continue
        if understanding.document_type in NON_TESTABLE_ROLES:
            role = understanding.document_type
            testable = False
        else:
            role = ROLE_MIXED
            testable = True
        understanding.sections[idx] = SectionUnderstanding(
            index=idx,
            title=section.title,
            role=role,
            testable=testable,
        )

    usable = [
        section
        for idx, section in enumerate(sections)
        if understanding.is_usable(idx, section)
    ]
    skipped = len(sections) - len(usable)
    logger.info(
        f"Document understood as {understanding.document_type}; "
        f"{len(usable)}/{len(sections)} sections usable"
        + (f", {skipped} skipped" if skipped else "")
    )
    return understanding, usable
