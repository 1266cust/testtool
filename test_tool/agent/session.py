from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.logging import get_logger
from ..core.models import (
    MissingScenario,
    ModifiedCaseRecord,
    ReviewIssue,
    ReviewResult,
    TestCase,
)

logger = get_logger("agent.session")

STATE_FILE_NAME = "session_state.json"

# dataclass 类型注册表（用于反序列化）
_NESTED_TYPES = {
    "ReviewIssue": ReviewIssue,
    "MissingScenario": MissingScenario,
    "TestCase": TestCase,
    "ReviewResult": ReviewResult,
    "ModifiedCaseRecord": ModifiedCaseRecord,
}


def _to_plain(value: Any) -> Any:
    """递归将 dataclass / Path 转为可 JSON 序列化的结构（嵌套 dataclass 均打类型标记）。"""
    if is_dataclass(value) and not isinstance(value, type):
        result = {"__type__": type(value).__name__}
        for f in fields(value):
            result[f.name] = _to_plain(getattr(value, f.name))
        return result
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    return value


def _from_plain(value: Any) -> Any:
    """递归将 JSON 结构还原为 dataclass。"""
    if isinstance(value, dict):
        type_name = value.get("__type__")
        if type_name in _NESTED_TYPES:
            fields = {k: _from_plain(v) for k, v in value.items() if k != "__type__"}
            try:
                return _NESTED_TYPES[type_name](**fields)
            except TypeError:
                return value
        return {k: _from_plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_from_plain(v) for v in value]
    return value


@dataclass
class AgentSession:
    """智能体会话状态（内存 + 磁盘持久化）"""

    session_id: str
    job_id: str
    upload_dir: Path
    output_dir: Path
    requirement_text: str = ""
    source_files: List[str] = field(default_factory=list)
    cases: List[Any] = field(default_factory=list)
    review_result: Any = None
    fix_summary: str = ""
    modified_cases: List[Any] = field(default_factory=list)
    export_files: List[Dict[str, str]] = field(default_factory=list)
    messages: List[Dict[str, Any]] = field(default_factory=list)
    execution_runs: List[Dict[str, Any]] = field(default_factory=list)
    llm_provider: str = ""
    llm_model: str = ""
    lock: Any = field(default_factory=threading.Lock, repr=False, compare=False)

    def reset_derived(self) -> None:
        self.review_result = None
        self.fix_summary = ""
        self.modified_cases = []
        self.export_files = []
        self.execution_runs = []

    # ---------- 持久化 ----------

    @property
    def state_path(self) -> Path:
        return self.output_dir / STATE_FILE_NAME

    def persist(self) -> None:
        """将会话状态写入磁盘，供页面刷新 / 服务重启后恢复。"""
        state = {
            "session_id": self.session_id,
            "job_id": self.job_id,
            "requirement_text": self.requirement_text,
            "source_files": list(self.source_files),
            "cases": _to_plain(self.cases),
            "review_result": _to_plain(self.review_result),
            "fix_summary": self.fix_summary,
            "modified_cases": _to_plain(self.modified_cases),
            "export_files": list(self.export_files),
            "messages": list(self.messages),
            "execution_runs": list(self.execution_runs),
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
        }
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            tmp.replace(self.state_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"持久化会话 {self.session_id} 失败: {exc}")

    def purge_state(self) -> None:
        """删除磁盘上的会话状态文件。"""
        try:
            self.state_path.unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"删除会话状态 {self.session_id} 失败: {exc}")

    @classmethod
    def load_from_disk(
        cls,
        session_id: str,
        job_id: str,
        upload_dir: Path,
        output_dir: Path,
    ) -> Optional["AgentSession"]:
        """从磁盘恢复会话；无状态文件或损坏时返回 None。"""
        state_path = output_dir / STATE_FILE_NAME
        if not state_path.is_file():
            return None
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(f"恢复会话 {session_id} 失败: {exc}")
            return None

        session = cls(
            session_id=session_id,
            job_id=job_id,
            upload_dir=upload_dir,
            output_dir=output_dir,
            requirement_text=str(data.get("requirement_text", "")),
            source_files=[str(f) for f in data.get("source_files", [])],
            cases=_from_plain(data.get("cases", [])),
            review_result=_from_plain(data.get("review_result")),
            fix_summary=str(data.get("fix_summary", "")),
            modified_cases=_from_plain(data.get("modified_cases", [])),
            export_files=list(data.get("export_files", [])),
            messages=list(data.get("messages", [])),
            execution_runs=list(data.get("execution_runs", [])),
            llm_provider=str(data.get("llm_provider", "")),
            llm_model=str(data.get("llm_model", "")),
        )
        return session

    # ---------- 状态摘要 ----------

    @staticmethod
    def _execution_run_summary(run: Dict[str, Any]) -> Dict[str, Any]:
        """提取前端展示所需的执行摘要字段，避免把完整用例结果重复下发。"""
        return {
            "run_id": run.get("run_id", ""),
            "started_at": run.get("started_at", ""),
            "finished_at": run.get("finished_at", ""),
            "duration_seconds": run.get("duration_seconds", 0),
            "total": run.get("total", 0),
            "passed": run.get("passed", 0),
            "failed": run.get("failed", 0),
            "errors": run.get("errors", 0),
            "skipped": run.get("skipped", 0),
            "all_passed": run.get("all_passed", False),
            "report_file": run.get("report_file", ""),
            "junit_file": run.get("junit_file", ""),
            "log_file": run.get("log_file", ""),
            "artifacts_file": run.get("artifacts_file", ""),
        }


    def status_summary(self) -> dict:
        """面向前端的会话进度摘要。"""
        review = self.review_result
        latest_run = self.execution_runs[-1] if self.execution_runs else None
        case_status = {
            item["case_id"]: item["status"]
            for run in self.execution_runs
            for item in run.get("case_results", [])
            if item.get("case_id")
        }
        return {
            "session_id": self.session_id,
            "requirement_chars": len(self.requirement_text),
            "source_files": self.source_files,
            "total_cases": len(self.cases),
            "modules": list(dict.fromkeys(c.module for c in self.cases)),
            "reviewed": review is not None,
            "review_score": getattr(review, "overall_score", None)
            if review is not None
            else None,
            "fix_applied": bool(self.fix_summary),
            "export_files": self.export_files,
            "latest_execution": latest_run,
            "execution_history": [
                self._execution_run_summary(run)
                for run in self.execution_runs[-5:][::-1]
            ],
            "case_execution_status": case_status,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
        }

    def chat_messages(self) -> List[Dict[str, str]]:
        """返回用户可见的对话历史（user / assistant）。"""
        visible = []
        for msg in self.messages:
            role = msg.get("role")
            content = (msg.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                visible.append({"role": role, "content": content})
        return visible


_SESSIONS: Dict[str, AgentSession] = {}
# 记录每个会话的输出目录，供 remove_session 清理磁盘状态
_SESSION_DIRS: Dict[str, Path] = {}


def get_session(session_id: str) -> Optional[AgentSession]:
    return _SESSIONS.get(session_id)


def create_session(session_id: str, job_id: str, upload_dir: Path, output_dir: Path) -> AgentSession:
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    session = AgentSession(
        session_id=session_id,
        job_id=job_id,
        upload_dir=upload_dir,
        output_dir=output_dir,
    )
    _SESSIONS[session_id] = session
    _SESSION_DIRS[session_id] = output_dir
    return session


def get_or_create_session(session_id: str, upload_root: Path, output_root: Path) -> AgentSession:
    existing = _SESSIONS.get(session_id)
    if existing is not None:
        return existing

    upload_dir = upload_root / session_id
    output_dir = output_root / session_id

    # 尝试从磁盘恢复（服务重启 / 多进程场景）
    restored = AgentSession.load_from_disk(session_id, session_id, upload_dir, output_dir)
    if restored is not None:
        _SESSIONS[session_id] = restored
        _SESSION_DIRS[session_id] = output_dir
        return restored

    return create_session(session_id, session_id, upload_dir, output_dir)


def remove_session(session_id: str) -> None:
    session = _SESSIONS.pop(session_id, None)
    output_dir = _SESSION_DIRS.pop(session_id, None)
    if session is not None:
        session.purge_state()
    elif output_dir is not None:
        try:
            (output_dir / STATE_FILE_NAME).unlink(missing_ok=True)
        except OSError as exc:  # noqa: BLE001
            logger.warning(f"删除会话状态 {session_id} 失败: {exc}")
