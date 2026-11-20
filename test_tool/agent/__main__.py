from __future__ import annotations

from pathlib import Path

from ..core.logging import setup_logging
from ..llm.client import LLMConfig, get_shared_llm_client
from ..llm.config_loader import load_llm_config
from .agent import TestAgent
from .session import create_session

BASE_DIR = Path(__file__).resolve().parents[2]


def _build_client(llm_env):
    if not getattr(llm_env, "api_key", None):
        return None
    return get_shared_llm_client(
        LLMConfig(
            provider=llm_env.provider,
            model_name=llm_env.model_name,
            api_key=llm_env.api_key,
            base_url=llm_env.base_url,
        )
    )


def main() -> None:
    setup_logging()
    llm_env = load_llm_config()
    client = _build_client(llm_env)

    session = create_session(
        "cli",
        "cli",
        BASE_DIR / "out" / "agent_cli" / "uploads",
        BASE_DIR / "out" / "agent_cli" / "outputs",
    )
    agent = TestAgent(client, llm_env)

    print("测试用例智能体（输入 exit / quit 退出）")
    if client is None:
        print("提示：未检测到 LLM API Key，仅可使用模板模式。")

    def emit(event_type: str, data: dict) -> None:
        if event_type == "tool_call":
            print(f"  [工具] {data.get('name')} {data.get('arguments')}")
        elif event_type == "tool_result":
            result = data.get("result", {})
            status = "OK" if result.get("ok") else result.get("error")
            print(f"  [结果] {data.get('name')}: {status}")

    while True:
        try:
            line = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.lower() in {"exit", "quit", ":q"}:
            break
        answer = agent.run(session, line, emit)
        print("\n助手>", answer)


if __name__ == "__main__":
    main()
