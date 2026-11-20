from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from test_tool.llm.client import LLMClient, LLMConfig, _config_fingerprint
from test_tool.llm.config_loader import load_llm_config_from_env_file


class TestReasoningEffort:
    def test_default_none(self):
        cfg = LLMConfig()
        assert cfg.reasoning_effort is None

    def test_env_file_parsing(self, tmp_path):
        env = tmp_path / ".env"
        env.write_text(
            "LLM_API_KEY=sk-test\nLLM_REASONING_EFFORT=high\nLLM_MAX_TOKENS=32768\n",
            encoding="utf-8",
        )
        cfg = load_llm_config_from_env_file(env)
        assert cfg is not None
        assert cfg.reasoning_effort == "high"

    def test_env_file_empty_effort_means_none(self, tmp_path):
        env = tmp_path / ".env"
        env.write_text("LLM_API_KEY=sk-test\nLLM_REASONING_EFFORT=\n", encoding="utf-8")
        cfg = load_llm_config_from_env_file(env)
        assert cfg is not None
        assert cfg.reasoning_effort is None

    def test_generate_passes_effort_to_provider(self):
        captured = {}

        class FakeProvider:
            supports_tools = False

            def generate(self, model, prompt, system_prompt, api_key, base_url,
                         max_tokens, temperature, timeout, reasoning_effort=None):
                captured["reasoning_effort"] = reasoning_effort
                return "ok"

        client = LLMClient(LLMConfig(api_key="k", reasoning_effort="high"))
        with patch.object(LLMClient, "_get_provider", return_value=FakeProvider()):
            client.generate("prompt")
        assert captured["reasoning_effort"] == "high"

    def test_generate_kwargs_override_config(self):
        captured = {}

        class FakeProvider:
            supports_tools = False

            def generate(self, model, prompt, system_prompt, api_key, base_url,
                         max_tokens, temperature, timeout, reasoning_effort=None):
                captured["reasoning_effort"] = reasoning_effort
                return "ok"

        client = LLMClient(LLMConfig(api_key="k", reasoning_effort="high"))
        with patch.object(LLMClient, "_get_provider", return_value=FakeProvider()):
            client.generate("prompt", reasoning_effort="low")
        assert captured["reasoning_effort"] == "low"

    def test_fingerprint_includes_effort(self):
        a = _config_fingerprint(LLMConfig(api_key="k"))
        b = _config_fingerprint(LLMConfig(api_key="k", reasoning_effort="high"))
        assert a != b
