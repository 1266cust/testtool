from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Tuple
import json
import hashlib
import logging
import time
import random
import threading

from .providers import get_provider

logger = logging.getLogger("llm.client")


@dataclass
class LLMConfig:
    """LLM配置"""
    provider: str = "deepseek"
    model_name: str = "deepseek-chat"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    # 推理型模型（glm-5.3 等）的思考 token 计入配额，需留足余量避免正文为空
    max_tokens: int = 32768
    temperature: float = 0.7
    # 推理思考力度：low / high / max / None（None=模型默认，最重）
    # low≈快但略糙；high≈质量与速度平衡（实测比默认快 60-70%，质量接近）
    reasoning_effort: Optional[str] = None
    timeout_seconds: int = 120
    retry_count: int = 3

    enable_cache: bool = True
    cache_ttl_seconds: int = 3600

    vision_provider: Optional[str] = None
    vision_model_name: Optional[str] = None
    vision_api_key: Optional[str] = None
    vision_base_url: Optional[str] = None

    # LLM 调用并发数（测试点分析/用例生成/评审等并行场景）
    max_workers: int = 4

    @property
    def has_vision_model(self) -> bool:
        return bool(self.vision_provider and self.vision_model_name and self.vision_api_key)

    def get_vision_config(self) -> "LLMConfig":
        """获取视觉模型配置（如果有独立配置），否则返回自身"""
        if self.has_vision_model:
            return LLMConfig(
                provider=self.vision_provider,
                model_name=self.vision_model_name,
                api_key=self.vision_api_key,
                base_url=self.vision_base_url,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                timeout_seconds=self.timeout_seconds,
                retry_count=self.retry_count,
                enable_cache=self.enable_cache,
                cache_ttl_seconds=self.cache_ttl_seconds,
            )
        return self


class LLMClient:
    """LLM客户端统一封装"""

    RETRYABLE_EXCEPTIONS = (
        "rate limit",
        "too many requests",
        "429",
        "server error",
        "500",
        "502",
        "503",
        "504",
        "timeout",
        "timed out",
        "connection",
        "network",
        "service unavailable",
        "overloaded",
    )

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self._provider_instance = None
        self._cache: Dict[str, Tuple[float, Any]] = {}
        self._cache_lock = threading.Lock()

    def _get_provider(self):
        """获取提供商实例"""
        if self._provider_instance is None:
            self._provider_instance = get_provider(self.config.provider)
        return self._provider_instance

    def _is_retryable_error(self, error: Exception) -> bool:
        msg = str(error).lower()
        return any(keyword in msg for keyword in self.RETRYABLE_EXCEPTIONS)

    def _retry_with_backoff(self, fn, *args, **kwargs):
        last_error = None
        for attempt in range(self.config.retry_count + 1):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                last_error = exc
                is_retryable = self._is_retryable_error(exc)
                if attempt == self.config.retry_count or not is_retryable:
                    raise
                delay = (2 ** attempt) + random.uniform(0, 1)
                logger.warning(
                    f"LLM call failed (attempt {attempt + 1}/{self.config.retry_count + 1}), "
                    f"retrying in {delay:.1f}s: {exc}"
                )
                time.sleep(delay)
        raise last_error

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """生成响应"""
        cache_key = self._build_cache_key(prompt, system_prompt)
        if self.config.enable_cache:
            with self._cache_lock:
                entry = self._cache.get(cache_key)
            if entry is not None:
                ts, value = entry
                if time.time() - ts < self.config.cache_ttl_seconds:
                    return value

        provider = self._get_provider()
        response = self._retry_with_backoff(
            provider.generate,
            model=self.config.model_name,
            prompt=prompt,
            system_prompt=system_prompt,
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            max_tokens=kwargs.get("max_tokens", self.config.max_tokens),
            temperature=kwargs.get("temperature", self.config.temperature),
            timeout=self.config.timeout_seconds,
            reasoning_effort=kwargs.get("reasoning_effort", self.config.reasoning_effort),
        )

        # 推理型模型思考 token 耗尽配额时正文为空：显式告警提示调大 max_tokens
        if not response or not response.strip():
            logger.warning(
                f"LLM 返回空响应（model={self.config.model_name}, max_tokens={self.config.max_tokens}）。"
                f"若使用推理模型，思考 token 可能耗尽配额，请调大 LLM_MAX_TOKENS。"
            )

        if self.config.enable_cache:
            with self._cache_lock:
                self._cache[cache_key] = (time.time(), response)

        return response

    def generate_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """生成JSON格式响应"""
        response = self.generate(prompt, system_prompt)
        return self._parse_json_response(response)

    @property
    def supports_tools(self) -> bool:
        """当前提供商是否支持原生工具调用"""
        try:
            return bool(getattr(self._get_provider(), "supports_tools", False))
        except Exception:
            return False

    def chat_with_tools(
        self,
        messages: list,
        tools: list,
        **kwargs,
    ) -> Dict[str, Any]:
        """带工具调用的对话（OpenAI 兼容格式）"""
        provider = self._get_provider()
        if not getattr(provider, "supports_tools", False):
            raise NotImplementedError("当前提供商不支持原生工具调用")

        return self._retry_with_backoff(
            provider.chat_with_tools,
            model=self.config.model_name,
            messages=messages,
            tools=tools,
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            max_tokens=kwargs.get("max_tokens", self.config.max_tokens),
            temperature=kwargs.get("temperature", self.config.temperature),
            timeout=self.config.timeout_seconds,
            reasoning_effort=kwargs.get("reasoning_effort", self.config.reasoning_effort),
        )

    def _build_cache_key(self, prompt: str, system: Optional[str]) -> str:
        combined = (system or "") + "::" + prompt
        return hashlib.md5(combined.encode()).hexdigest()

    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """解析JSON响应（对代码块包裹与截断内容做容错修复）"""
        if not response or not response.strip():
            raise json.JSONDecodeError(
                "LLM 返回空响应：若使用推理模型（如 glm-5.3），思考 token 可能耗尽 max_tokens 配额，请调大 LLM_MAX_TOKENS",
                response or "",
                0,
            )
        cleaned = self._strip_code_fences(response.strip())

        for candidate in (cleaned, self._slice_braces(cleaned)):
            if not candidate:
                continue
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

        repaired = self._repair_truncated_json(cleaned)
        return json.loads(repaired)

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else ""
            if cleaned.rstrip().endswith("```"):
                cleaned = cleaned.rstrip()[:-3]
        return cleaned.strip()

    @staticmethod
    def _slice_braces(text: str) -> str:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return text[start:end + 1]
        return ""

    @classmethod
    def _repair_truncated_json(cls, text: str) -> str:
        """尝试修复被截断的 JSON（未闭合的字符串/括号）。"""
        start = text.find("{")
        if start >= 0:
            text = text[start:]

        in_str = False
        escaped = False
        stack: list = []
        last_comma = -1

        for i, ch in enumerate(text):
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch in "{[":
                stack.append(ch)
            elif ch in "}]":
                if stack:
                    stack.pop()
            elif ch == ",":
                last_comma = i

        candidates = [text]
        if last_comma > 0:
            candidates.append(text[:last_comma])

        for candidate in candidates:
            closed = cls._close_open_structures(candidate)
            try:
                json.loads(closed)
                return closed
            except json.JSONDecodeError:
                continue

        raise json.JSONDecodeError("无法修复截断的 JSON", text, 0)

    @staticmethod
    def _close_open_structures(text: str) -> str:
        out = []
        stack: list = []
        in_str = False
        escaped = False
        for ch in text:
            out.append(ch)
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch in "{[":
                stack.append(ch)
            elif ch in "}]":
                if stack:
                    stack.pop()
        if in_str:
            out.append('"')
        for opener in reversed(stack):
            out.append("}" if opener == "{" else "]")
        return "".join(out)

    def generate_with_images(
        self,
        prompt: str,
        image_paths: list,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """多模态生成：支持图片输入，需要视觉模型配置"""
        if not self.config.has_vision_model:
            return '{"page_description":"","page_type":"","elements":[],"interaction_flows":[],"page_flows":[],"test_points":[]}'
        vision_config = self.config.get_vision_config()
        provider = get_provider(vision_config.provider)
        try:
            response = provider.generate_with_images(
                model=vision_config.model_name,
                prompt=prompt,
                image_paths=image_paths,
                system_prompt=system_prompt,
                api_key=vision_config.api_key,
                base_url=vision_config.base_url,
                max_tokens=kwargs.get("max_tokens", vision_config.max_tokens),
                temperature=kwargs.get("temperature", vision_config.temperature),
                timeout=vision_config.timeout_seconds,
            )
            return response
        except Exception as exc:
            err_msg = str(exc)
            if "does not support image input" in err_msg or "image" in err_msg.lower():
                logger.warning(f"Vision model {vision_config.provider}/{vision_config.model_name} 不支持图片输入，已跳过视觉分析")
                return '{"page_description":"","page_type":"","elements":[],"interaction_flows":[],"page_flows":[],"test_points":[]}'
            raise

    def clear_cache(self):
        """清除缓存"""
        with self._cache_lock:
            self._cache.clear()


# ---------- 客户端复用 ----------
# 按配置指纹缓存客户端：相同配置复用实例，保留响应缓存（避免每次请求新建客户端导致缓存丢失）

_client_registry: Dict[str, "LLMClient"] = {}
_registry_lock = threading.Lock()


def _config_fingerprint(config: LLMConfig) -> str:
    parts = [
        config.provider, config.model_name, config.api_key or "",
        config.base_url or "", str(config.max_tokens), str(config.temperature),
        config.reasoning_effort or "",
        config.vision_provider or "", config.vision_model_name or "",
        config.vision_api_key or "", config.vision_base_url or "",
    ]
    return hashlib.md5("|".join(parts).encode()).hexdigest()


def get_shared_llm_client(config: LLMConfig) -> LLMClient:
    """获取共享的 LLM 客户端（相同配置复用，保留响应缓存）。"""
    key = _config_fingerprint(config)
    with _registry_lock:
        client = _client_registry.get(key)
        if client is None:
            client = LLMClient(config)
            _client_registry[key] = client
        return client