from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Optional

from .client import LLMConfig


CONFIG_FILE_NAME = "llm_config.json"
WEB_CONFIG_FILE_NAME = ".llm_profiles.json"
ENV_FILE_NAME = ".env"


def get_llm_config_path() -> Path:
    """Web 页面使用的本地模型配置文件路径"""
    return Path(__file__).resolve().parents[2] / WEB_CONFIG_FILE_NAME


def _mask_secret(value: Optional[str]) -> Optional[str]:
    """返回脱敏密钥，仅用于确认是否已配置，不回传原文"""
    if not value:
        return None
    if len(value) <= 8:
        return "********"
    return value[:4] + "****" + value[-4:]


def _profile_to_config(profile: dict) -> LLMConfig:
    return LLMConfig(
        provider=str(profile.get("provider") or "deepseek").strip(),
        model_name=str(profile.get("model_name") or "deepseek-chat").strip(),
        api_key=profile.get("api_key") or None,
        base_url=str(profile.get("base_url") or "").strip() or None,
        reasoning_effort=profile.get("reasoning_effort") or None,
        vision_provider=profile.get("vision_provider") or None,
        vision_model_name=profile.get("vision_model_name") or None,
        vision_api_key=profile.get("vision_api_key") or None,
        vision_base_url=str(profile.get("vision_base_url") or "").strip() or None,
    )


def _read_web_config_document(config_path: Optional[Path] = None) -> dict:
    path = config_path or get_llm_config_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_web_config_document(data: dict, config_path: Optional[Path] = None) -> None:
    path = config_path or get_llm_config_path()
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_web_llm_config(config_path: Optional[Path] = None) -> Optional[LLMConfig]:
    """读取 Web 保存的当前模型配置"""
    data = _read_web_config_document(config_path)
    profiles = data.get("profiles") if isinstance(data.get("profiles"), dict) else {}
    active_name = data.get("active_profile")
    if not profiles or active_name not in profiles:
        return None
    return _profile_to_config(profiles[active_name])


def list_web_llm_profiles(config_path: Optional[Path] = None) -> dict:
    """列出可切换的模型配置，密钥始终脱敏"""
    data = _read_web_config_document(config_path)
    raw_profiles = data.get("profiles") if isinstance(data.get("profiles"), dict) else {}
    active_name = data.get("active_profile")
    profiles = []
    for name, profile in raw_profiles.items():
        if not isinstance(profile, dict):
            continue
        profiles.append({
            "name": str(name),
            "provider": str(profile.get("provider") or "deepseek"),
            "model_name": str(profile.get("model_name") or "deepseek-chat"),
            "base_url": str(profile.get("base_url") or ""),
            "api_key_masked": _mask_secret(profile.get("api_key")),
            "has_api_key": bool(profile.get("api_key")),
        })
    return {"active_profile": active_name, "profiles": profiles}


def save_web_llm_profile(
    name: str,
    provider: str,
    model_name: str,
    api_key: Optional[str] = None,
    base_url: str = "",
    activate: bool = True,
    config_path: Optional[Path] = None,
) -> dict:
    """保存一套模型配置；api_key 为空时保留原密钥"""
    profile_name = (name or "").strip()
    if not profile_name:
        raise ValueError("模型配置名称不能为空")
    if len(profile_name) > 40:
        raise ValueError("模型配置名称不能超过 40 个字符")
    provider = (provider or "").strip().lower()
    model_name = (model_name or "").strip()
    if not provider:
        raise ValueError("请选择模型服务商")
    if not model_name:
        raise ValueError("请填写模型名称")

    data = _read_web_config_document(config_path)
    profiles = data.setdefault("profiles", {})
    old_profile = profiles.get(profile_name, {})
    old_api_key = old_profile.get("api_key") if isinstance(old_profile, dict) else None

    profiles[profile_name] = {
        "provider": provider,
        "model_name": model_name,
        "api_key": (api_key or "").strip() or old_api_key,
        "base_url": (base_url or "").strip(),
    }
    if activate:
        data["active_profile"] = profile_name
    _write_web_config_document(data, config_path)
    return list_web_llm_profiles(config_path)


def activate_web_llm_profile(name: str, config_path: Optional[Path] = None) -> dict:
    """切换当前使用的模型配置"""
    profile_name = (name or "").strip()
    data = _read_web_config_document(config_path)
    profiles = data.get("profiles") if isinstance(data.get("profiles"), dict) else {}
    if profile_name not in profiles:
        raise ValueError("要切换的模型配置不存在")
    data["active_profile"] = profile_name
    _write_web_config_document(data, config_path)
    return list_web_llm_profiles(config_path)


def find_config_file() -> Optional[Path]:
    """查找配置文件，优先级：项目目录 > 当前工作目录"""
    search_paths = [
        Path(__file__).resolve().parents[2] / CONFIG_FILE_NAME,  # 项目根目录
        Path.cwd() / CONFIG_FILE_NAME,  # 当前工作目录
        Path(__file__).resolve().parents[2] / ENV_FILE_NAME,  # .env文件
        Path.cwd() / ENV_FILE_NAME,
    ]

    for path in search_paths:
        if path.exists():
            return path
    return None


def load_llm_config_from_file(config_path: Optional[Path] = None) -> Optional[LLMConfig]:
    """从配置文件加载LLM配置"""
    if config_path is None:
        config_path = find_config_file()

    if config_path is None:
        return None

    try:
        if config_path.suffix == ".json":
            with config_path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            return LLMConfig(
                provider=data.get("provider", "deepseek"),
                model_name=data.get("model_name", "deepseek-chat"),
                api_key=data.get("api_key"),
                base_url=data.get("base_url"),
                max_tokens=int(data.get("max_tokens", 32768)),
                temperature=float(data.get("temperature", 0.7)),
                max_workers=max(1, int(data.get("max_workers", 4))),
                reasoning_effort=data.get("reasoning_effort"),
                vision_provider=data.get("vision_provider"),
                vision_model_name=data.get("vision_model_name"),
                vision_api_key=data.get("vision_api_key"),
                vision_base_url=data.get("vision_base_url"),
            )

        elif config_path.name == ".env":
            return load_llm_config_from_env_file(config_path)

    except Exception as e:
        print(f"加载配置文件失败: {e}")
        return None

    return None


def load_llm_config_from_env_file(env_path: Path) -> Optional[LLMConfig]:
    """从.env文件加载配置"""
    try:
        with env_path.open("r", encoding="utf-8") as f:
            content = f.read()

        config_map = {}
        for line in content.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                config_map[key] = value

        return LLMConfig(
            provider=config_map.get("LLM_PROVIDER", "deepseek"),
            model_name=config_map.get("LLM_MODEL", "deepseek-chat"),
            api_key=config_map.get("LLM_API_KEY"),
            base_url=config_map.get("LLM_BASE_URL"),
            max_tokens=int(config_map.get("LLM_MAX_TOKENS", "32768")),
            temperature=float(config_map.get("LLM_TEMPERATURE", "0.7")),
            max_workers=max(1, int(config_map.get("LLM_MAX_WORKERS", "4"))),
            reasoning_effort=config_map.get("LLM_REASONING_EFFORT") or None,
            vision_provider=config_map.get("LLM_VISION_PROVIDER"),
            vision_model_name=config_map.get("LLM_VISION_MODEL"),
            vision_api_key=config_map.get("LLM_VISION_API_KEY"),
            vision_base_url=config_map.get("LLM_VISION_BASE_URL"),
        )

    except Exception as e:
        print(f"加载.env文件失败: {e}")
        return None


def find_env_file() -> Optional[Path]:
    """查找 .env 文件（项目根目录 > 当前工作目录）"""
    candidates = [
        Path(__file__).resolve().parents[2] / ENV_FILE_NAME,
        Path.cwd() / ENV_FILE_NAME,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_llm_config_from_env() -> LLMConfig:
    """从环境变量加载LLM配置"""
    return LLMConfig(
        provider=os.environ.get("LLM_PROVIDER", "deepseek"),
        model_name=os.environ.get("LLM_MODEL", "deepseek-chat"),
        api_key=os.environ.get("LLM_API_KEY"),
        base_url=os.environ.get("LLM_BASE_URL"),
        max_tokens=int(os.environ.get("LLM_MAX_TOKENS", "32768")),
        temperature=float(os.environ.get("LLM_TEMPERATURE", "0.7")),
        max_workers=max(1, int(os.environ.get("LLM_MAX_WORKERS", "4"))),
        reasoning_effort=os.environ.get("LLM_REASONING_EFFORT") or None,
        vision_provider=os.environ.get("LLM_VISION_PROVIDER"),
        vision_model_name=os.environ.get("LLM_VISION_MODEL"),
        vision_api_key=os.environ.get("LLM_VISION_API_KEY"),
        vision_base_url=os.environ.get("LLM_VISION_BASE_URL"),
    )


def load_llm_config() -> LLMConfig:
    """加载LLM配置，优先级：Web保存的配置 > .env文件 / 环境变量 > llm_config.json

    Web 页面保存的配置带 active_profile 标记，优先级最高，方便用户在页面切换模型。
    密钥等敏感信息应放在 .env（不入库），llm_config.json 不应提交到仓库。
    """
    web_config = load_web_llm_config()
    if web_config is not None:
        return web_config

    # 优先 .env 文件
    env_file = find_env_file()
    if env_file is not None:
        env_file_config = load_llm_config_from_env_file(env_file)
        if env_file_config and env_file_config.api_key:
            return env_file_config

    # 其次环境变量
    env_config = load_llm_config_from_env()
    if env_config.api_key:
        return env_config

    # 最后配置文件（非敏感默认值）
    file_config = load_llm_config_from_file()
    if file_config and file_config.api_key:
        return file_config

    # 返回默认配置（无API Key）
    return LLMConfig()


def get_env_api_key(provider: str) -> Optional[str]:
    """获取指定提供商的API Key"""
    env_key_map = {
        "deepseek": "DEEPSEEK_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "claude": "ANTHROPIC_API_KEY",
    }

    env_key = env_key_map.get(provider.lower(), "LLM_API_KEY")
    return os.environ.get(env_key) or os.environ.get("LLM_API_KEY")
