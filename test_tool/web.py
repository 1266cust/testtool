from __future__ import annotations

import json
import os
import queue
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from zipfile import ZipFile

from flask import Flask, abort, jsonify, render_template, request, send_file, Response, stream_with_context

from .exporters import export_cases_to_csv, export_cases_to_excel, export_cases_to_word
from .generators import parse_requirement_path, generate_with_llm
from .generators.code_generator import AutomationCodeGenerator
from .generators.ui_interaction_generator import UIInteractionGenerator
from .core.config import GenerationConfig, LLMGenerationConfig
from .core.logging import setup_logging, get_logger
from .core.models import ReviewResult
from .utils.file_utils import SUPPORTED_EXTENSIONS, IMAGE_EXTENSIONS
from .parsers.image_parser import analyze_ui_image
from .llm.config_loader import (
    activate_web_llm_profile,
    find_env_file,
    list_web_llm_profiles,
    load_llm_config,
    save_web_llm_profile,
)
from .agent import TestAgent, get_or_create_session, remove_session
from .agent.tools import ToolContext, run_automation_code

# 知识库服务（可选导入）
try:
    from .knowledge.service import get_knowledge_service
    from .knowledge.models import Project, KnowledgeDocument
    HAS_KNOWLEDGE = True
except ImportError:
    HAS_KNOWLEDGE = False
    get_knowledge_service = None
    Project = None
    KnowledgeDocument = None

logger = get_logger("web")

BASE_DIR = Path(__file__).resolve().parents[1]
UPLOAD_ROOT = BASE_DIR / "out" / "web_uploads"
OUTPUT_ROOT = BASE_DIR / "out" / "web_outputs"

ALLOWED_EXTENSIONS_WEB = SUPPORTED_EXTENSIONS

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024


# ---------- 访问鉴权 ----------
# 设置 WEB_ACCESS_TOKEN（.env 或环境变量）后，所有请求需携带令牌：
#   - 查询参数 ?token=xxx
#   - 请求头 Authorization: Bearer xxx 或 X-Access-Token: xxx
#   - 浏览器会先跳转登录页，通过后写入 Cookie（有效期 7 天）
# 未设置令牌时不启用鉴权（本地开发模式）。

AUTH_COOKIE_NAME = "web_access_token"
AUTH_COOKIE_MAX_AGE = 7 * 24 * 3600


def _load_web_access_token() -> str:
    token = os.environ.get("WEB_ACCESS_TOKEN", "").strip()
    if not token:
        env_file = find_env_file()
        if env_file is not None:
            try:
                for line in env_file.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line.startswith("WEB_ACCESS_TOKEN="):
                        token = line.split("=", 1)[1].strip().strip('"').strip("'")
                        break
            except OSError:
                pass
    return token


_WEB_ACCESS_TOKEN = _load_web_access_token()

# 无需鉴权的路径（登录页与令牌提交端点）
_AUTH_EXEMPT_PATHS = {"/auth/login"}

# 页面路径（浏览器导航入口）：URL 带 token 进入时种 Cookie；无凭证时跳登录页
_PAGE_PATHS = {"/"}
# API 路径前缀：始终返回 JSON 401，不重定向
_API_PREFIXES = ("/api/", "/download/")


def _is_page_request() -> bool:
    """确定性判断是否为浏览器页面导航请求（而非 API/fetch）。"""
    if request.path in _PAGE_PATHS and request.method == "GET":
        return True
    return False


@app.before_request
def _check_access_token():
    if not _WEB_ACCESS_TOKEN:
        return None  # 未配置令牌，跳过鉴权

    if request.path in _AUTH_EXEMPT_PATHS:
        return None

    supplied = (
        request.args.get("token", "").strip()
        or request.cookies.get(AUTH_COOKIE_NAME, "").strip()
        or request.headers.get("X-Access-Token", "").strip()
    )
    auth_header = request.headers.get("Authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        supplied = supplied or auth_header[7:].strip()

    if supplied and supplied == _WEB_ACCESS_TOKEN:
        # URL 携带正确令牌但尚无 Cookie：仅对页面导航请求种 Cookie 并重定向到干净 URL
        # （令牌不再留在地址栏/历史记录，后续 fetch 自动带 Cookie）；API 请求直接放行
        if not request.cookies.get(AUTH_COOKIE_NAME) and request.args.get("token") and _is_page_request():
            from flask import redirect
            resp = redirect(request.path)
            resp.set_cookie(AUTH_COOKIE_NAME, _WEB_ACCESS_TOKEN, max_age=AUTH_COOKIE_MAX_AGE, httponly=True, samesite="Lax")
            return resp
        return None

    # 页面导航请求跳转登录页；API/fetch 请求返回 JSON 401
    if _is_page_request():
        return render_template("auth_login.html"), 401
    return jsonify({"success": False, "error": "未授权访问：缺少或错误的访问令牌"}), 401


@app.post("/auth/login")
def auth_login():
    if not _WEB_ACCESS_TOKEN:
        return jsonify({"success": True})
    token = (request.form.get("token") or request.json.get("token") or "").strip() if request.is_json else (request.form.get("token") or "").strip()
    if token != _WEB_ACCESS_TOKEN:
        return jsonify({"success": False, "error": "令牌错误"}), 401
    resp = jsonify({"success": True})
    resp.set_cookie(AUTH_COOKIE_NAME, token, max_age=AUTH_COOKIE_MAX_AGE, httponly=True, samesite="Lax")
    return resp


# ---------- 过期文件清理 ----------
# 定期清理 web_uploads / web_outputs 下超过保留期的任务目录，避免磁盘无限膨胀。
# 保留期通过 .env 的 WEB_RETENTION_DAYS 配置（默认 14 天，0 = 禁用清理）。


def _load_retention_days() -> int:
    raw = os.environ.get("WEB_RETENTION_DAYS", "").strip()
    if not raw:
        env_file = find_env_file()
        if env_file is not None:
            try:
                for line in env_file.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line.startswith("WEB_RETENTION_DAYS="):
                        raw = line.split("=", 1)[1].strip().strip('"').strip("'")
                        break
            except OSError:
                pass
    try:
        return max(0, int(raw)) if raw else 14
    except ValueError:
        return 14


def cleanup_expired_dirs(retention_days: int) -> int:
    """删除上传/输出目录下超过保留期的任务子目录，返回删除数量。"""
    if retention_days <= 0:
        return 0
    cutoff = time.time() - retention_days * 86400
    removed = 0
    for root in (UPLOAD_ROOT, OUTPUT_ROOT):
        if not root.is_dir():
            continue
        for child in root.iterdir():
            try:
                if not child.is_dir():
                    continue
                mtime = max(
                    (p.stat().st_mtime for p in child.rglob("*") if p.is_file()),
                    default=child.stat().st_mtime,
                )
                if mtime < cutoff:
                    shutil.rmtree(child, ignore_errors=True)
                    removed += 1
            except OSError as exc:  # noqa: BLE001
                logger.warning(f"清理目录失败 {child}: {exc}")
    if removed:
        logger.info(f"过期清理：删除 {removed} 个任务目录（保留 {retention_days} 天）")
    return removed


_cleanup_started = False


def start_periodic_cleanup() -> None:
    """启动时执行一次清理，并每天重复（后台守护线程）。"""
    global _cleanup_started
    if _cleanup_started:
        return
    _cleanup_started = True
    retention = _load_retention_days()
    if retention <= 0:
        logger.info("WEB_RETENTION_DAYS=0，磁盘清理已禁用")
        return

    def _loop() -> None:
        while True:
            try:
                cleanup_expired_dirs(retention)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"周期清理异常: {exc}")
            time.sleep(24 * 3600)

    threading.Thread(target=_loop, daemon=True, name="disk-cleanup").start()


def _safe_name(filename: str) -> str:
    """提取安全文件名：兼容 / 与 \\ 两种分隔符，过滤 .. 等路径穿越片段。"""
    normalized = (filename or "").replace("\\", "/").rstrip("/")
    parts = [p for p in normalized.split("/") if p not in ("", ".", "..")]
    return parts[-1] if parts else ""


def validate_upload_file(file) -> tuple[bool, str]:
    """验证上传文件的安全性。"""
    if not file or not file.filename:
        return False, "未提供文件"

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS_WEB:
        return False, "文件类型 '" + ext + "' 不允许上传"

    return True, ""


@app.get("/")
def index():
    llm_config = load_llm_config()
    llm_available = llm_config.api_key is not None and len(llm_config.api_key) > 10
    vision_available = llm_config.has_vision_model
    llm_profiles = list_web_llm_profiles()

    projects = []
    if HAS_KNOWLEDGE:
        try:
            ks = get_knowledge_service()
            projects = ks.list_projects()
        except Exception as e:
            logger.warning(f"Failed to load projects: {e}")

    return render_template(
        "index.html",
        llm_available=llm_available,
        vision_available=vision_available,
        llm_provider=llm_config.provider,
        llm_model=llm_config.model_name,
        llm_profiles=llm_profiles,
        projects=projects,
        has_knowledge=HAS_KNOWLEDGE,
    )


def _llm_config_payload() -> dict:
    config = load_llm_config()
    profiles = list_web_llm_profiles()
    return {
        "success": True,
        "provider": config.provider,
        "model_name": config.model_name,
        "available": bool(config.api_key and len(config.api_key) > 10),
        "active_profile": profiles.get("active_profile"),
        "profiles": profiles.get("profiles", []),
    }


@app.get("/api/llm/config")
def get_llm_config_api():
    return jsonify(_llm_config_payload())


@app.post("/api/llm/config")
def save_llm_config_api():
    data = request.get_json(silent=True) or {}
    try:
        save_web_llm_profile(
            name=str(data.get("name") or ""),
            provider=str(data.get("provider") or ""),
            model_name=str(data.get("model_name") or ""),
            api_key=str(data.get("api_key") or ""),
            base_url=str(data.get("base_url") or ""),
            activate=data.get("activate", True),
        )
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except OSError as exc:
        logger.error("保存模型配置失败: " + str(exc))
        return jsonify({"success": False, "error": "保存失败，请检查本机配置文件权限。"}), 500
    return jsonify(_llm_config_payload())


@app.post("/api/llm/switch")
def switch_llm_config_api():
    data = request.get_json(silent=True) or {}
    try:
        activate_web_llm_profile(str(data.get("name") or ""))
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except OSError as exc:
        logger.error("切换模型配置失败: " + str(exc))
        return jsonify({"success": False, "error": "切换失败，请检查本机配置文件权限。"}), 500
    return jsonify(_llm_config_payload())


@app.post("/generate")
def generate():
    requirement_text = request.form.get("requirement_text", "").strip()
    project_id = request.form.get("project_id", "").strip()

    uploaded_docs = request.files.getlist("requirement_files")
    uploaded_images = request.files.getlist("image_files")
    # 兼容旧默认值 both：归一为 excel+word，避免落入空导出分支
    output_format = request.form.get("output_format", "excel+word").strip() or "excel+word"
    if output_format == "both":
        output_format = "excel+word"
    min_cases_raw = request.form.get("min_cases", "300").strip()

    generation_mode = request.form.get("generation_mode", "smart")
    enable_review = request.form.get("enable_review") == "on"
    enable_auto_fix = request.form.get("enable_auto_fix") == "on"

    # 提前加载LLM配置，用于所有render_template
    llm_env_config = load_llm_config()
    llm_available = llm_env_config.api_key is not None and len(llm_env_config.api_key) > 10

    if output_format not in {"excel", "csv", "word", "excel+word"}:
        return render_template(
            "index.html",
            error="输出格式参数无效。",
            requirement_text=requirement_text,
            llm_available=llm_available,
        )

    try:
        min_cases = max(1, int(min_cases_raw))
    except ValueError:
        return render_template(
            "index.html",
            error="最少用例条数必须是整数。",
            requirement_text=requirement_text,
            llm_available=llm_available,
        )

    job_id = uuid.uuid4().hex[:12]
    upload_dir = UPLOAD_ROOT / job_id
    output_dir = OUTPUT_ROOT / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_files: list[str] = []
    validation_errors: list[str] = []

    for f in uploaded_docs:
        if not f or not f.filename:
            continue

        is_valid, error_msg = validate_upload_file(f)
        if not is_valid:
            validation_errors.append(f.filename + ": " + error_msg)
            continue

        safe_filename = _safe_name(f.filename)
        if not safe_filename:
            continue
        target = upload_dir / safe_filename
        f.save(str(target))
        saved_files.append(safe_filename)
        logger.info("Saved doc file: " + safe_filename)

    for f in uploaded_images:
        if not f or not f.filename:
            continue

        is_valid, error_msg = validate_upload_file(f)
        if not is_valid:
            validation_errors.append(f.filename + ": " + error_msg)
            continue

        safe_filename = _safe_name(f.filename)
        if not safe_filename:
            continue
        target = upload_dir / safe_filename
        f.save(str(target))
        saved_files.append(safe_filename)
        logger.info("Saved image file: " + safe_filename)

    if requirement_text and not saved_files:
        text_file = upload_dir / "user_input.txt"
        text_file.write_text(requirement_text, encoding="utf-8")
        saved_files.append("user_input.txt")
        logger.info("Saved user text input")

    if validation_errors:
        logger.warning("Validation errors: " + "; ".join(validation_errors))

    if not saved_files:
        shutil.rmtree(upload_dir, ignore_errors=True)
        shutil.rmtree(output_dir, ignore_errors=True)
        error_msg = "请输入需求描述或上传文件。"
        if validation_errors:
            error_msg += " 原因：" + "; ".join(validation_errors)
        return render_template(
            "index.html",
            error=error_msg,
            requirement_text=requirement_text,
            llm_available=llm_available,
        )

    llm_config = LLMGenerationConfig(
        enabled=generation_mode == "smart",
        api_key=llm_env_config.api_key,
        base_url=llm_env_config.base_url,
        provider=llm_env_config.provider,
        model_name=llm_env_config.model_name,
        vision_provider=llm_env_config.vision_provider,
        vision_model_name=llm_env_config.vision_model_name,
        vision_api_key=llm_env_config.vision_api_key,
        vision_base_url=llm_env_config.vision_base_url,
    )

    cfg = GenerationConfig(
        llm_config=llm_config,
        review_enabled=enable_review,
        auto_fix_enabled=enable_auto_fix,
    )

    try:
        use_llm = generation_mode == "smart" and llm_config.api_key is not None
        cases = parse_requirement_path(
            upload_dir,
            min_cases=min_cases,
            cfg=cfg,
            use_llm=use_llm,
            project_id=project_id,
        )
        logger.info("Generated " + str(len(cases)) + " test cases for job " + job_id)
    except Exception as exc:
        logger.error("Failed to parse requirements: " + str(exc))
        return render_template(
            "index.html",
            error="解析失败：" + str(exc),
            requirement_text=requirement_text,
            llm_available=llm_available,
        )

    if not cases:
        return render_template(
            "index.html",
            error="未从输入内容中解析出测试用例。",
            requirement_text=requirement_text,
            llm_available=llm_available,
        )

    review_result = None
    fix_summary = None
    modified_cases = []

    if enable_review and len(cases) > 0:
        review_result = _perform_review(cases, requirement_text, cfg, llm_env_config)

        if enable_auto_fix and review_result:
            cases, fix_summary, modified_cases = _perform_auto_fix(
                cases, review_result, requirement_text, cfg, llm_env_config
            )

    generated_files: list[Path] = []
    if output_format in {"excel", "excel+word"}:
        generated_files.append(export_cases_to_excel(cases, output_dir / "test_cases.xlsx"))
    if output_format == "csv":
        generated_files.append(export_cases_to_csv(cases, output_dir / "test_cases.csv"))
    if output_format in {"word", "excel+word"}:
        generated_files.append(export_cases_to_word(cases, output_dir / "test_cases.docx"))

    download_items: list[dict[str, str]] = []
    if output_format == "excel+word":
        zip_path = output_dir / "test_cases_bundle.zip"
        with ZipFile(zip_path, "w") as zip_file:
            for one in generated_files:
                zip_file.write(one, arcname=one.name)
        download_items.append(
            {
                "name": zip_path.name,
                "url": "/download/" + job_id + "/" + zip_path.name,
            }
        )
    else:
        for one in generated_files:
            download_items.append(
                {
                    "name": one.name,
                    "url": "/download/" + job_id + "/" + one.name,
                }
            )

    success_msg = "已生成 " + str(len(cases)) + " 条测试用例。"
    if generation_mode == "smart":
        success_msg += "（智能生成模式）"
    has_images = any(
        Path(f.filename).suffix.lower() in IMAGE_EXTENSIONS
        for f in uploaded_images if f and f.filename
    )
    if has_images:
        success_msg += "（含UI截图识别）"
    if project_id:
        success_msg += f"（参考项目知识库）"
    if fix_summary:
        success_msg += " " + fix_summary

    # 获取项目列表用于渲染
    projects = []
    if HAS_KNOWLEDGE:
        try:
            ks = get_knowledge_service()
            projects = ks.list_projects()
        except Exception:
            pass

    return render_template(
        "index.html",
        success=success_msg,
        downloads=download_items,
        requirement_text=requirement_text,
        review_result=review_result,
        modified_cases=modified_cases,
        generation_mode=generation_mode,
        llm_available=llm_available,
        projects=projects,
        has_knowledge=HAS_KNOWLEDGE,
        selected_project_id=project_id,
    )


@app.post("/import-cases")
def import_cases_route():
    uploaded_file = request.files.get("import_file")
    enable_review = request.form.get("enable_review_import") == "on"
    enable_auto_fix = request.form.get("enable_auto_fix_import") == "on"
    requirement_context = request.form.get("import_context", "").strip()

    llm_env_config = load_llm_config()
    llm_available = llm_env_config.api_key is not None and len(llm_env_config.api_key) > 10

    if not uploaded_file or not uploaded_file.filename:
        return render_template("index.html", active_tab="import", import_error="请上传用例文件。", llm_available=llm_available)

    ext = Path(uploaded_file.filename).suffix.lower()
    if ext not in {".csv", ".xlsx", ".xlsm"}:
        return render_template("index.html", active_tab="import", import_error=f"不支持的文件格式: {ext}，仅支持 .csv/.xlsx", llm_available=llm_available)

    job_id = uuid.uuid4().hex[:12]
    upload_dir = UPLOAD_ROOT / job_id
    output_dir = OUTPUT_ROOT / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    safe_name = _safe_name(uploaded_file.filename)
    file_path = upload_dir / safe_name
    uploaded_file.save(str(file_path))

    try:
        from .parsers.case_importer import import_cases
        cases = import_cases(file_path)
    except Exception as exc:
        logger.error(f"Failed to import cases: {exc}")
        return render_template("index.html", active_tab="import", import_error=f"导入解析失败: {exc}", llm_available=llm_available)

    if not cases:
        return render_template("index.html", active_tab="import", import_error="未从文件中解析出任何用例，请检查文件格式（应包含：用例ID、用例模块、用例名称等列）", llm_available=llm_available)

    logger.info(f"Imported {len(cases)} cases from {safe_name}")

    import_result = {
        "total": len(cases),
        "modules": list(dict.fromkeys(c.module for c in cases)),
        "case_types": list(dict.fromkeys(c.case_type for c in cases)),
    }

    review_result = None
    fix_summary = None
    modified_records = []

    if enable_review and len(cases) > 0:
        review_result = _perform_review(cases, requirement_context, GenerationConfig(), llm_env_config)
        if enable_auto_fix and review_result:
            fixer_result = _perform_auto_fix(cases, review_result, requirement_context, GenerationConfig(), llm_env_config)
            cases, fix_summary, modified_records = fixer_result

    xlsx_path = output_dir / "imported_cases.xlsx"
    csv_path = output_dir / "imported_cases.csv"
    export_cases_to_excel(cases, xlsx_path)
    export_cases_to_csv(cases, csv_path)

    download_items = [
        {"name": "imported_cases.xlsx", "url": f"/download/{job_id}/imported_cases.xlsx"},
        {"name": "imported_cases.csv", "url": f"/download/{job_id}/imported_cases.csv"},
    ]

    projects = []
    if HAS_KNOWLEDGE:
        try:
            ks = get_knowledge_service()
            projects = ks.list_projects()
        except Exception:
            pass

    return render_template(
        "index.html",
        active_tab="import",
        import_success=f"成功导入 {len(cases)} 条测试用例{'，已执行评审' if review_result else ''}{'，' + fix_summary if fix_summary else ''}",
        import_result=import_result,
        import_review_result=review_result,
        import_modified_cases=modified_records,
        import_downloads=download_items,
        llm_available=llm_available,
        projects=projects,
        has_knowledge=HAS_KNOWLEDGE,
    )


def _perform_review(
    cases: list,
    requirement_context: str,
    cfg: GenerationConfig,
    llm_env_config,
) -> ReviewResult:
    """执行用例评审"""
    from .llm.client import LLMConfig, get_shared_llm_client
    from .review.reviewer import TestCaseReviewer

    if not llm_env_config.api_key:
        logger.warning("LLM API key not available for review")
        return None

    llm_config = LLMConfig(
        provider=llm_env_config.provider,
        model_name=llm_env_config.model_name,
        api_key=llm_env_config.api_key,
        base_url=llm_env_config.base_url,
    )
    llm_client = get_shared_llm_client(llm_config)

    reviewer = TestCaseReviewer(llm_client)

    module_name = ""
    if cases:
        module_name = cases[0].module

    try:
        result = reviewer.review_cases(cases, requirement_context, module_name)
        logger.info(f"Review completed with score: {result.overall_score}")
        return result
    except Exception as e:
        logger.error(f"Review failed: {e}")
        return None


def _perform_auto_fix(
    cases: list,
    review_result: ReviewResult,
    requirement_context: str,
    cfg: GenerationConfig,
    llm_env_config,
) -> tuple[list, str, list]:
    """执行自动修复"""
    from .llm.client import LLMConfig, get_shared_llm_client
    from .review.auto_fixer import AutoFixer

    llm_client = None
    if llm_env_config.api_key:
        llm_config = LLMConfig(
            provider=llm_env_config.provider,
            model_name=llm_env_config.model_name,
            api_key=llm_env_config.api_key,
            base_url=llm_env_config.base_url,
        )
        llm_client = get_shared_llm_client(llm_config)

    fixer = AutoFixer(llm_client)

    module_name = ""
    if cases:
        module_name = cases[0].module

    try:
        fixed_result = fixer.apply_fixes(cases, review_result, requirement_context, module_name)
        logger.info(f"Auto-fix completed: {fixed_result.fix_summary}")
        return fixed_result.cases, fixed_result.fix_summary, fixed_result.modified_cases
    except Exception as e:
        logger.error(f"Auto-fix failed: {e}")
        return cases, "", []


@app.post("/generate-stream")
def generate_stream():
    """SSE 流式生成测试用例"""
    requirement_text = request.form.get("requirement_text", "").strip()
    project_id = request.form.get("project_id", "").strip()
    uploaded_docs = request.files.getlist("requirement_files")
    uploaded_images = request.files.getlist("image_files")
    # 兼容旧默认值 both：归一为 excel+word，避免落入空导出分支
    output_format = request.form.get("output_format", "excel+word").strip() or "excel+word"
    if output_format == "both":
        output_format = "excel+word"
    min_cases_raw = request.form.get("min_cases", "300").strip()
    generation_mode = request.form.get("generation_mode", "smart")
    resume_job_id = request.form.get("resume_job_id", "").strip()

    try:
        min_cases = max(1, int(min_cases_raw))
    except ValueError:
        min_cases = 300

    llm_env_config = load_llm_config()

    if resume_job_id:
        prev_state = []
        from .generators.streaming import get_state, create_state, GenerationState
        old_state = get_state(resume_job_id)
        if old_state and old_state.output_dir:
            prev_state = old_state.load_checkpoint()
            if not prev_state:
                from .generators.streaming import GenerationProgress
                prev_state = []

        job_id = resume_job_id
        state = create_state(job_id)
        state.output_dir = old_state.output_dir if old_state else None
        state.progress.cases_count = len(prev_state)

        def resume_stream():
            yield f"event: resume\ndata: {json.dumps({'job_id': job_id, 'case_count': len(prev_state)}, ensure_ascii=False)}\n\n"
            for c in prev_state:
                from .generators.streaming import case_to_dict
                yield f"event: partial_cases\ndata: {json.dumps({'job_id': job_id, 'cases': [case_to_dict(c)]}, ensure_ascii=False)}\n\n"
            yield f"event: resume_done\ndata: {json.dumps({'job_id': job_id}, ensure_ascii=False)}\n\n"

        return Response(
            stream_with_context(resume_stream()),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    job_id = uuid.uuid4().hex[:12]
    upload_dir = UPLOAD_ROOT / job_id
    output_dir = OUTPUT_ROOT / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_files: list[str] = []
    for f in uploaded_docs:
        if not f or not f.filename:
            continue
        is_valid, error_msg = validate_upload_file(f)
        if not is_valid:
            continue
        safe_filename = _safe_name(f.filename)
        if not safe_filename:
            continue
        target = upload_dir / safe_filename
        f.save(str(target))
        saved_files.append(safe_filename)

    for f in uploaded_images:
        if not f or not f.filename:
            continue
        is_valid, error_msg = validate_upload_file(f)
        if not is_valid:
            continue
        safe_filename = _safe_name(f.filename)
        if not safe_filename:
            continue
        target = upload_dir / safe_filename
        f.save(str(target))
        saved_files.append(safe_filename)

    pasted_images = request.files.getlist("pasted_images")
    for f in pasted_images:
        if not f or not f.filename:
            continue
        safe_filename = _safe_name(f.filename)
        if not safe_filename:
            continue
        ext = Path(safe_filename).suffix.lower()
        if ext not in IMAGE_EXTENSIONS:
            continue
        target = upload_dir / safe_filename
        f.save(str(target))
        saved_files.append(safe_filename)

    if requirement_text and not saved_files:
        text_file = upload_dir / "user_input.txt"
        text_file.write_text(requirement_text, encoding="utf-8")
        saved_files.append("user_input.txt")

    if not saved_files:
        shutil.rmtree(upload_dir, ignore_errors=True)
        shutil.rmtree(output_dir, ignore_errors=True)
        def err_stream():
            yield f"event: error\ndata: {json.dumps({'job_id': job_id, 'error': '请输入需求描述或上传文件。'}, ensure_ascii=False)}\n\n"
        return Response(
            stream_with_context(err_stream()),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    from .generators.streaming import (
        create_state, streaming_generate_template, streaming_generate_llm,
        format_sse, case_to_dict,
    )
    from .core.config import GenerationConfig, LLMGenerationConfig

    llm_cfg = LLMGenerationConfig(
        enabled=generation_mode == "smart",
        api_key=llm_env_config.api_key,
        base_url=llm_env_config.base_url,
        provider=llm_env_config.provider,
        model_name=llm_env_config.model_name,
        vision_provider=llm_env_config.vision_provider,
        vision_model_name=llm_env_config.vision_model_name,
        vision_api_key=llm_env_config.vision_api_key,
        vision_base_url=llm_env_config.vision_base_url,
    )
    cfg = GenerationConfig(llm_config=llm_cfg)

    state = create_state(job_id, output_dir=output_dir)

    def generate():
        try:
            # 立即发送 job_id，让前端能立即取消
            yield format_sse("start", {"job_id": job_id})

            if state.is_cancelled():
                yield format_sse("cancelled", {"job_id": job_id, "cases_count": 0, "message": "生成已取消"})
                return

            if generation_mode == "smart" and llm_cfg.api_key:
                cases = yield from streaming_generate_llm(upload_dir, cfg, min_cases, state)
            else:
                cases = yield from streaming_generate_template(upload_dir, cfg, min_cases, state)

            if state.is_cancelled():
                yield format_sse("cancelled", {
                    "job_id": job_id,
                    "cases_count": len(cases),
                    "message": "生成已取消",
                })
                return

            if state.is_paused():
                yield format_sse("paused", {
                    "job_id": job_id,
                    "message": "生成已暂停，点击继续按钮恢复...",
                    "cases_count": len(cases),
                })
                from .generators.streaming import _wait_while_paused
                yield from _wait_while_paused(state)
                if state.is_cancelled():
                    yield format_sse("cancelled", {
                        "job_id": job_id,
                        "cases_count": len(cases),
                        "message": "生成已取消",
                    })
                    return
                yield format_sse("resumed", {
                    "job_id": job_id,
                    "message": "继续生成...",
                    "cases_count": len(cases),
                })

            if not cases:
                yield format_sse("error", {
                    "job_id": job_id,
                    "error": "未从输入内容中生成测试用例。",
                })
                return

            export_paths = []
            if output_format in {"excel", "excel+word"}:
                excel_path = output_dir / "test_cases.xlsx"
                from .exporters import export_cases_to_excel
                export_paths.append(export_cases_to_excel(cases, excel_path))
            if output_format == "csv":
                csv_path = output_dir / "test_cases.csv"
                from .exporters import export_cases_to_csv
                export_paths.append(export_cases_to_csv(cases, csv_path))
            if output_format in {"word", "excel+word"}:
                word_path = output_dir / "test_cases.docx"
                from .exporters import export_cases_to_word
                export_paths.append(export_cases_to_word(cases, word_path))

            download_items = []
            if output_format == "excel+word":
                zip_path = output_dir / "test_cases_bundle.zip"
                from zipfile import ZipFile
                with ZipFile(zip_path, "w") as zf:
                    for p in export_paths:
                        zf.write(p, arcname=p.name)
                download_items.append({"name": zip_path.name, "url": f"/download/{job_id}/{zip_path.name}"})
            else:
                for p in export_paths:
                    download_items.append({"name": p.name, "url": f"/download/{job_id}/{p.name}"})

            if state.is_cancelled():
                yield format_sse("cancelled", {
                    "job_id": job_id, "cases_count": len(cases),
                    "message": "生成已取消",
                })
                return

            if state.is_paused():
                yield format_sse("paused", {
                    "job_id": job_id,
                    "message": "用例已生成，输出中暂停，点击继续按钮恢复...",
                    "cases_count": len(cases),
                })
                from .generators.streaming import _wait_while_paused
                yield from _wait_while_paused(state)
                if state.is_cancelled():
                    yield format_sse("cancelled", {
                        "job_id": job_id, "cases_count": len(cases),
                        "message": "生成已取消",
                    })
                    return
                yield format_sse("resumed", {
                    "job_id": job_id,
                    "message": "继续生成...",
                    "cases_count": len(cases),
                })

            yield format_sse("complete", {
                "job_id": job_id,
                "cases_count": len(cases),
                "message": f"已生成 {len(cases)} 条测试用例。",
                "downloads": download_items,
            })

        except Exception as exc:
            logger.error(f"Streaming generation failed: {exc}")
            if not state.is_cancelled():
                yield format_sse("error", {
                    "job_id": job_id,
                    "error": f"生成失败：{str(exc)}",
                })
        finally:
            from .generators.streaming import remove_state
            remove_state(job_id)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.post("/cancel-generation")
def cancel_generation():
    """取消生成任务"""
    data = request.get_json() or {}
    job_id = data.get("job_id", "")
    if not job_id:
        return jsonify({"error": "未提供 job_id"}), 400

    from .generators.streaming import get_state
    state = get_state(job_id)
    if state:
        state.cancel()
        return jsonify({"success": True, "job_id": job_id})
    return jsonify({"error": "任务不存在"}), 404


@app.post("/pause-generation")
def pause_generation():
    """暂停生成任务"""
    data = request.get_json() or {}
    job_id = data.get("job_id", "")
    if not job_id:
        return jsonify({"error": "未提供 job_id"}), 400

    from .generators.streaming import get_state
    state = get_state(job_id)
    if state:
        state.pause()
        return jsonify({"success": True, "job_id": job_id})
    return jsonify({"error": "任务不存在"}), 404


@app.post("/resume-generation")
def resume_generation():
    """继续生成任务"""
    data = request.get_json() or {}
    job_id = data.get("job_id", "")
    if not job_id:
        return jsonify({"error": "未提供 job_id"}), 400

    from .generators.streaming import get_state
    state = get_state(job_id)
    if state:
        state.resume()
        return jsonify({"success": True, "job_id": job_id})
    return jsonify({"error": "任务不存在"}), 404


@app.post("/generate-code")
def generate_code():
    page_url = request.form.get("page_url", "https://example.com").strip()
    page_name = request.form.get("page_name", "page").strip() or "page"
    generation_mode = request.form.get("code_generation_mode", "template")
    code_description = request.form.get("code_description", "").strip()

    uploaded_images = request.files.getlist("code_image_files")
    project_zip = request.files.get("project_zip_file")
    project_path = request.form.get("project_path", "").strip()

    llm_env_config = load_llm_config()
    llm_available = llm_env_config.api_key is not None and len(llm_env_config.api_key) > 10

    projects = []
    if HAS_KNOWLEDGE:
        try:
            ks = get_knowledge_service()
            projects = ks.list_projects()
        except Exception:
            pass

    job_id = uuid.uuid4().hex[:12]
    upload_dir = UPLOAD_ROOT / job_id
    output_dir = OUTPUT_ROOT / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_images: list[Path] = []

    # handle pasted images from clipboard
    pasted_images = request.files.getlist("code_pasted_images")
    for f in pasted_images:
        if not f or not f.filename:
            continue
        safe_filename = _safe_name(f.filename)
        if not safe_filename:
            continue
        ext = Path(safe_filename).suffix.lower()
        if ext not in IMAGE_EXTENSIONS:
            continue
        target = upload_dir / safe_filename
        f.save(str(target))
        saved_images.append(target)

    for f in uploaded_images:
        if not f or not f.filename:
            continue
        safe_filename = _safe_name(f.filename)
        if not safe_filename:
            continue
        ext = Path(safe_filename).suffix.lower()
        if ext not in IMAGE_EXTENSIONS:
            continue
        target = upload_dir / safe_filename
        f.save(str(target))
        saved_images.append(target)

    if not saved_images and not code_description:
        shutil.rmtree(upload_dir, ignore_errors=True)
        shutil.rmtree(output_dir, ignore_errors=True)
        return render_template(
            "index.html",
            code_error="请输入页面描述或上传至少一张网页截图。",
            llm_available=llm_available,
            projects=projects,
            has_knowledge=HAS_KNOWLEDGE,
            active_tab="code",
        )

    # --- Project import handling ---
    project_context = None
    project_dir = upload_dir / "project"

    if project_zip and project_zip.filename:
        zip_safe_name = _safe_name(project_zip.filename)
        if zip_safe_name and Path(zip_safe_name).suffix.lower() == ".zip":
            zip_path = upload_dir / zip_safe_name
            project_zip.save(str(zip_path))
            project_dir.mkdir(parents=True, exist_ok=True)
            try:
                from .generators.project_analyzer import extract_project_zip, analyze_project
                project_root = extract_project_zip(zip_path, project_dir)
                project_context = analyze_project(project_root)
                logger.info("Project analyzed: " + project_context.analysis_summary)
            except Exception as exc:
                logger.warning("Project analysis failed: " + str(exc))

    elif project_path:
        project_root = Path(project_path)
        if project_root.is_dir():
            try:
                from .generators.project_analyzer import analyze_project
                project_context = analyze_project(project_root)
                logger.info("Project analyzed: " + project_context.analysis_summary)
            except Exception as exc:
                logger.warning("Project analysis failed: " + str(exc))
        else:
            logger.warning("Project path not found: " + project_path)

    try:
        from .core.models import UIAnalysisResult

        combined_ui = None
        for img_path in saved_images:
            ui_result = analyze_ui_image(img_path)
            if combined_ui is None:
                combined_ui = ui_result
            else:
                combined_ui.elements.extend(ui_result.elements)
                combined_ui.action_buttons.extend(ui_result.action_buttons)
                combined_ui.form_fields.extend(ui_result.form_fields)
                combined_ui.ocr_results.extend(ui_result.ocr_results)
                if ui_result.full_text:
                    combined_ui.full_text += "\n" + ui_result.full_text

        if combined_ui is None:
            combined_ui = UIAnalysisResult(
                elements=[], action_buttons=[], form_fields=[],
                ocr_results=[], full_text="", detected_shapes=[],
            )

        if code_description:
            combined_ui.full_text = (
                (combined_ui.full_text + "\n" if combined_ui.full_text else "")
                + "用户补充描述：" + code_description
            )

        if (
            not combined_ui.action_buttons
            and not combined_ui.form_fields
            and not code_description
        ):
            return render_template(
                "index.html",
                code_error="未从截图中检测到可交互的UI元素，请上传包含按钮、输入框等元素的网页截图，或输入页面描述。",
                llm_available=llm_available,
                projects=projects,
                has_knowledge=HAS_KNOWLEDGE,
                active_tab="code",
            )

        generator = AutomationCodeGenerator()

        if generation_mode == "smart" and llm_available:
            from .llm.client import LLMConfig, get_shared_llm_client
            llm_config = LLMConfig(
                provider=llm_env_config.provider,
                model_name=llm_env_config.model_name,
                api_key=llm_env_config.api_key,
                base_url=llm_env_config.base_url,
            )
            llm_client = get_shared_llm_client(llm_config)
            result = generator.generate_code_with_llm(
                combined_ui, page_url, page_name, llm_client,
                project_context=project_context,
            )
        else:
            result = generator.generate_code(
                combined_ui, page_url, page_name,
                project_context=project_context,
            )

        code_file = output_dir / f"test_{page_name}.py"
        code_file.write_text(result.code, encoding="utf-8")

        elem_count = len(combined_ui.action_buttons) + len(combined_ui.form_fields)
        success_msg = (
            "已生成自动化测试代码，检测到 "
            + str(elem_count) + " 个UI元素（"
            + str(len(combined_ui.action_buttons)) + " 个按钮、"
            + str(len(combined_ui.form_fields)) + " 个表单字段）。"
        )

        return render_template(
            "index.html",
            code_success=success_msg,
            generated_code=result.code,
            recommended_path=result.recommended_file_path,
            integration_instructions=result.integration_instructions,
            imports_to_add=result.imports_to_add,
            files_to_modify=result.files_to_modify,
            has_project_context=project_context is not None,
            code_download_url="/download/" + job_id + "/" + code_file.name,
            code_download_name=code_file.name,
            llm_available=llm_available,
            projects=projects,
            has_knowledge=HAS_KNOWLEDGE,
            active_tab="code",
        )

    except Exception as exc:
        logger.error("Code generation failed: " + str(exc))
        return render_template(
            "index.html",
            code_error="代码生成失败：" + str(exc),
            llm_available=llm_available,
            projects=projects,
            has_knowledge=HAS_KNOWLEDGE,
            active_tab="code",
        )


@app.get("/download/<job_id>/<filename>")
def download(job_id: str, filename: str):
    # 会话ID允许字母数字与连字符（agent 会话常见 e2e-xxx 形式），仍禁止路径分隔符
    if not job_id or not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
        abort(404)
    safe_filename = _safe_name(filename)
    if not safe_filename:
        abort(404)
    candidates = [
        OUTPUT_ROOT / job_id / safe_filename,
        OUTPUT_ROOT / "agent" / job_id / safe_filename,
    ]
    target = next((c for c in candidates if c.exists() and c.is_file()), None)
    if target is None:
        abort(404)
    return send_file(target, as_attachment=True, download_name=safe_filename)


@app.post("/analyze-ui-vision")
def analyze_ui_vision():
    """多模态大模型分析UI截图，识别页面元素和交互流程"""
    uploaded_images = request.files.getlist("vision_image_files")
    pasted_images = request.files.getlist("vision_pasted_images")
    analysis_mode = request.form.get("vision_analysis_mode", "vision")
    additional_context = request.form.get("vision_context", "").strip()

    llm_env_config = load_llm_config()
    llm_available = llm_env_config.api_key is not None and len(llm_env_config.api_key) > 10

    projects = []
    if HAS_KNOWLEDGE:
        try:
            ks = get_knowledge_service()
            projects = ks.list_projects()
        except Exception:
            pass

    job_id = uuid.uuid4().hex[:12]
    upload_dir = UPLOAD_ROOT / job_id
    output_dir = OUTPUT_ROOT / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_images: list[Path] = []

    for f in pasted_images:
        if not f or not f.filename:
            continue
        safe_filename = _safe_name(f.filename)
        if not safe_filename:
            continue
        ext = Path(safe_filename).suffix.lower()
        if ext not in IMAGE_EXTENSIONS:
            continue
        target = upload_dir / safe_filename
        f.save(str(target))
        saved_images.append(target)

    for f in uploaded_images:
        if not f or not f.filename:
            continue
        safe_filename = _safe_name(f.filename)
        if not safe_filename:
            continue
        ext = Path(safe_filename).suffix.lower()
        if ext not in IMAGE_EXTENSIONS:
            continue
        target = upload_dir / safe_filename
        f.save(str(target))
        saved_images.append(target)

    if not saved_images:
        shutil.rmtree(upload_dir, ignore_errors=True)
        shutil.rmtree(output_dir, ignore_errors=True)
        return render_template(
            "index.html",
            vision_error="请上传至少一张UI截图或原型图。",
            llm_available=llm_available,
            projects=projects,
            has_knowledge=HAS_KNOWLEDGE,
            active_tab="vision",
        )

    try:
        if analysis_mode == "vision" and llm_available:
            if not llm_env_config.has_vision_model:
                shutil.rmtree(upload_dir, ignore_errors=True)
                shutil.rmtree(output_dir, ignore_errors=True)
                return render_template(
                    "index.html",
                    vision_error="当前模型不支持图片输入，请配置视觉模型（vision_provider/vision_model_name/vision_api_key）或使用CV分析模式。",
                    llm_available=llm_available,
                    vision_available=False,
                    projects=projects,
                    has_knowledge=HAS_KNOWLEDGE,
                    active_tab="vision",
                )
            from .llm.client import LLMConfig, get_shared_llm_client
            llm_config = LLMConfig(
                provider=llm_env_config.provider,
                model_name=llm_env_config.model_name,
                api_key=llm_env_config.api_key,
                base_url=llm_env_config.base_url,
            )
            llm_client = get_shared_llm_client(llm_config)

            generator = UIInteractionGenerator()
            if len(saved_images) == 1:
                vision_result = generator.analyze_with_vision(
                    saved_images[0],
                    llm_client=llm_client,
                    additional_context=additional_context,
                )
            else:
                vision_result = generator.analyze_multiple_with_vision(
                    saved_images,
                    llm_client=llm_client,
                    additional_context=additional_context,
                )

            interaction_json = json.dumps(
                vision_result.to_dict(), ensure_ascii=False, indent=2
            )

            interaction_file = output_dir / "vision_analysis.json"
            interaction_file.write_text(interaction_json, encoding="utf-8")

            interactive_count = len([e for e in vision_result.elements if e.is_interactive])
            flow_count = len(vision_result.interaction_sequences)
            page_flow_count = len(vision_result.page_flows)

            success_msg = (
                f"多模态分析完成，识别到 {len(vision_result.elements)} 个UI元素"
                f"（{interactive_count} 个可交互），"
                f"{flow_count} 个交互流程，"
                f"{page_flow_count} 个页面跳转。"
            )

            return render_template(
                "index.html",
                vision_success=success_msg,
                vision_result=vision_result,
                vision_download_url="/download/" + job_id + "/vision_analysis.json",
                llm_available=llm_available,
                projects=projects,
                has_knowledge=HAS_KNOWLEDGE,
                active_tab="vision",
            )

        elif analysis_mode == "hybrid" and llm_available:
            if not llm_env_config.has_vision_model:
                shutil.rmtree(upload_dir, ignore_errors=True)
                shutil.rmtree(output_dir, ignore_errors=True)
                return render_template(
                    "index.html",
                    vision_error="当前模型不支持图片输入，请配置视觉模型或使用CV分析模式。",
                    llm_available=llm_available,
                    vision_available=False,
                    projects=projects,
                    has_knowledge=HAS_KNOWLEDGE,
                    active_tab="vision",
                )
            from .llm.client import LLMConfig, get_shared_llm_client
            llm_config = LLMConfig(
                provider=llm_env_config.provider,
                model_name=llm_env_config.model_name,
                api_key=llm_env_config.api_key,
                base_url=llm_env_config.base_url,
            )
            llm_client = get_shared_llm_client(llm_config)

            generator = UIInteractionGenerator()
            cv_result = generator.analyze(saved_images[0])

            vision_result = generator.analyze_with_vision(
                saved_images[0],
                llm_client=llm_client,
                additional_context=additional_context,
            )

            merged = _merge_vision_with_cv(vision_result, cv_result)

            interaction_json = json.dumps(
                merged.to_dict(), ensure_ascii=False, indent=2
            )
            interaction_file = output_dir / "hybrid_analysis.json"
            interaction_file.write_text(interaction_json, encoding="utf-8")

            interactive_count = len([e for e in merged.elements if e.is_interactive])
            success_msg = (
                f"混合分析完成（CV+多模态），识别到 {len(merged.elements)} 个UI元素"
                f"（{interactive_count} 个可交互），"
                f"{len(merged.interaction_sequences)} 个交互流程。"
            )

            return render_template(
                "index.html",
                vision_success=success_msg,
                vision_result=merged,
                vision_download_url="/download/" + job_id + "/hybrid_analysis.json",
                llm_available=llm_available,
                projects=projects,
                has_knowledge=HAS_KNOWLEDGE,
                active_tab="vision",
            )

        else:
            generator = UIInteractionGenerator()
            cv_result = generator.analyze(saved_images[0])

            cv_elements = []
            for btn in cv_result.action_buttons:
                cv_elements.append({
                    "element_type": "button",
                    "text": btn.text,
                    "is_interactive": True,
                })
            for field, label in cv_result.form_fields:
                label_text = label.text if label else (field.associated_label or field.text)
                cv_elements.append({
                    "element_type": field.element_type.value,
                    "text": label_text,
                    "is_interactive": True,
                })

            vision_result = VisionAnalysisResult(
                page_description=cv_result.full_text[:200] if cv_result.full_text else "",
                page_type="unknown",
                elements=[],
                interaction_sequences=[],
                page_flows=[],
            )

            for elem_data in cv_elements:
                vision_result.elements.append(
                    __import__("test_tool.core.models", fromlist=["UIVisionElement"]).UIVisionElement(
                        element_type=elem_data["element_type"],
                        text=elem_data["text"],
                        description="",
                        is_interactive=elem_data["is_interactive"],
                        locator_strategy="get_by_role",
                        locator_value=elem_data["text"],
                        suggested_action="click" if elem_data["element_type"] == "button" else "fill",
                    )
                )

            interaction_json = json.dumps(
                vision_result.to_dict(), ensure_ascii=False, indent=2
            )
            interaction_file = output_dir / "cv_analysis.json"
            interaction_file.write_text(interaction_json, encoding="utf-8")

            success_msg = (
                f"CV分析完成，识别到 {len(cv_result.action_buttons)} 个按钮，"
                f"{len(cv_result.form_fields)} 个表单字段。"
            )

            return render_template(
                "index.html",
                vision_success=success_msg,
                vision_result=vision_result,
                vision_download_url="/download/" + job_id + "/cv_analysis.json",
                llm_available=llm_available,
                projects=projects,
                has_knowledge=HAS_KNOWLEDGE,
                active_tab="vision",
            )

    except Exception as exc:
        logger.error("Vision analysis failed: " + str(exc))
        return render_template(
            "index.html",
            vision_error="分析失败：" + str(exc),
            llm_available=llm_available,
            projects=projects,
            has_knowledge=HAS_KNOWLEDGE,
            active_tab="vision",
        )


def _merge_vision_with_cv(
    vision_result: VisionAnalysisResult,
    cv_result,
) -> VisionAnalysisResult:
    """合并多模态分析结果和CV分析结果"""
    from .core.models import UIVisionElement

    cv_elements = []
    for btn in cv_result.action_buttons:
        cv_elements.append(UIVisionElement(
            element_type="button",
            text=btn.text,
            description="CV检测到按钮",
            is_interactive=True,
            locator_strategy="get_by_role",
            locator_value=f"button, name='{btn.text}'",
            suggested_action="click",
        ))
    for field, label in cv_result.form_fields:
        label_text = label.text if label else (field.associated_label or field.text)
        cv_elements.append(UIVisionElement(
            element_type=field.element_type.value,
            text=label_text,
            description="CV检测到表单字段",
            is_interactive=True,
            locator_strategy="get_by_label",
            locator_value=label_text,
            suggested_action="fill" if field.element_type.value != "dropdown" else "select",
        ))

    seen_texts = {e.text for e in vision_result.elements if e.is_interactive}
    for elem in cv_elements:
        if elem.text not in seen_texts:
            vision_result.elements.append(elem)
            seen_texts.add(elem.text)

    return vision_result


# ========== 文件浏览 API ==========

BROWSE_BLOCKED_NAMES = {
    ".git", "node_modules", "__pycache__", ".venv", "venv",
    ".env", ".tox", ".pytest_cache", ".mypy_cache",
    ".eggs", "dist", "build",
}
BROWSE_BLOCKED_PREFIXES = (
    "/etc", "/proc", "/sys", "/dev", "/boot", "/root",
    "/var/run", "/var/log",
)


@app.get("/api/browse")
def api_browse():
    raw_path = request.args.get("path", "").strip()
    if not raw_path:
        target = Path.home()
    else:
        target = Path(raw_path).resolve()

    target_str = str(target)
    for blocked in BROWSE_BLOCKED_PREFIXES:
        if target_str.startswith(blocked):
            return jsonify({"error": "禁止访问此路径"}), 403

    allowed_roots = [Path.home(), Path("/home")]
    if not any(target == r or target.is_relative_to(r) for r in allowed_roots):
        return jsonify({"error": "路径不在允许范围内"}), 403

    if not target.exists() or not target.is_dir():
        return jsonify({"error": "目录不存在"}), 404

    directories = []
    try:
        for entry in sorted(target.iterdir()):
            if not entry.is_dir():
                continue
            if entry.name in BROWSE_BLOCKED_NAMES:
                continue
            if entry.name.startswith("."):
                continue
            directories.append({
                "name": entry.name,
                "path": str(entry),
            })
    except PermissionError:
        return jsonify({"error": "没有访问权限"}), 403

    parent = str(target.parent) if target != target.parent else None

    return jsonify({
        "current_path": str(target),
        "parent_path": parent,
        "directories": directories,
        "is_root": target == target.parent,
    })


# ========== 知识库 API ==========

@app.get("/api/projects")
def api_list_projects():
    """获取项目列表"""
    if not HAS_KNOWLEDGE:
        return jsonify({"error": "知识库功能未启用"}), 400

    try:
        ks = get_knowledge_service()
        projects = ks.list_projects()
        return jsonify({
            "projects": [
                {
                    "project_id": p.project_id,
                    "name": p.name,
                    "description": p.description,
                    "created_at": p.created_at,
                    "document_count": p.document_count,
                }
                for p in projects
            ]
        })
    except Exception as e:
        logger.error(f"Failed to list projects: {e}")
        return jsonify({"error": str(e)}), 500


@app.post("/api/projects")
def api_create_project():
    """创建项目"""
    if not HAS_KNOWLEDGE:
        return jsonify({"error": "知识库功能未启用"}), 400

    data = request.get_json() or {}
    name = data.get("name", "").strip()
    description = data.get("description", "").strip()

    if not name:
        return jsonify({"error": "项目名称不能为空"}), 400

    try:
        ks = get_knowledge_service()
        project = ks.create_project(name, description)
        return jsonify({
            "project": {
                "project_id": project.project_id,
                "name": project.name,
                "description": project.description,
                "created_at": project.created_at,
                "document_count": project.document_count,
            }
        })
    except Exception as e:
        logger.error(f"Failed to create project: {e}")
        return jsonify({"error": str(e)}), 500


@app.get("/api/projects/<project_id>/documents")
def api_list_documents(project_id: str):
    """获取项目文档列表"""
    if not HAS_KNOWLEDGE:
        return jsonify({"error": "知识库功能未启用"}), 400

    try:
        ks = get_knowledge_service()
        docs = ks.list_documents(project_id)
        return jsonify({
            "documents": [
                {
                    "doc_id": d.doc_id,
                    "filename": d.filename,
                    "doc_type": d.doc_type,
                    "upload_time": d.upload_time,
                    "chunk_count": d.chunk_count,
                }
                for d in docs
            ]
        })
    except Exception as e:
        logger.error(f"Failed to list documents: {e}")
        return jsonify({"error": str(e)}), 500


@app.post("/api/projects/<project_id>/documents")
def api_add_document(project_id: str):
    """上传文档到项目"""
    if not HAS_KNOWLEDGE:
        return jsonify({"error": "知识库功能未启用"}), 400

    if "file" not in request.files:
        return jsonify({"error": "未上传文件"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "文件名无效"}), 400

    doc_type = request.form.get("doc_type", "other")

    # 保存临时文件
    temp_dir = UPLOAD_ROOT / "knowledge_temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_file = temp_dir / _safe_name(file.filename)
    file.save(str(temp_file))

    try:
        ks = get_knowledge_service()
        doc = ks.add_document(project_id, temp_file, doc_type)
        if doc:
            return jsonify({
                "document": {
                    "doc_id": doc.doc_id,
                    "filename": doc.filename,
                    "doc_type": doc.doc_type,
                    "chunk_count": doc.chunk_count,
                }
            })
        else:
            return jsonify({"error": "添加文档失败"}), 500
    except Exception as e:
        logger.error(f"Failed to add document: {e}")
        return jsonify({"error": str(e)}), 500
    finally:
        # 清理临时文件
        if temp_file.exists():
            temp_file.unlink()


@app.delete("/api/projects/<project_id>/documents/<doc_id>")
def api_delete_document(project_id: str, doc_id: str):
    """删除文档"""
    if not HAS_KNOWLEDGE:
        return jsonify({"error": "知识库功能未启用"}), 400

    try:
        ks = get_knowledge_service()
        success = ks.delete_document(project_id, doc_id)
        return jsonify({"success": success})
    except Exception as e:
        logger.error(f"Failed to delete document: {e}")
        return jsonify({"error": str(e)}), 500


@app.delete("/api/projects/<project_id>")
def api_delete_project(project_id: str):
    """删除项目"""
    if not HAS_KNOWLEDGE:
        return jsonify({"error": "知识库功能未启用"}), 400

    try:
        ks = get_knowledge_service()
        success = ks.delete_project(project_id)
        return jsonify({"success": success})
    except Exception as e:
        logger.error(f"Failed to delete project: {e}")
        return jsonify({"error": str(e)}), 500


# ========== 智能体 Agent ==========

AGENT_UPLOAD_ROOT = UPLOAD_ROOT / "agent"
AGENT_OUTPUT_ROOT = OUTPUT_ROOT / "agent"


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _build_agent_llm_client(llm_env):
    from .llm.client import LLMConfig, get_shared_llm_client

    if not getattr(llm_env, "api_key", None):
        return None
    return get_shared_llm_client(
        LLMConfig(
            provider=llm_env.provider,
            model_name=llm_env.model_name,
            api_key=llm_env.api_key,
            base_url=llm_env.base_url,
            vision_provider=llm_env.vision_provider,
            vision_model_name=llm_env.vision_model_name,
            vision_api_key=llm_env.vision_api_key,
            vision_base_url=llm_env.vision_base_url,
        )
    )


def _ingest_agent_files(session, files) -> list:
    """保存上传文件并解析到会话需求上下文，返回已保存文件路径列表。"""
    from .parsers.image_parser import extract_text_from_file

    saved: list[str] = []
    for f in files:
        if not f or not f.filename:
            continue
        is_valid, _ = validate_upload_file(f)
        if not is_valid:
            continue
        safe = _safe_name(f.filename)
        if not safe:
            continue
        target = session.upload_dir / safe
        f.save(str(target))
        saved.append(str(target))

    if saved:
        chunks = []
        for path in saved:
            try:
                chunks.append(extract_text_from_file(Path(path)))
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"智能体解析文件失败 {path}: {exc}")
        joined = "\n\n".join(c for c in chunks if c and c.strip())
        if joined:
            session.requirement_text = (session.requirement_text + "\n\n" + joined).strip()
            for path in saved:
                if path not in session.source_files:
                    session.source_files.append(path)
    return saved


@app.post("/agent-chat")
def agent_chat():
    """智能体对话（SSE 流式返回工具调用与回复）"""
    session_id = request.form.get("session_id", "").strip() or uuid.uuid4().hex[:12]
    message = request.form.get("message", "").strip()
    uploaded = request.files.getlist("agent_files")

    llm_env = load_llm_config()
    session = get_or_create_session(session_id, AGENT_UPLOAD_ROOT, AGENT_OUTPUT_ROOT)
    if not session.llm_provider:
        session.llm_provider = getattr(llm_env, "provider", "")
        session.llm_model = getattr(llm_env, "model_name", "")

    saved_files = _ingest_agent_files(session, uploaded)

    if not message:
        if saved_files:
            message = f"我已上传文件（服务器路径：{', '.join(saved_files)}），请解析并生成测试用例。"
        else:
            message = "你好"

    llm_client = _build_agent_llm_client(llm_env)

    def generate():
        events: "queue.Queue[tuple]" = queue.Queue()
        yield _sse_event("session", {"session_id": session_id})

        def emit(event_type: str, data: dict) -> None:
            events.put((event_type, data))

        agent = TestAgent(llm_client, llm_env)

        def worker() -> None:
            try:
                # 同一会话串行执行，避免并发运行导致消息交错
                with session.lock:
                    agent.run(session, message, emit)
                    session.persist()
            except Exception as exc:  # noqa: BLE001
                logger.error(f"Agent 运行失败: {exc}")
                emit("error", {"error": str(exc)})
            finally:
                events.put(("done", {}))

        threading.Thread(target=worker, daemon=True).start()

        while True:
            event_type, data = events.get()
            if event_type == "done":
                yield _sse_event("done", {})
                break
            yield _sse_event(event_type, data)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.get("/agent-history")
def agent_history():
    """查询智能体会话的历史对话与进度（页面刷新后恢复用）"""
    session_id = (request.args.get("session_id") or "").strip()
    if not session_id:
        return jsonify({"exists": False, "error": "缺少 session_id"}), 400

    session = get_or_create_session(session_id, AGENT_UPLOAD_ROOT, AGENT_OUTPUT_ROOT)
    summary = session.status_summary()
    if not session.messages and not session.cases and not session.requirement_text:
        return jsonify({"exists": False, "session_id": session_id})

    return jsonify({
        "exists": True,
        "session_id": session_id,
        "messages": session.chat_messages(),
        "status": summary,
    })


@app.post("/agent-run")
def agent_run():
    """直接执行当前会话的整体回归脚本，不依赖大模型规划。"""
    session_id = (request.form.get("session_id") or "").strip()
    if not session_id:
        return jsonify({"success": False, "error": "缺少 session_id"}), 400

    session = get_or_create_session(session_id, AGENT_UPLOAD_ROOT, AGENT_OUTPUT_ROOT)
    llm_env = load_llm_config()
    if not session.llm_provider:
        session.llm_provider = getattr(llm_env, "provider", "")
    if not session.llm_model:
        session.llm_model = getattr(llm_env, "model_name", "")

    def generate():
        events: "queue.Queue[tuple]" = queue.Queue()
        yield _sse_event("session", {"session_id": session_id})

        def emit(event_type: str, data: dict) -> None:
            events.put((event_type, data))

        ctx = ToolContext(
            session=session,
            llm_client=None,
            llm_env=llm_env,
            emit=emit,
        )

        def worker() -> None:
            try:
                emit("tool_call", {
                    "name": "run_automation_code",
                    "arguments": {},
                })
                result = run_automation_code(ctx)
                emit("tool_result", {
                    "name": "run_automation_code",
                    "result": result,
                })
                session.persist()
            except Exception as exc:  # noqa: BLE001
                logger.error(f"Agent 直接回归失败: {exc}")
                emit("error", {"error": str(exc)})
            finally:
                events.put(("done", {}))

        threading.Thread(target=worker, daemon=True).start()

        while True:
            event_type, data = events.get()
            if event_type == "done":
                yield _sse_event("done", {})
                break
            yield _sse_event(event_type, data)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.post("/agent-reset")
def agent_reset():
    """重置智能体会话"""
    body = request.get_json(silent=True) or {}
    session_id = (
        request.form.get("session_id")
        or body.get("session_id")
        or request.args.get("session_id")
        or ""
    ).strip()
    if not session_id:
        return jsonify({"success": False, "error": "缺少 session_id"}), 400
    remove_session(session_id)
    return jsonify({"success": True})


def main() -> None:
    setup_logging()
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    start_periodic_cleanup()
    logger.info("Starting web server on http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)


if __name__ == "__main__":
    main()
