from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Generator, Tuple, Any

from ..core.models import TestCase
from ..core.logging import get_logger

logger = get_logger("generators.streaming")

_generation_states: Dict[str, "GenerationState"] = {}
_lock = threading.Lock()


@dataclass
class GenerationProgress:
    pct: float = 0.0
    message: str = ""
    phase: str = "init"
    cases_count: int = 0
    total_estimate: int = 0
    partial_cases: List[dict] = field(default_factory=list)
    error: str = ""
    job_id: str = ""


@dataclass
class GenerationState:
    job_id: str
    cancelled: bool = False
    paused: bool = False
    progress: GenerationProgress = field(default_factory=GenerationProgress)
    output_dir: Optional[Path] = None
    _start_time: float = field(default_factory=time.time)

    CHECKPOINT_FILE = "partial_cases.jsonl"
    CANCEL_FILE = ".cancelled"
    PAUSE_FILE = ".paused"

    def cancel(self):
        self.cancelled = True
        self.paused = False
        if self.output_dir:
            try:
                (self.output_dir / self.CANCEL_FILE).touch()
            except Exception:
                pass
        logger.info(f"Generation cancelled: {self.job_id}")

    def pause(self):
        self.paused = True
        self.cancelled = False
        if self.output_dir:
            try:
                (self.output_dir / self.PAUSE_FILE).touch()
            except Exception:
                pass
        logger.info(f"Generation paused: {self.job_id}")

    def resume(self):
        self.paused = False
        self.cancelled = False
        if self.output_dir:
            try:
                pf = self.output_dir / self.PAUSE_FILE
                if pf.exists():
                    pf.unlink()
            except Exception:
                pass
        logger.info(f"Generation resumed: {self.job_id}")

    def is_cancelled(self) -> bool:
        if self.cancelled:
            return True
        if self.output_dir and (self.output_dir / self.CANCEL_FILE).exists():
            self.cancelled = True
            return True
        return False

    def is_paused(self) -> bool:
        if self.paused:
            return True
        if self.output_dir and (self.output_dir / self.PAUSE_FILE).exists():
            self.paused = True
            return True
        return False

    @property
    def elapsed(self) -> float:
        return time.time() - self._start_time

    def save_checkpoint(self, cases: List[TestCase]):
        if not self.output_dir:
            return
        try:
            cp = self.output_dir / self.CHECKPOINT_FILE
            with open(str(cp), "w", encoding="utf-8") as f:
                for c in cases:
                    f.write(json.dumps(case_to_dict(c), ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"Checkpoint save failed: {e}")

    def load_checkpoint(self) -> List[TestCase]:
        if not self.output_dir:
            return []
        try:
            cp = self.output_dir / self.CHECKPOINT_FILE
            if not cp.exists():
                return []
            cases = []
            with open(str(cp), "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        d = json.loads(line)
                        cases.append(dict_to_case(d))
            return cases
        except Exception as e:
            logger.warning(f"Checkpoint load failed: {e}")
            return []

    def clear_checkpoint(self):
        if not self.output_dir:
            return
        try:
            cp = self.output_dir / self.CHECKPOINT_FILE
            if cp.exists():
                cp.unlink()
        except Exception as e:
            logger.warning(f"Checkpoint clear failed: {e}")


def case_to_dict(c: TestCase) -> dict:
    return {
        "case_id": c.case_id,
        "module": c.module,
        "name": c.name,
        "acceptance_purpose": c.acceptance_purpose,
        "preconditions": c.preconditions,
        "steps": c.steps,
        "expected_result": c.expected_result,
        "case_type": c.case_type,
        "priority": c.priority,
    }


def dict_to_case(d: dict) -> TestCase:
    return TestCase(
        case_id=d.get("case_id", ""),
        module=d.get("module", ""),
        name=d.get("name", ""),
        acceptance_purpose=d.get("acceptance_purpose", ""),
        preconditions=d.get("preconditions", ""),
        steps=d.get("steps", ""),
        expected_result=d.get("expected_result", ""),
        case_type=d.get("case_type", "功能测试"),
        priority=d.get("priority", "P1"),
    )


def create_state(job_id: str, output_dir: Optional[Path] = None) -> GenerationState:
    state = GenerationState(job_id=job_id, output_dir=output_dir)
    state.progress.job_id = job_id
    with _lock:
        _generation_states[job_id] = state
    return state


def get_state(job_id: str) -> Optional[GenerationState]:
    with _lock:
        return _generation_states.get(job_id)


def remove_state(job_id: str):
    with _lock:
        _generation_states.pop(job_id, None)


def format_sse(event: str, data: Any) -> str:
    """Format data as SSE event"""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _wait_while_paused(state: GenerationState) -> Generator[str, None, None]:
    """Yield pause events and block until resumed or cancelled."""
    while state.is_paused() and not state.is_cancelled():
        time.sleep(0.5)
        yield format_sse("paused", {
            "job_id": state.job_id,
            "message": "生成已暂停，点击继续按钮恢复生成...",
            "cases_count": state.progress.cases_count,
        })
    if state.is_cancelled():
        yield format_sse("cancelled", {
            "job_id": state.job_id,
            "cases_count": state.progress.cases_count,
            "message": "生成已取消",
        })


def _check_pause(state: GenerationState) -> Generator[str, None, None]:
    """Check if paused, and if so, enter wait loop."""
    if state.is_paused():
        yield from _wait_while_paused(state)
        return True
    return False


def _check_cancel(state: GenerationState) -> Generator[str, None, None]:
    """Check if cancelled, and if so, yield cancelled event."""
    if state.is_cancelled():
        yield format_sse("cancelled", {
            "job_id": state.job_id,
            "cases_count": state.progress.cases_count,
            "message": "生成已取消",
        })
        return True
    return False


def streaming_generate_template(
    path: Path,
    cfg: Any,
    min_cases: int,
    state: GenerationState,
    case_index_offset: int = 0,
) -> Generator[str, None, List[TestCase]]:
    from ..parsers.image_parser import extract_text_from_file, analyze_ui_image
    from ..utils.file_utils import is_image_file
    from .heading_parser import parse_headings
    from .case_generator import (
        _iter_supported_files, sections_to_test_cases,
        generate_ui_element_test_cases, expand_to_min_cases,
    )

    all_cases: List[TestCase] = []
    processed_files = 0
    total_files = sum(1 for _ in _iter_supported_files(path)) or 1

    yield format_sse("progress", {
        "job_id": state.job_id,
        "pct": 5,
        "message": "正在解析需求文档...",
        "cases_count": 0,
        "phase": "parsing",
    })

    for one_file in _iter_supported_files(path):
        if state.is_cancelled():
            yield format_sse("cancelled", {"job_id": state.job_id, "cases_count": len(all_cases)})
            return all_cases

        if state.is_paused():
            yield format_sse("paused", {
                "job_id": state.job_id,
                "message": "生成已暂停，点击继续按钮恢复...",
                "cases_count": len(all_cases),
            })
            yield from _wait_while_paused(state)
            if state.is_cancelled():
                yield format_sse("cancelled", {"job_id": state.job_id, "cases_count": len(all_cases)})
                return all_cases
            yield format_sse("resumed", {
                "job_id": state.job_id,
                "message": "继续生成...",
                "cases_count": len(all_cases),
            })

        processed_files += 1
        pct = round(processed_files / total_files * 60, 1)
        logger.info("Streaming template processing: " + str(one_file))

        if is_image_file(one_file):
            ui_result = analyze_ui_image(one_file)
            ui_cases = generate_ui_element_test_cases(ui_result, cfg)
            for c in ui_cases:
                c.case_id = f"TEMP-{case_index_offset + len(all_cases) + 1:05d}"
                all_cases.append(c)
            if ui_cases:
                yield format_sse("progress", {
                    "job_id": state.job_id,
                    "pct": pct,
                    "message": f"已处理图片 {one_file.name}，生成 {len(ui_cases)} 条UI用例",
                    "cases_count": len(all_cases),
                    "phase": "template",
                })

        text = extract_text_from_file(one_file)
        if text.strip():
            sections = parse_headings(text)
            file_cases = sections_to_test_cases(sections, cfg)
            for c in file_cases:
                c.case_id = f"TEMP-{case_index_offset + len(all_cases) + 1:05d}"
                all_cases.append(c)
            if file_cases:
                yield format_sse("progress", {
                    "job_id": state.job_id,
                    "pct": pct,
                    "message": f"已处理文档 {one_file.name}，生成 {len(file_cases)} 条用例",
                    "cases_count": len(all_cases),
                    "phase": "template",
                })

    if state.is_cancelled():
        yield format_sse("cancelled", {"job_id": state.job_id, "cases_count": len(all_cases)})
        return all_cases

    if state.is_paused():
        yield format_sse("paused", {
            "job_id": state.job_id,
            "message": "生成已暂停，点击继续按钮恢复...",
            "cases_count": len(all_cases),
        })
        yield from _wait_while_paused(state)
        if state.is_cancelled():
            yield format_sse("cancelled", {"job_id": state.job_id, "cases_count": len(all_cases)})
            return all_cases
        yield format_sse("resumed", {
            "job_id": state.job_id,
            "message": "继续生成...",
            "cases_count": len(all_cases),
        })

    expanded = expand_to_min_cases(all_cases, min_cases=min_cases)
    for i, c in enumerate(expanded, start=1):
        c.case_id = f"TC-{case_index_offset + i:06d}"

    yield format_sse("progress", {
        "job_id": state.job_id,
        "pct": 90,
        "message": f"已扩展至 {len(expanded)} 条用例",
        "cases_count": len(expanded),
        "phase": "expand",
    })

    state.save_checkpoint(expanded)
    return expanded


def streaming_generate_llm(
    path: Path,
    cfg: Any,
    min_cases: int,
    state: GenerationState,
    case_index_offset: int = 0,
) -> Generator[str, None, List[TestCase]]:
    from ..llm.client import LLMConfig, get_shared_llm_client
    from ..llm.config_loader import load_llm_config_from_env
    from ..parsers.image_parser import extract_text_from_file, analyze_ui_image
    from ..utils.file_utils import is_image_file
    from .heading_parser import parse_headings
    from .test_point_analyzer import TestPointAnalyzer
    from .smart_generator import SmartCaseGenerator, GenerationContext
    from .case_generator import _iter_supported_files, _merge_test_points, _generate_with_template, expand_to_min_cases

    llm_config = LLMConfig(
        provider=cfg.llm_config.provider,
        model_name=cfg.llm_config.model_name,
        api_key=cfg.llm_config.api_key,
        base_url=cfg.llm_config.base_url,
        max_tokens=cfg.llm_config.max_tokens,
        temperature=cfg.llm_config.temperature,
        max_workers=getattr(cfg.llm_config, "max_workers", 4),
        vision_provider=getattr(cfg.llm_config, 'vision_provider', None),
        vision_model_name=getattr(cfg.llm_config, 'vision_model_name', None),
        vision_api_key=getattr(cfg.llm_config, 'vision_api_key', None),
        vision_base_url=getattr(cfg.llm_config, 'vision_base_url', None),
    )

    if not llm_config.api_key:
        env_config = load_llm_config_from_env()
        llm_config.api_key = env_config.api_key
        llm_config.base_url = llm_config.base_url or env_config.base_url
        llm_config.provider = llm_config.provider or env_config.provider

    if not llm_config.api_key:
        yield format_sse("error", {"job_id": state.job_id, "error": "LLM API Key 未配置"})
        return []

    llm_client = get_shared_llm_client(llm_config)

    yield format_sse("progress", {
        "job_id": state.job_id,
        "pct": 5,
        "message": "正在解析需求文档和截图...",
        "cases_count": 0,
        "phase": "parsing",
    })

    all_sections = []
    ui_results = {}
    image_paths = []
    for one_file in _iter_supported_files(path):
        if state.is_cancelled():
            yield format_sse("cancelled", {"job_id": state.job_id, "cases_count": 0})
            return []
        if state.is_paused():
            yield format_sse("paused", {
                "job_id": state.job_id,
                "message": "生成已暂停，点击继续按钮恢复...",
                "cases_count": 0,
            })
            yield from _wait_while_paused(state)
            if state.is_cancelled():
                yield format_sse("cancelled", {"job_id": state.job_id, "cases_count": 0})
                return []
            yield format_sse("resumed", {
                "job_id": state.job_id,
                "message": "继续生成...",
                "cases_count": 0,
            })
        if is_image_file(one_file):
            ui_result = analyze_ui_image(one_file)
            ui_results[one_file.stem] = ui_result
            image_paths.append(one_file)
        text = extract_text_from_file(one_file)
        if text.strip():
            sections = parse_headings(text)
            all_sections.extend(sections)

    if state.is_cancelled():
        yield format_sse("cancelled", {"job_id": state.job_id, "cases_count": 0})
        return []

    if state.is_paused():
        yield format_sse("paused", {
            "job_id": state.job_id,
            "message": "生成已暂停，点击继续按钮恢复...",
            "cases_count": 0,
        })
        yield from _wait_while_paused(state)
        if state.is_cancelled():
            yield format_sse("cancelled", {"job_id": state.job_id, "cases_count": 0})
            return []
        yield format_sse("resumed", {
            "job_id": state.job_id,
            "message": "继续生成...",
            "cases_count": 0,
        })

    vision_test_points = []
    if image_paths and llm_config.has_vision_model:
        if state.is_cancelled():
            yield format_sse("cancelled", {"job_id": state.job_id, "cases_count": 0})
            return []
        from ..ocr.multimodal_vision import MultimodalVisionAnalyzer
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _vision_for_image(img_path):
            vision_llm_client = get_shared_llm_client(llm_config.get_vision_config())
            vision_analyzer = MultimodalVisionAnalyzer(llm_client=vision_llm_client)
            try:
                return vision_analyzer.extract_test_points(img_path, module_name=img_path.stem)
            except Exception as exc:
                logger.warning(f"Vision extraction failed: {exc}")
                return []

        yield format_sse("progress", {
            "job_id": state.job_id,
            "pct": 10,
            "message": f"正在并行识别 {len(image_paths)} 张图片...",
            "cases_count": 0,
            "phase": "vision",
        })

        with ThreadPoolExecutor(max_workers=min(llm_config.max_workers, len(image_paths))) as executor:
            futures = {executor.submit(_vision_for_image, img): img for img in image_paths}
            for future in as_completed(futures):
                if state.is_cancelled():
                    yield format_sse("cancelled", {"job_id": state.job_id, "cases_count": 0})
                    return []
                if state.is_paused():
                    yield format_sse("paused", {
                        "job_id": state.job_id,
                        "message": "生成已暂停，点击继续按钮恢复...",
                        "cases_count": 0,
                    })
                    yield from _wait_while_paused(state)
                    if state.is_cancelled():
                        yield format_sse("cancelled", {"job_id": state.job_id, "cases_count": 0})
                        return []
                    yield format_sse("resumed", {
                        "job_id": state.job_id,
                        "message": "继续生成...",
                        "cases_count": 0,
                    })
                try:
                    v_points = future.result()
                    vision_test_points.extend(v_points)
                except Exception as exc:
                    logger.warning(f"Vision extraction failed: {exc}")

    yield format_sse("progress", {
        "job_id": state.job_id,
        "pct": 15,
        "message": "正在分析测试点...",
        "cases_count": 0,
        "phase": "analyze",
    })

    text_test_points = []
    module_analyses = {}
    if all_sections:
        analyzer = TestPointAnalyzer(llm_client)
        text_test_points, module_analyses = analyzer.analyze_all_sections_parallel(
            all_sections, ui_results, max_workers=llm_config.max_workers
        )
        understanding = analyzer.last_understanding
        usable_sections = analyzer.last_usable_sections
        if understanding is not None and understanding.llm_used:
            skipped = len(all_sections) - len(usable_sections)
            yield format_sse("progress", {
                "job_id": state.job_id,
                "pct": 18,
                "message": (
                    f"文档类型识别为 {understanding.document_type}，"
                    f"可生成用例章节 {len(usable_sections)}/{len(all_sections)}"
                    + (f"，已跳过 {skipped} 个模板/已有用例/背景章节" if skipped else "")
                ),
                "cases_count": 0,
                "phase": "analyze",
            })
        all_sections = usable_sections

    if not all_sections and not vision_test_points:
        yield format_sse("progress", {
            "job_id": state.job_id,
            "pct": 100,
            "message": "未识别到可生成测试用例的需求内容（可能是已有用例、测试记录模板或背景说明）。",
            "cases_count": 0,
            "phase": "analyze",
        })
        return []

    all_test_points = _merge_test_points(text_test_points, vision_test_points)
    total_points = len(all_test_points) or 1

    yield format_sse("progress", {
        "job_id": state.job_id,
        "pct": 20,
        "message": f"已识别 {len(all_test_points)} 个测试点，开始生成用例...",
        "cases_count": 0,
        "phase": "generating",
    })

    generator = SmartCaseGenerator(llm_client)
    all_cases: List[TestCase] = []
    case_index = 1

    # 分批并行生成：每批 max_workers 个测试点同时调用 LLM，批间检查暂停/取消并推送进度
    max_workers = max(1, getattr(llm_config, "max_workers", 4))
    section_map = {s.title: s for s in all_sections}
    completed_points = 0

    for batch_start in range(0, len(all_test_points), max_workers):
        if state.is_cancelled():
            yield format_sse("cancelled", {"job_id": state.job_id, "cases_count": len(all_cases)})
            return all_cases

        if state.is_paused():
            yield format_sse("paused", {
                "job_id": state.job_id,
                "message": "生成已暂停，点击继续按钮恢复...",
                "cases_count": len(all_cases),
            })
            yield from _wait_while_paused(state)
            if state.is_cancelled():
                yield format_sse("cancelled", {"job_id": state.job_id, "cases_count": len(all_cases)})
                return all_cases
            yield format_sse("resumed", {
                "job_id": state.job_id,
                "message": "继续生成...",
                "cases_count": len(all_cases),
            })

        batch = all_test_points[batch_start:batch_start + max_workers]

        def _gen_one(point):
            related_section = section_map.get(point.module_name)
            if related_section is None:
                for title, sec in section_map.items():
                    if point.related_requirement == title or point.point_name in title or title in point.point_name:
                        related_section = sec
                        break
            requirement_context = "\n".join(related_section.content) if related_section else ""
            context = GenerationContext(
                module_name=point.module_name,
                test_point=point,
                requirement_context=requirement_context,
                system_config=cfg,
                knowledge_context="",
            )
            try:
                return generator.generate_for_test_point(context)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"Failed to generate cases for point {point.point_name}: {exc}")
                return []

        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=len(batch)) as executor:
            batch_results = list(executor.map(_gen_one, batch))

        for point, cases in zip(batch, batch_results):
            for c in cases:
                c.case_id = f"TC-{case_index:06d}"
                case_index += 1
                all_cases.append(c)
            completed_points += 1
            pct = round(20 + completed_points / total_points * 60, 1)
            yield format_sse("progress", {
                "job_id": state.job_id,
                "pct": pct,
                "message": f"测试点 [{completed_points}/{total_points}] {point.point_name} 完成，生成 {len(cases)} 条用例",
                "cases_count": len(all_cases),
                "partial_cases": [case_to_dict(c) for c in cases],
                "phase": "generating",
            })

        state.save_checkpoint(all_cases)

    if state.is_cancelled():
        yield format_sse("cancelled", {"job_id": state.job_id, "cases_count": len(all_cases)})
        return all_cases

    if state.is_paused():
        yield format_sse("paused", {
            "job_id": state.job_id,
            "message": "生成已暂停，点击继续按钮恢复...",
            "cases_count": len(all_cases),
        })
        yield from _wait_while_paused(state)
        if state.is_cancelled():
            yield format_sse("cancelled", {"job_id": state.job_id, "cases_count": len(all_cases)})
            return all_cases
        yield format_sse("resumed", {
            "job_id": state.job_id,
            "message": "继续生成...",
            "cases_count": len(all_cases),
        })

    if len(all_cases) < min_cases:
        yield format_sse("progress", {
            "job_id": state.job_id,
            "pct": 85,
            "message": f"当前 {len(all_cases)} 条，不足 {min_cases} 条，补充模板用例...",
            "cases_count": len(all_cases),
            "phase": "supplement",
        })
        try:
            template_cases = _generate_with_template(path, 0, cfg, pre_sections=all_sections)
            for c in template_cases:
                c.case_id = f"TC-{case_index:06d}"
                case_index += 1
                all_cases.append(c)
        except Exception as exc:
            logger.warning(f"Template supplement failed: {exc}")

    all_cases = expand_to_min_cases(all_cases, min_cases=min_cases)
    for i, c in enumerate(all_cases, start=1):
        c.case_id = f"TC-{i:06d}"

    state.save_checkpoint(all_cases)

    return all_cases