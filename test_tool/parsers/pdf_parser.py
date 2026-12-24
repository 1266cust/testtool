from __future__ import annotations

from pathlib import Path
from typing import List, Callable, Optional

import pdfplumber
import pytesseract
from pdf2image import convert_from_path

from ..core.logging import get_logger

logger = get_logger("parsers.pdf")


class PDFParseProgress:
    def __init__(
        self,
        total_pages: int,
        processed_pages: int,
        current_stage: str,
        error: Optional[str] = None,
    ):
        self.total_pages = total_pages
        self.processed_pages = processed_pages
        self.current_stage = current_stage
        self.error = error


def read_pdf_file(
    path: Path,
    ocr_lang: str = "chi_sim+eng",
    progress_callback: Optional[Callable[[PDFParseProgress], None]] = None,
) -> str:
    text_parts: List[str] = []

    with pdfplumber.open(str(path)) as pdf:
        total_pages = len(pdf.pages)
        if progress_callback:
            progress_callback(PDFParseProgress(
                total_pages=total_pages,
                processed_pages=0,
                current_stage="text_extraction",
            ))

        for i, page in enumerate(pdf.pages):
            page_text = page.extract_text() or ""
            if page_text.strip():
                text_parts.append(page_text)

            # 补充表格结构，避免用表格编写的用例/测试记录模板被压成无结构文本
            try:
                tables = page.extract_tables() or []
            except Exception:  # noqa: BLE001
                tables = []
            normalized_page = " ".join(page_text.split())
            for table in tables:
                for row in table:
                    cells = [" ".join((cell or "").split()) for cell in row]
                    if not any(cells):
                        continue
                    row_line = " | ".join(cells)
                    if " ".join(row_line.split()) not in normalized_page:
                        text_parts.append(row_line)

            if progress_callback:
                progress_callback(PDFParseProgress(
                    total_pages=total_pages,
                    processed_pages=i + 1,
                    current_stage="text_extraction",
                ))

    text = "\n".join(text_parts).strip()
    if text:
        if progress_callback:
            progress_callback(PDFParseProgress(
                total_pages=total_pages,
                processed_pages=total_pages,
                current_stage="complete",
            ))
        return text

    logger.info(f"No text extracted from {path}, falling back to OCR")
    return _ocr_pdf(path, ocr_lang, progress_callback)


def _ocr_pdf(
    path: Path,
    ocr_lang: str,
    progress_callback: Optional[Callable[[PDFParseProgress], None]] = None,
) -> str:
    try:
        images = convert_from_path(str(path))
    except Exception as e:
        logger.warning(f"PDF 转图片失败 ({e})，OCR 回退不可用")
        if progress_callback:
            progress_callback(PDFParseProgress(
                total_pages=0, processed_pages=0,
                current_stage="complete",
                error=f"OCR 回退失败: {e}",
            ))
        return ""

    total_pages = len(images)

    if progress_callback:
        progress_callback(PDFParseProgress(
            total_pages=total_pages,
            processed_pages=0,
            current_stage="ocr",
        ))

    ocr_parts: List[str] = []
    for i, img in enumerate(images):
        try:
            ocr_text = pytesseract.image_to_string(img, lang=ocr_lang)
        except pytesseract.TesseractNotFoundError:
            logger.warning(
                "Tesseract OCR 未安装或不在 PATH 中，PDF OCR 回退不可用。"
                "请安装: sudo apt-get install tesseract-ocr tesseract-ocr-chi-sim"
            )
            if progress_callback:
                progress_callback(PDFParseProgress(
                    total_pages=total_pages,
                    processed_pages=total_pages,
                    current_stage="complete",
                    error="Tesseract OCR 未安装",
                ))
            return ""
        if ocr_text.strip():
            ocr_parts.append(ocr_text)
        if progress_callback:
            progress_callback(PDFParseProgress(
                total_pages=total_pages,
                processed_pages=i + 1,
                current_stage="ocr",
            ))

    if progress_callback:
        progress_callback(PDFParseProgress(
            total_pages=total_pages,
            processed_pages=total_pages,
            current_stage="complete",
        ))

    return "\n".join(ocr_parts)
