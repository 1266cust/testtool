from __future__ import annotations

import html as _html
import re
from html.parser import HTMLParser
from pathlib import Path

SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "canvas", "iframe"}

HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}

BLOCK_TAGS = {
    "p", "div", "br", "li", "tr", "section", "article", "header", "footer",
    "table", "ul", "ol", "form", "label", "main", "nav", "aside", "blockquote",
    "pre", "figure", "figcaption", "dl", "dt", "dd",
}

INTERESTING_ATTRS = ("placeholder", "value", "alt", "title", "aria-label")


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag in SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        attr_map = {k.lower(): v for k, v in attrs}
        if tag in HEADING_TAGS:
            self.parts.append("\n" + "#" * HEADING_TAGS[tag] + " ")
        elif tag in {"td", "th"}:
            self.parts.append(" | ")
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

        for name in INTERESTING_ATTRS:
            value = attr_map.get(name)
            if value and value.strip():
                self.parts.append(" " + value.strip() + " ")

    def handle_startendtag(self, tag: str, attrs) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if tag in HEADING_TAGS or tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        text = data.strip()
        if text:
            self.parts.append(text)

    def get_text(self) -> str:
        raw = "".join(self.parts)
        lines = [ln.strip() for ln in raw.splitlines()]
        out: list[str] = []
        blank = 0
        for ln in lines:
            if ln:
                out.append(ln)
                blank = 0
            elif blank < 1:
                out.append("")
                blank += 1
        return "\n".join(out).strip()


def _detect_encoding(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:3] == b"\xef\xbb\xbf":
        return "utf-8-sig"
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return "utf-16"
    import locale
    preferred = locale.getpreferredencoding()
    for enc in (preferred, "utf-8", "gbk", "gb2312", "gb18030", "latin-1"):
        try:
            raw.decode(enc)
            return enc
        except (UnicodeDecodeError, LookupError):
            continue
    return "utf-8"


def read_html_file(path: Path) -> str:
    encoding = _detect_encoding(path)
    html_text = path.read_bytes().decode(encoding, errors="replace")

    parser = _TextExtractor()
    parser.feed(html_text)
    parser.close()

    lines = parser.get_text().splitlines()
    seen = {ln for ln in lines if ln}

    for line in _extract_inline_script_text(html_text):
        if line not in seen:
            seen.add(line)
            lines.append(line)

    return "\n".join(lines).strip()


_CODE_MARKERS = (
    "=>", "function", "return", "toast(", "closeDlg(", "openDlg(",
    "splice(", ".find(", ".map(", ".filter(", ".join(", ".forEach(",
    "innerHTML", "document.", "console.", "getElementById", "addEventListener",
    "querySelector", "classList", "$('#", "render", "===", "!==", "&&", "||",
    "st=", "value=", "onclick", "oninput", "onchange", "${", "}", "{",
)

_SCRIPT_RE = re.compile(r"<script[^>]*>(.*?)</script>", re.S | re.I)
_STRING_RES = (
    re.compile(r"`([^`]*)`", re.S),
    re.compile(r"'([^'\\]*(?:\\.[^'\\]*)*)'"),
    re.compile(r'"([^"\\]*(?:\\.[^"\\]*)*)"'),
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _clean_script_literal(raw: str) -> list[str]:
    raw = re.sub(r"\$\{[^{}]*\}", " ", raw)
    raw = raw.replace("\\n", "\n")
    raw = re.sub(r"<[^>]+>", "\n", raw)

    lines: list[str] = []
    for raw_line in raw.split("\n"):
        line = _html.unescape(raw_line)
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) < 2 or not _CJK_RE.search(line):
            continue
        if any(marker in line for marker in _CODE_MARKERS):
            continue
        lines.append(line)
    return lines


def _extract_inline_script_text(html_text: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for script in _SCRIPT_RE.findall(html_text):
        for pattern in _STRING_RES:
            for match in pattern.finditer(script):
                for line in _clean_script_literal(match.group(1)):
                    if line not in seen:
                        seen.add(line)
                        out.append(line)
    return out