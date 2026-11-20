from __future__ import annotations

from pathlib import Path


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


def read_text_file(path: Path) -> str:
    return path.read_text(encoding=_detect_encoding(path))