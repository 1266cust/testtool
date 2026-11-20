from __future__ import annotations

import json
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


def read_json_file(path: Path) -> str:
    data = json.loads(path.read_text(encoding=_detect_encoding(path)))
    return json.dumps(data, ensure_ascii=False, indent=2)