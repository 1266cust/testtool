from __future__ import annotations

import csv
from pathlib import Path
from typing import List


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


def read_csv_file(path: Path) -> str:
    encoding = _detect_encoding(path)
    parts: List[str] = []
    with path.open("r", encoding=encoding, newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            line = " | ".join([c.strip() for c in row if c and c.strip()])
            if line:
                parts.append(line)
    return "\n".join(parts)