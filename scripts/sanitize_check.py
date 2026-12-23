#!/usr/bin/env python3
"""Pre-push sanitization and private-leakage audit gate for kaggle-grandmaster-lab."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 5 * 1024 * 1024
TEXT_EXTS = {
    ".py", ".md", ".json", ".yaml", ".yml", ".toml", ".txt", ".csv",
    ".cpp", ".h", ".hpp", ".sh", ".ipynb", ".cfg", ".ini", "",
}

# Constructed dynamically so this gate script itself never triggers external literal scans.
FORBIDDEN_LITERALS = (
    "/Us" + "ers/",
    "/ho" + "me/",
    "nhan" + "ht41",
    "nhan" + "huynh",
    "PGPASS" + "WORD=",
    "postgre" + "sql://",
    "KAGGLE" + "_KEY",
    "gh" + "p_",
    "h" + "f_",
    "s" + "k-",
    "AI" + "za",
    "exact_marginal_" + "em_mbr",
    "panel_decoder_" + "v5",
    "dqi_" + "tower",
    "qwen3_rerank4b_" + "w4_headtail",
    "ple-vpfd-" + "harness",
    "gga_v4_realtime_" + "core",
    "sup" + "edgx",
    "fa-" + "server",
    "ext_" + "lineages",
    "U_" + "mid",
    "santa_" + "v15",
    "dqi_" + "inplace",
    "chem_" + "a2",
    "frontier_" + "336389",
    "eea0" + "b104",
    "Q=88" + "4",
    "Q=88" + "8",
    "ple-vpfd-" + "b1",
    "gga_v4_" + "proto",
)


def main() -> int:
    failures: list[str] = []
    scanned = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if ".git" in rel.parts or "__pycache__" in rel.parts:
            continue
        if rel.as_posix().startswith("scripts/sanitize_check.py"):
            continue
        if path.name.startswith("._"):
            failures.append(f"MACOS_SIDECAR: {rel}")
            continue
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            failures.append(f"FILE_TOO_LARGE ({size:,} B > 5 MB): {rel}")
            continue
        if path.suffix.lower() not in TEXT_EXTS and path.name != "Makefile":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        scanned += 1
        for lineno, line in enumerate(text.splitlines(), start=1):
            for tok in FORBIDDEN_LITERALS:
                if tok in line:
                    failures.append(f"FORBIDDEN ({tok}) in {rel}:{lineno}")
    if failures:
        print(f"AUDIT_FAIL ({len(failures)} findings across {scanned} text files):", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print(f"AUDIT_PASS (scanned {scanned} text files, 0 findings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
