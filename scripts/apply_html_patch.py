
#!/usr/bin/env python3
"""Safely replace a marked block inside an HTML/JS file."""

from __future__ import annotations

import argparse
import difflib
import shutil
import sys
from pathlib import Path


def apply_marker_patch(
    html_path: Path,
    patch_id: str,
    replacement_code: str,
    dry_run: bool = False,
    backup: bool = False,
) -> tuple[bool, str]:
    start_marker = f"/* PATCH:{patch_id}:START */"
    end_marker = f"/* PATCH:{patch_id}:END */"

    original = html_path.read_text(encoding="utf-8")
    start_count = original.count(start_marker)
    end_count = original.count(end_marker)

    if start_count != 1 or end_count != 1:
        return False, f"marker count mismatch for {patch_id}: start={start_count}, end={end_count}"

    start_idx = original.index(start_marker) + len(start_marker)
    end_idx = original.index(end_marker)
    if end_idx < start_idx:
        return False, f"end marker precedes start marker for {patch_id}"

    body = replacement_code.strip("\r\n")
    patched = f"{original[:start_idx]}\n{body}\n{original[end_idx:]}"

    diff = "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            patched.splitlines(keepends=True),
            fromfile=f"a/{html_path.name}",
            tofile=f"b/{html_path.name}",
            n=3,
        )
    )

    if dry_run:
        return True, diff or "(no diff)"

    if backup:
        shutil.copy2(html_path, html_path.with_suffix(html_path.suffix + ".bak"))

    html_path.write_text(patched, encoding="utf-8")
    return True, diff or "(no diff)"


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply marker-delimited patch to HTML.")
    parser.add_argument("--html", required=True, type=Path)
    parser.add_argument("--patch-id", required=True)
    parser.add_argument("--code-file", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--backup", action="store_true")
    args = parser.parse_args()

    if not args.html.exists():
        print(f"HTML not found: {args.html}", file=sys.stderr)
        return 1
    if not args.code_file.exists():
        print(f"Code file not found: {args.code_file}", file=sys.stderr)
        return 1

    code = args.code_file.read_text(encoding="utf-8")
    ok, info = apply_marker_patch(
        html_path=args.html,
        patch_id=args.patch_id,
        replacement_code=code,
        dry_run=args.dry_run,
        backup=args.backup,
    )
    if not ok:
        print(info, file=sys.stderr)
        return 1

    print(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
