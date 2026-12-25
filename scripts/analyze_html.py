
#!/usr/bin/env python3
"""Extract structural metadata and risk patterns from a single-file HTML app."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


class _HtmlMetaParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.ids: list[str] = []
        self.duplicate_ids: list[str] = []
        self._seen_ids: set[str] = set()
        self.script_tags: list[dict[str, Any]] = []
        self._active_script: dict[str, Any] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        elem_id = attr_map.get("id", "").strip()
        if elem_id:
            if elem_id in self._seen_ids:
                if elem_id not in self.duplicate_ids:
                    self.duplicate_ids.append(elem_id)
            else:
                self._seen_ids.add(elem_id)
                self.ids.append(elem_id)

        if tag.lower() == "script":
            lineno, _ = self.getpos()
            self._active_script = {
                "start_line": lineno,
                "src": attr_map.get("src", ""),
                "type": attr_map.get("type", ""),
            }

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._active_script is not None:
            lineno, _ = self.getpos()
            self._active_script["end_line"] = lineno
            self.script_tags.append(self._active_script)
            self._active_script = None


def _extract_functions(script_text: str, base_line: int) -> list[dict[str, Any]]:
    patterns = [
        re.compile(r"^\s*(?:async\s+)?function\s+([A-Za-z0-9_$]+)\s*\("),
        re.compile(r"^\s*(?:const|let|var)\s+([A-Za-z0-9_$]+)\s*=\s*(?:async\s*)?\("),
        re.compile(r"^\s*(?:const|let|var)\s+([A-Za-z0-9_$]+)\s*=\s*(?:async\s*)?[A-Za-z0-9_$]+\s*=>"),
    ]
    found: list[dict[str, Any]] = []
    for idx, line in enumerate(script_text.splitlines(), start=base_line):
        for pat in patterns:
            m = pat.match(line)
            if m:
                found.append({"name": m.group(1), "line": idx})
                break
    return found


def _scan_risks(lines: list[str]) -> list[dict[str, Any]]:
    rules = [
        ("coalesce_zero", re.compile(r"\?\?\s*0\b")),
        ("or_zero_fallback", re.compile(r"\|\|\s*0(?:\.0+)?(?![0-9A-Za-z_])")),
        ("local_storage_access", re.compile(r"\blocalStorage\.(?:getItem|setItem|removeItem)\b")),
    ]
    hits: list[dict[str, Any]] = []
    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        for rule_name, pat in rules:
            if pat.search(line):
                hits.append(
                    {
                        "rule": rule_name,
                        "line": lineno,
                        "snippet": stripped[:140],
                    }
                )
    return hits


def analyze_html(html_path: Path, required_ids: list[str] | None = None) -> dict[str, Any]:
    raw = html_path.read_text(encoding="utf-8")
    lines = raw.splitlines()

    parser = _HtmlMetaParser()
    parser.feed(raw)
    parser.close()

    inline_script_lines = 0
    functions: list[dict[str, Any]] = []
    for tag in parser.script_tags:
        if tag.get("src"):
            continue
        start = max(1, int(tag["start_line"]))
        end = min(len(lines), int(tag.get("end_line") or start))
        block_lines = lines[start:end] if end > start else []
        inline_script_lines += len(block_lines)
        block_text = "\n".join(block_lines)
        functions.extend(_extract_functions(block_text, start + 1))

    req = required_ids or []
    seen = set(parser.ids)
    missing_ids = [req_id for req_id in req if req_id not in seen]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "html_path": str(html_path),
        "total_lines": len(lines),
        "inline_script_lines": inline_script_lines,
        "script_tag_count": len(parser.script_tags),
        "id_count": len(parser.ids),
        "duplicate_ids": parser.duplicate_ids,
        "missing_required_ids": missing_ids,
        "functions": functions,
        "risk_hits": _scan_risks(lines),
    }


def _build_markdown(report: dict[str, Any]) -> str:
    fn_names = ", ".join(sorted({f["name"] for f in report["functions"]})) or "(none)"
    lines = [
        f"# HTML Analysis: `{report['html_path']}`",
        "",
        f"- Total lines: {report['total_lines']}",
        f"- Inline script lines: {report['inline_script_lines']}",
        f"- Script tags: {report['script_tag_count']}",
        f"- Unique IDs: {report['id_count']}",
        f"- Duplicate IDs: {report['duplicate_ids'] or 'none'}",
        f"- Missing required IDs: {report['missing_required_ids'] or 'none'}",
        f"- Risk hits: {len(report['risk_hits'])}",
        f"- Functions: {fn_names}",
        "",
        "## Top Risk Hits (up to 20)",
    ]
    if not report["risk_hits"]:
        lines.append("- None")
    else:
        for hit in report["risk_hits"][:20]:
            lines.append(f"- L{hit['line']} [{hit['rule']}] `{hit['snippet']}`")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze HTML structure and risk patterns.")
    parser.add_argument("--html", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--out-md", required=True, type=Path)
    parser.add_argument("--target", default="jp")
    parser.add_argument("--config", type=Path, default=Path("scripts/targets.json"))
    args = parser.parse_args()

    required_ids: list[str] = []
    if args.config.exists():
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        if isinstance(cfg, dict) and args.target in cfg:
            required_ids = list(cfg[args.target].get("required_ids") or [])

    report = analyze_html(args.html, required_ids=required_ids)
    report["target"] = args.target

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(_build_markdown(report), encoding="utf-8")
    print(f"Analyzed {args.html}: lines={report['total_lines']}, risks={len(report['risk_hits'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
