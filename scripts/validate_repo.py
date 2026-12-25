#!/usr/bin/env python3
"""Validate dataset freshness, null regressions, archive sync, and HTML analysis."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from analyze_html import analyze_html


def _load_json(path: Path) -> tuple[bool, Any, str | None]:
    if not path.exists():
        return False, None, f"missing file: {path}"
    try:
        return True, json.loads(path.read_text(encoding="utf-8")), None
    except Exception as exc:
        return False, None, f"json parse error ({path}): {exc}"


def _extract_frames(dataset: Any) -> list[dict[str, Any]]:
    if isinstance(dataset, dict):
        frames = dataset.get("frames")
        if isinstance(frames, list):
            return [f for f in frames if isinstance(f, dict)]
    return []


def _collect_symbol_entries(frame: dict[str, Any]) -> list[dict[str, Any]]:
    # Support common shapes: frame["symbols"] (list or dict) or frame["items"]
    symbols = frame.get("symbols")
    if isinstance(symbols, list):
        return [s for s in symbols if isinstance(s, dict)]
    if isinstance(symbols, dict):
        out: list[dict[str, Any]] = []
        for sym, val in symbols.items():
            if isinstance(val, dict):
                entry = dict(val)
                entry.setdefault("symbol", sym)
                out.append(entry)
        return out
    items = frame.get("items")
    if isinstance(items, list):
        return [s for s in items if isinstance(s, dict)]
    return []


def _is_stale_entry(entry: dict[str, Any]) -> bool:
    flags = entry.get("flags")
    if isinstance(flags, list) and any(str(x).upper() == "STALE" for x in flags):
        return True
    lag = entry.get("lag_bdays")
    if isinstance(lag, (int, float)) and lag > 0:
        return True
    return False


def _count_null_horizons(entry: dict[str, Any]) -> tuple[int, int]:
    horizons = entry.get("horizons")
    if not isinstance(horizons, dict):
        return 0, 0
    null_cells = 0
    total_cells = 0
    for h_val in horizons.values():
        if not isinstance(h_val, dict):
            continue
        for k in ("ret", "rs", "vol_ratio"):
            if k in h_val:
                total_cells += 1
                if h_val.get(k) is None:
                    null_cells += 1
    return null_cells, total_cells


def _inspect_benchmark(frame: dict[str, Any], expected_bm: str) -> dict[str, Any]:
    bm = frame.get("benchmark")
    if not isinstance(bm, dict):
        return {"symbol": expected_bm, "present": False, "as_of": None, "stale": True}
    flags = bm.get("flags")
    stale = isinstance(flags, list) and any(str(x).upper() == "STALE" for x in flags)
    lag = bm.get("lag_bdays")
    if isinstance(lag, (int, float)) and lag > 0:
        stale = True
    return {
        "symbol": bm.get("symbol") or expected_bm,
        "present": True,
        "as_of": bm.get("as_of"),
        "stale": stale,
    }


def _latest_archive_date(archive_dir: Path) -> str | None:
    if not archive_dir.exists() or not archive_dir.is_dir():
        return None
    names = sorted(p.stem for p in archive_dir.glob("*.json"))
    return names[-1] if names else None


def validate_target(target_name: str, cfg: dict[str, Any]) -> tuple[int, dict[str, Any], str]:
    html_path = Path(cfg["html"])
    dataset_path = Path(cfg["dataset"])
    archive_dir = Path(cfg.get("archive_dir", "data/archive"))
    required_ids = list(cfg.get("required_ids") or [])
    expected_bm = str(cfg.get("expected_benchmark") or "")
    max_stale_ratio = float(cfg.get("max_stale_ratio", 0.5))

    errors: list[str] = []
    warnings: list[str] = []

    # 1. HTML analysis
    html_report: dict[str, Any] = {}
    if not html_path.exists():
        errors.append(f"missing HTML: {html_path}")
    else:
        html_report = analyze_html(html_path, required_ids=required_ids)
        if html_report["duplicate_ids"]:
            warnings.append(f"duplicate HTML IDs: {html_report['duplicate_ids']}")
        if html_report["missing_required_ids"]:
            errors.append(f"missing required IDs: {html_report['missing_required_ids']}")
        coalesce_hits = [h for h in html_report["risk_hits"] if h["rule"] == "coalesce_zero"]
        if coalesce_hits:
            warnings.append(f"coalesce_zero hits: {len(coalesce_hits)} (first L{coalesce_hits[0]['line']})")

    # 2. Dataset JSON validation
    ok, dataset, err = _load_json(dataset_path)
    dataset_summary: dict[str, Any] = {
        "valid_json": ok,
        "path": str(dataset_path),
        "frame_count": 0,
        "latest_date": None,
        "latest_archive_date": _latest_archive_date(archive_dir),
        "benchmark": {"symbol": expected_bm, "present": False, "as_of": None, "stale": True},
        "total_symbols": 0,
        "stale_count": 0,
        "stale_ratio": 0.0,
        "null_horizon_cells": 0,
        "total_horizon_cells": 0,
    }

    if not ok:
        errors.append(err or "dataset load failed")
    else:
        frames = _extract_frames(dataset)
        dataset_summary["frame_count"] = len(frames)
        if not frames:
            errors.append("dataset has no frames")
        else:
            last_frame = frames[-1]
            latest_date = last_frame.get("date") or last_frame.get("as_of")
            dataset_summary["latest_date"] = latest_date

            bm_info = _inspect_benchmark(last_frame, expected_bm)
            dataset_summary["benchmark"] = bm_info
            if expected_bm and not bm_info["present"]:
                warnings.append(f"benchmark {expected_bm} missing on latest frame")
            elif bm_info["stale"]:
                warnings.append(f"benchmark {bm_info['symbol']} is STALE (as_of={bm_info['as_of']})")

            entries = _collect_symbol_entries(last_frame)
            total_syms = len(entries)
            stale_syms = sum(1 for e in entries if _is_stale_entry(e))
            null_cells = 0
            total_cells = 0
            for e in entries:
                nc, tc = _count_null_horizons(e)
                null_cells += nc
                total_cells += tc

            stale_ratio = (stale_syms / total_syms) if total_syms > 0 else 1.0
            dataset_summary.update(
                {
                    "total_symbols": total_syms,
                    "stale_count": stale_syms,
                    "stale_ratio": round(stale_ratio, 4),
                    "null_horizon_cells": null_cells,
                    "total_horizon_cells": total_cells,
                }
            )

            if total_syms == 0:
                warnings.append("latest frame has 0 symbol entries")
            elif stale_ratio >= 1.0:
                warnings.append(f"ALL symbols STALE ({stale_syms}/{total_syms})")
            elif stale_ratio > max_stale_ratio:
                warnings.append(f"STALE ratio exceeded ({stale_syms}/{total_syms} > {max_stale_ratio})")

            if total_cells > 0 and null_cells == total_cells:
                warnings.append("all horizon metric cells on latest frame are null")

            arch_latest = dataset_summary["latest_archive_date"]
            if arch_latest and latest_date and arch_latest != str(latest_date):
                warnings.append(f"archive/dataset date mismatch: archive={arch_latest}, latest={latest_date}")

    if errors:
        exit_code = 1
        status = "FAIL"
    elif warnings:
        exit_code = 2
        status = "WARN"
    else:
        exit_code = 0
        status = "PASS"

    summary = {
        "target": target_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "exit_code": exit_code,
        "errors": errors,
        "warnings": warnings,
        "dataset": dataset_summary,
        "html": {
            "path": str(html_path),
            "total_lines": html_report.get("total_lines", 0),
            "inline_script_lines": html_report.get("inline_script_lines", 0),
            "missing_required_ids": html_report.get("missing_required_ids", []),
            "duplicate_ids": html_report.get("duplicate_ids", []),
            "risk_hit_count": len(html_report.get("risk_hits", [])),
        },
    }

    bm = dataset_summary["benchmark"]
    md_lines = [
        f"# Validation Summary (`{target_name}`): **{status}**",
        "",
        "| Check | Value |",
        "| :--- | :--- |",
        f"| Dataset JSON valid | `{dataset_summary['valid_json']}` |",
        f"| Frames | `{dataset_summary['frame_count']}` |",
        f"| Latest date | `{dataset_summary['latest_date']}` |",
        f"| Latest archive | `{dataset_summary['latest_archive_date']}` |",
        f"| Benchmark | `{bm['symbol']}` (as_of=`{bm['as_of']}`, stale=`{bm['stale']}`) |",
        f"| STALE symbols | `{dataset_summary['stale_count']}/{dataset_summary['total_symbols']}` ({dataset_summary['stale_ratio']}) |",
        f"| Null horizon cells | `{dataset_summary['null_horizon_cells']}/{dataset_summary['total_horizon_cells']}` |",
        f"| HTML lines / script | `{summary['html']['total_lines']}` / `{summary['html']['inline_script_lines']}` |",
        f"| HTML risk hits | `{summary['html']['risk_hit_count']}` |",
        "",
        "## Errors",
    ]
    md_lines.extend([f"- {e}" for e in errors] or ["- None"])
    md_lines.append("")
    md_lines.append("## Warnings")
    md_lines.extend([f"- {w}" for w in warnings] or ["- None"])

    return exit_code, summary, "\n".join(md_lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate heatmap dataset and HTML.")
    parser.add_argument("--target", required=True)
    parser.add_argument("--config", type=Path, default=Path("scripts/targets.json"))
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--summary-md", type=Path, required=True)
    parser.add_argument("--strict-warn", action="store_true", help="Treat WARN (exit 2) as FAIL (exit 1).")
    args = parser.parse_args()

    ok, cfg_all, err = _load_json(args.config)
    if not ok or not isinstance(cfg_all, dict) or args.target not in cfg_all:
        msg = err or f"target not found in config: {args.target}"
        print(msg, file=sys.stderr)
        return 1

    exit_code, summary, md = validate_target(args.target, cfg_all[args.target])

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_md.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.summary_md.write_text(md, encoding="utf-8")

    print(f"[{summary['status']}] target={args.target} errors={len(summary['errors'])} warnings={len(summary['warnings'])}")
    if exit_code == 2 and args.strict_warn:
        return 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

