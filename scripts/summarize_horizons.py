#!/usr/bin/env python3
"""3D / 5D / 20D の metrics_*.json 集約および v3 観測サマリー生成スクリプト."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("summarize_horizons")

DEFAULT_HORIZONS = [3, 5, 20]
V3_HORIZONS = [1, 3, 5, 20]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate 3D/5D/20D metrics JSON files into a single summary."
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("artifacts/models"),
        help="Base directory containing {horizon}d/metrics_{horizon}d.json.",
    )
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=DEFAULT_HORIZONS,
        help="Horizons to summarize (default: 3 5 20).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/models/summary_horizons.json"),
        help="Output path for aggregated summary JSON.",
    )
    parser.add_argument(
        "--hit-rate-threshold",
        type=float,
        default=0.5,
        help="Minimum hit_rate per horizon to qualify for confluence candidates.",
    )
    parser.add_argument(
        "--v3-dir",
        type=Path,
        default=None,
        help="Optional directory containing v3_walkforward_{1,3,5,20}d.json.",
    )
    parser.add_argument(
        "--continuity-report",
        type=Path,
        default=None,
        help="Optional path to v3_continuity_report.json.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=None,
        help="Optional path to v3_manifest.json.",
    )
    parser.add_argument(
        "--observation-output",
        type=Path,
        default=None,
        help="Optional output path for UI v3 observation summary JSON (e.g. data/v3_observation_summary.json).",
    )
    return parser.parse_args(argv)


def _read_json_if_exists(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists() or path.stat().st_size == 0:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception as exc:
        LOGGER.warning("Failed to parse JSON (%s): %s", path, exc)
        return None


def load_horizon_metrics(models_dir: Path, horizon: int) -> dict[str, Any]:
    name = f"{horizon}d"
    metrics_path = models_dir / name / f"metrics_{name}.json"
    if not metrics_path.exists():
        LOGGER.warning("Metrics file not found: %s", metrics_path)
        return {
            "horizon": name,
            "available": False,
            "metrics_path": str(metrics_path),
            "quality_gate_passed": False,
            "samples": 0,
            "folds": 0,
            "overall_rmse": None,
            "overall_hit_rate": None,
            "per_ticker": {},
        }

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    gate = data.get("quality_gate", {})
    wf = data.get("walk_forward", {})

    return {
        "horizon": name,
        "available": True,
        "metrics_path": str(metrics_path),
        "quality_gate_passed": bool(gate.get("passed", False)),
        "quality_gate_reasons": list(gate.get("reasons", [])),
        "samples": int(gate.get("samples", 0)),
        "folds": int(wf.get("folds", 0)),
        "overall_rmse": wf.get("overall_rmse"),
        "overall_hit_rate": wf.get("overall_hit_rate"),
        "per_ticker": wf.get("per_ticker", {}),
        "generated_at_utc": data.get("generated_at_utc"),
    }


def extract_confluence_tickers(
    horizon_summaries: list[dict[str, Any]],
    hit_rate_threshold: float,
) -> list[dict[str, Any]]:
    """全ホライゾンでゲート通過かつ hit_rate > threshold のティッカーを抽出."""
    if not horizon_summaries:
        return []
    if not all(h["available"] and h["quality_gate_passed"] for h in horizon_summaries):
        return []

    ticker_sets = [set(h["per_ticker"].keys()) for h in horizon_summaries]
    common_tickers = sorted(set.intersection(*ticker_sets)) if ticker_sets else []

    candidates: list[dict[str, Any]] = []
    for ticker in common_tickers:
        details: dict[str, Any] = {}
        qualifies = True
        hit_rates: list[float] = []

        for h in horizon_summaries:
            stat = h["per_ticker"].get(ticker, {})
            hr = stat.get("hit_rate")
            rmse = stat.get("rmse")
            count = stat.get("count", 0)
            if hr is None or float(hr) <= hit_rate_threshold:
                qualifies = False
                break
            hit_rates.append(float(hr))
            details[h["horizon"]] = {
                "hit_rate": float(hr),
                "rmse": rmse,
                "count": int(count),
            }

        if qualifies and hit_rates:
            candidates.append(
                {
                    "ticker": ticker,
                    "avg_hit_rate": round(sum(hit_rates) / len(hit_rates), 6),
                    "horizons": details,
                }
            )

    candidates.sort(key=lambda x: x["avg_hit_rate"], reverse=True)
    return candidates


def _find_v3_horizon_file(v3_dir: Path, horizon: int) -> dict[str, Any] | None:
    direct = _read_json_if_exists(v3_dir / f"v3_walkforward_{horizon}d.json")
    if direct is not None:
        return direct
    for sub in sorted(v3_dir.glob("v3-staging-manifest-*")):
        if not sub.is_dir():
            continue
        candidate = _read_json_if_exists(sub / f"v3_walkforward_{horizon}d.json")
        if candidate is not None:
            return candidate
    return None


def _classify_v3_status(horizon: int, wf: dict[str, Any] | None, baseline_entry: dict[str, Any] | None) -> tuple[str, str]:
    if not wf or int(wf.get("folds_count") or 0) <= 0:
        return "MISSING", "v3ウォークフォワード成果物なし"
    corr = wf.get("overall_corr")
    hit = wf.get("overall_hit_rate")
    base_warn = bool(baseline_entry and baseline_entry.get("available") and not baseline_entry.get("quality_gate_passed"))

    if base_warn:
        return "WARN", "ベースライン品質ゲート警告あり（観測のみ）"
    if horizon == 5 and (corr is None or float(corr) >= 0.15) and (hit is None or float(hit) >= 0.52):
        return "PRIMARY", "v3主観測レーン"
    if corr is not None and float(corr) < 0.08:
        return "OBSERVE_ONLY", "低相関のため本番シグナル未昇格"
    return "OBSERVE_ONLY", "観測レーン（参考表示）"


def build_v3_observation_summary(
    v3_dir: Path | None,
    continuity_report_path: Path | None,
    manifest_path: Path | None,
    baseline_horizons: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    continuity = _read_json_if_exists(continuity_report_path)
    manifest = _read_json_if_exists(manifest_path)

    if continuity is None and v3_dir is not None and v3_dir.exists():
        continuity = _read_json_if_exists(v3_dir / "v3_continuity_report.json")
        if continuity is None:
            for sub in sorted(v3_dir.glob("v3-staging-manifest-*")):
                continuity = _read_json_if_exists(sub / "v3_continuity_report.json")
                if continuity is not None:
                    break

    if manifest is None and v3_dir is not None and v3_dir.exists():
        manifest = _read_json_if_exists(v3_dir / "v3_manifest.json")
        if manifest is None:
            for sub in sorted(v3_dir.glob("v3-staging-manifest-*")):
                manifest = _read_json_if_exists(sub / "v3_manifest.json")
                if manifest is not None:
                    break

    boundary_info = (continuity or {}).get("boundary_continuity") or {}
    outliers = boundary_info.get("outlier_ratio_tickers") or []
    if not outliers and isinstance(manifest, dict):
        wf_map = manifest.get("v3_walkforward") or {}
        for h_key in ("5d", "3d", "20d", "1d"):
            blk = wf_map.get(h_key) or {}
            if blk.get("excluded_outlier_tickers"):
                outliers = blk["excluded_outlier_tickers"]
                break

    horizons_out: dict[str, Any] = {}
    for h in V3_HORIZONS:
        key = f"{h}D"
        wf = _find_v3_horizon_file(v3_dir, h) if v3_dir is not None else None
        base_entry = baseline_horizons.get(f"{h}d")
        status, note = _classify_v3_status(h, wf, base_entry)

        if wf:
            horizons_out[key] = {
                "status": status,
                "available": True,
                "folds": int(wf.get("folds_count") or 0),
                "corr": wf.get("overall_corr"),
                "hit_rate": wf.get("overall_hit_rate"),
                "hit_rate_abs_ref": wf.get("overall_hit_rate_abs_ref"),
                "rmse": wf.get("overall_rmse"),
                "median_alpha": wf.get("median_alpha"),
                "date_range": wf.get("date_range"),
                "note": note,
            }
        else:
            horizons_out[key] = {
                "status": status,
                "available": False,
                "folds": 0,
                "corr": None,
                "hit_rate": None,
                "hit_rate_abs_ref": None,
                "rmse": None,
                "median_alpha": None,
                "date_range": None,
                "note": note,
            }

    return {
        "schema_version": "1.0.0",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "data_boundary": "2026-10-03",
        "outlier_ratio_tickers": [str(t) for t in outliers],
        "continuity": {
            "ratio_1306": boundary_info.get("ratio_1306"),
            "median_ratio": boundary_info.get("median_ratio"),
            "merged_range": (continuity or {}).get("merged_range"),
        },
        "horizons": horizons_out,
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)

    summaries = [load_horizon_metrics(args.models_dir, h) for h in args.horizons]
    confluence = extract_confluence_tickers(summaries, args.hit_rate_threshold)

    horizons_map = {
        s["horizon"]: {k: v for k, v in s.items() if k != "per_ticker"}
        for s in summaries
    }
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hit_rate_threshold": args.hit_rate_threshold,
        "horizons": horizons_map,
        "confluence_candidates": confluence,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    LOGGER.info(
        "Wrote %s (horizons=%s, confluence_count=%d)",
        args.output,
        [s["horizon"] for s in summaries],
        len(confluence),
    )

    if args.observation_output is not None:
        obs_payload = build_v3_observation_summary(
            v3_dir=args.v3_dir,
            continuity_report_path=args.continuity_report,
            manifest_path=args.manifest_path,
            baseline_horizons=horizons_map,
        )
        args.observation_output.parent.mkdir(parents=True, exist_ok=True)
        args.observation_output.write_text(
            json.dumps(obs_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        LOGGER.info("Wrote %s", args.observation_output)

    return 0


if __name__ == "__main__":
    sys.exit(main())
