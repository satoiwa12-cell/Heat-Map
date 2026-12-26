#!/usr/bin/env python3
"""3D / 5D / 20D の metrics_*.json を1枚の比較サマリーJSONへ集約するスクリプト."""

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
    return parser.parse_args(argv)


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


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)

    summaries = [load_horizon_metrics(args.models_dir, h) for h in args.horizons]
    confluence = extract_confluence_tickers(summaries, args.hit_rate_threshold)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hit_rate_threshold": args.hit_rate_threshold,
        "horizons": {
            s["horizon"]: {k: v for k, v in s.items() if k != "per_ticker"}
            for s in summaries
        },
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
    return 0


if __name__ == "__main__":
    sys.exit(main())

