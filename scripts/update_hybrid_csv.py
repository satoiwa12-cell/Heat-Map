#!/usr/bin/env python3
"""Merge backfill JSON 1D metrics into hybrid CSV history files.

Note: close history stores a relative return index (1.0 + ret_1d), not raw
exchange close prices. Missing values are preserved as NaN rather than masked
as flat 1.0 returns.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class UpdateResult:
    close_rows: int
    close_cols: int
    turnover_rows: int
    turnover_cols: int
    range_start: str
    range_end: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Update hybrid close/turnover CSV history from heatmap backfill JSON."
    )
    parser.add_argument(
        "--backfill-path",
        type=Path,
        default=Path("/tmp/heatmap_backfill.json"),
        help="Path to backfill JSON file.",
    )
    parser.add_argument(
        "--close-path",
        type=Path,
        default=Path("/tmp/history_close.csv"),
        help="Path to output/existing close history CSV.",
    )
    parser.add_argument(
        "--turnover-path",
        type=Path,
        default=Path("/tmp/history_turnover.csv"),
        help="Path to output/existing turnover history CSV.",
    )
    parser.add_argument(
        "--default-benchmark",
        type=str,
        default="1306.T",
        help="Fallback benchmark ticker when omitted in JSON.",
    )
    return parser.parse_args()


def _safe_float_or_nan(value: Any) -> float:
    if value is None or isinstance(value, bool):
        return float("nan")
    try:
        num = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return num if np.isfinite(num) else float("nan")


def extract_records(
    payload: dict[str, Any], default_benchmark: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    close_records: dict[str, dict[str, float]] = {}
    turn_records: dict[str, dict[str, float]] = {}

    frames = payload.get("frames") or []
    for frame in frames:
        if not isinstance(frame, dict):
            continue
        dt = frame.get("date")
        if not dt:
            continue
        dt_key = str(dt)

        benchmark = frame.get("benchmark") or {}
        bm_ticker = str(benchmark.get("ticker") or default_benchmark)
        bm_h1 = ((benchmark.get("horizons") or {}).get("1D")) or {}
        bm_ret = _safe_float_or_nan(bm_h1.get("ret"))
        bm_vol = _safe_float_or_nan(bm_h1.get("vol_ratio"))

        close_records.setdefault(dt_key, {})[bm_ticker] = (
            1.0 + bm_ret if np.isfinite(bm_ret) else float("nan")
        )
        turn_records.setdefault(dt_key, {})[bm_ticker] = bm_vol

        for tile in frame.get("tiles") or []:
            if not isinstance(tile, dict):
                continue
            ticker = tile.get("ticker")
            if not ticker:
                continue
            ticker_key = str(ticker)
            h1 = ((tile.get("horizons") or {}).get("1D")) or {}
            ret_1d = _safe_float_or_nan(h1.get("ret"))
            vol_1d = _safe_float_or_nan(h1.get("vol_ratio"))

            close_records[dt_key][ticker_key] = (
                1.0 + ret_1d if np.isfinite(ret_1d) else float("nan")
            )
            turn_records[dt_key][ticker_key] = vol_1d

    close_df = pd.DataFrame.from_dict(close_records, orient="index")
    turn_df = pd.DataFrame.from_dict(turn_records, orient="index")
    if not close_df.empty:
        close_df.index = pd.to_datetime(close_df.index)
    if not turn_df.empty:
        turn_df.index = pd.to_datetime(turn_df.index)
    return close_df, turn_df


def merge_and_save_csv(csv_path: Path, new_df: pd.DataFrame) -> pd.DataFrame:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists() and csv_path.stat().st_size > 0:
        old_df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        merged = pd.concat([old_df, new_df], axis=0)
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    else:
        merged = new_df.sort_index()
    merged.to_csv(csv_path)
    return merged


def update_hybrid_csv(
    backfill_path: Path,
    close_path: Path,
    turnover_path: Path,
    default_benchmark: str = "1306.T",
) -> UpdateResult | None:
    if not backfill_path.exists() or backfill_path.stat().st_size == 0:
        print(f"hybrid_csv skip: {backfill_path} not found")
        return None

    payload = json.loads(backfill_path.read_text(encoding="utf-8"))
    new_close, new_turn = extract_records(payload, default_benchmark=default_benchmark)

    c_df = merge_and_save_csv(close_path, new_close)
    t_df = merge_and_save_csv(turnover_path, new_turn)

    start_dt = str(c_df.index.min().date()) if not c_df.empty else "NA"
    end_dt = str(c_df.index.max().date()) if not c_df.empty else "NA"
    return UpdateResult(
        close_rows=len(c_df),
        close_cols=len(c_df.columns),
        turnover_rows=len(t_df),
        turnover_cols=len(t_df.columns),
        range_start=start_dt,
        range_end=end_dt,
    )


def main() -> int:
    args = parse_args()
    result = update_hybrid_csv(
        backfill_path=args.backfill_path,
        close_path=args.close_path,
        turnover_path=args.turnover_path,
        default_benchmark=args.default_benchmark,
    )
    if result is None:
        return 0

    print(
        f"hybrid_csv updated: close_rows={result.close_rows} close_cols={result.close_cols} "
        f"turnover_rows={result.turnover_rows} turnover_cols={result.turnover_cols} "
        f"range={result.range_start}..{result.range_end}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
