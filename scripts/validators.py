from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import pandas as pd

DEFAULT_THRESHOLDS: Dict[str, float] = {
    "ETF": 1.2,
    "PX": 1.5,
    "TH": 1.2,
}

DEFAULT_LOW_LIQUIDITY_JPY: Dict[str, float] = {
    "ETF": 30_000_000.0,
    "PX": 20_000_000.0,
    "TH": 20_000_000.0,
    "BM": 1_000_000_000.0,
}


def resolve_low_liquidity_jpy(src: Optional[str]) -> float:
    key = (src or "").upper()
    return DEFAULT_LOW_LIQUIDITY_JPY.get(key, 100_000_000.0)


def is_valid_number(value: Optional[float]) -> bool:
    return value is not None and isinstance(value, (int, float)) and math.isfinite(value)


def compute_lag_bdays(
    trading_index: pd.DatetimeIndex,
    calendar_as_of: pd.Timestamp,
    ticker_last_date: Optional[pd.Timestamp],
) -> Tuple[int, bool]:
    """Return (lag_bdays, is_missing)."""
    if ticker_last_date is None or pd.isna(ticker_last_date):
        return 0, True
    if ticker_last_date >= calendar_as_of:
        return 0, False
    lag = int(((trading_index > ticker_last_date) & (trading_index <= calendar_as_of)).sum())
    return max(0, lag), False


def build_flags(
    is_missing: bool,
    lag_bdays: int,
    stale_threshold_bdays: int = 1,
    is_div_day: bool = False,
    is_earn_day: bool = False,
    turnover_jpy: Optional[float] = None,
    low_liquidity_jpy: float = 100_000_000.0,
) -> List[str]:
    flags: List[str] = []
    if is_missing:
        flags.append("MISSING")
    if lag_bdays >= stale_threshold_bdays:
        flags.append("STALE")
    if is_div_day:
        flags.append("DIV")
    if is_earn_day:
        flags.append("EARN")
    if is_valid_number(turnover_jpy) and turnover_jpy < low_liquidity_jpy:
        flags.append("LOW")
    return flags


def classify_signal(
    ticker: str,
    benchmark_ticker: str,
    ret: Optional[float],
    rs: Optional[float],
    vol_ratio: Optional[float],
    threshold: float,
    flags: List[str],
    is_missing: bool = False,
) -> str:
    if is_missing:
        return "NONE"
    if "DIV" in flags or "MISSING" in flags:
        return "NONE"
    if not (is_valid_number(ret) and is_valid_number(rs) and is_valid_number(vol_ratio)):
        return "NONE"
    if vol_ratio < threshold:
        return "NONE"

    if ticker == benchmark_ticker:
        if ret > 0.005:
            return "BUY"
        if ret < -0.005:
            return "SELL"
        return "NONE"

    if rs > 0.005 and ret > 0:
        return "BUY"
    if rs < -0.005 and ret < 0:
        return "SELL"
    return "NONE"


def classify_bm_status(
    frame_date: str,
    as_of: Optional[str],
    lag_bdays: Optional[int],
    flags: Optional[List[str]],
    has_ret_1d: bool,
) -> str:
    flag_set = {str(f).upper() for f in (flags or [])}
    lag = 0 if lag_bdays is None else int(lag_bdays)
    if not as_of or "MISSING" in flag_set or not has_ret_1d:
        return "MISSING"
    if "STALE" in flag_set or lag >= 1 or str(as_of) != str(frame_date):
        return "STALE"
    return "OK"


def classify_tile_status(
    frame_date: str,
    as_of: Optional[str],
    lag_bdays: Optional[int],
    flags: Optional[List[str]],
    has_any_ret: bool,
) -> str:
    flag_set = {str(f).upper() for f in (flags or [])}
    lag = 0 if lag_bdays is None else int(lag_bdays)
    if not as_of or "MISSING" in flag_set or not has_any_ret:
        return "MISSING"
    if "STALE" in flag_set or lag >= 1 or str(as_of) != str(frame_date):
        return "STALE"
    return "OK"


def evaluate_frame_quality(frame: dict, min_tile_coverage_20d: float = 0.80) -> dict:
    frame_date = str(frame.get("date", ""))
    tiles = frame.get("tiles", [])

    bm_tile = next((t for t in tiles if t.get("ticker") == "1306.T"), None)
        if bm_tile is None and isinstance(frame.get("benchmark"), dict):
        bm_tile = frame["benchmark"]
    bm_horizons = (bm_tile or {}).get("horizons", {})
    bm_has_1d = is_valid_number((bm_horizons.get("1D") or {}).get("ret"))

    bm_status = classify_bm_status(
        frame_date=frame_date,
        as_of=(bm_tile or {}).get("as_of"),
        lag_bdays=(bm_tile or {}).get("lag_bdays"),
        flags=(bm_tile or {}).get("flags"),
        has_ret_1d=bm_has_1d,
    )

    valid_tiles = 0
    low_cov_tiles = 0
    vol_ratio_identical_count = 0

    for tile in tiles:
        horizons = tile.get("horizons", {})
        has_any_ret = any(
            is_valid_number((horizons.get(h) or {}).get("ret"))
            for h in ("1D", "3D", "5D", "20D")
        )
        t_status = classify_tile_status(
            frame_date=frame_date,
            as_of=tile.get("as_of"),
            lag_bdays=tile.get("lag_bdays"),
            flags=tile.get("flags"),
            has_any_ret=has_any_ret,
        )
        raw_cov = tile.get("coverage_ratio")
        cov = float(raw_cov) if is_valid_number(raw_cov) else (1.0 if t_status != "MISSING" else 0.0)
        tile["tile_status"] = t_status
        tile["coverage_ratio"] = round(max(0.0, min(1.0, cov)), 4)

        if t_status == "OK":
            valid_tiles += 1
        if tile["coverage_ratio"] < min_tile_coverage_20d:
            low_cov_tiles += 1

        vrs = [
            (horizons.get(h) or {}).get("vol_ratio")
            for h in ("1D", "3D", "5D", "20D")
            if is_valid_number((horizons.get(h) or {}).get("vol_ratio"))
        ]
        if len(vrs) >= 2 and len(set(vrs)) == 1:
            vol_ratio_identical_count += 1

    tile_total = len(tiles)
    frame_cov = round(valid_tiles / tile_total, 4) if tile_total else 0.0
    excluded_for_training = (bm_status != "OK") or (frame_cov < min_tile_coverage_20d)

    quality = {
        "bm_ticker": "1306.T",
        "bm_status": bm_status,
        "bm_has_ret_1d": bm_has_1d,
        "valid_tile_count": valid_tiles,
        "total_tile_count": tile_total,
        "frame_coverage_ratio": frame_cov,
        "low_coverage_tile_count": low_cov_tiles,
        "vol_ratio_identical_tile_count": vol_ratio_identical_count,
        "excluded_for_training": excluded_for_training,
    }
    frame["quality"] = quality
    return quality


def build_quality_summary(frames: List[dict]) -> dict:
    rows = [evaluate_frame_quality(f) for f in frames]
    bm_counts = {"OK": 0, "STALE": 0, "MISSING": 0}
    excluded_dates: List[str] = []

    for frame, q in zip(frames, rows):
        status = q["bm_status"]
        bm_counts[status] = bm_counts.get(status, 0) + 1
        if q["excluded_for_training"]:
            excluded_dates.append(str(frame.get("date", "")))

    return {
        "frame_count": len(frames),
        "bm_status_counts": bm_counts,
        "excluded_for_training_count": len(excluded_dates),
        "excluded_dates": excluded_dates,
        "vol_ratio_note": "1D/3D/5D/20D同値検出あり。学習時は日次共通特徴量として扱うこと。",
    }
