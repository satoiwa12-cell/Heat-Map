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

if __name__ == "__main__":
    import json
    from pathlib import Path

    cfg = json.loads(Path("config/pair_mapping_v1.json").read_text(encoding="utf-8"))
    ds = json.loads(Path("data/spdr_dataset_v1.json").read_text(encoding="utf-8"))
    forbidden = Path("data/heatmap_dataset_v1.json").exists()
    errs = validate_config_and_dataset(cfg, ds, forbidden_domestic_path_exists=forbidden)
    if errs:
        raise SystemExit("Contract validation failed:\n- " + "\n- ".join(errs))
    print("OK: pair_mapping_v1.json and spdr_dataset_v1.json contract verified.")
