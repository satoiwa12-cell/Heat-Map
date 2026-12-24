from __future__ import annotations

import math
from typing import Dict
import pandas as pd

HORIZON_WINDOWS: Dict[str, int] = {
    "1D": 1,
    "3D": 3,
    "5D": 5,
    "20D": 20,
}


def compute_returns_and_rs(
    close_df: pd.DataFrame,
    benchmark_ticker: str = "1306.T",
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Compute period returns (Ret) and simple diff RS vs benchmark."""
    if benchmark_ticker not in close_df.columns:
        raise KeyError(f"Benchmark ticker not found in close_df: {benchmark_ticker}")

    close_clean = close_df.sort_index().astype(float)
    bm_close = close_clean[benchmark_ticker]

    outputs: Dict[str, Dict[str, pd.DataFrame]] = {}
    for horizon, window in HORIZON_WINDOWS.items():
        ret_df = close_clean.pct_change(window, fill_method=None)
        bm_ret = bm_close.pct_change(window, fill_method=None)
        rs_df = ret_df.sub(bm_ret, axis=0)
        rs_df[benchmark_ticker] = 0.0
        outputs[horizon] = {"ret": ret_df, "rs": rs_df}

    return outputs


def compute_turnover_ratio(
    turnover_df: pd.DataFrame,
    window: int = 20,
) -> pd.DataFrame:
    """Compute turnover ratio against t-1 rolling mean to avoid self-inflation."""
    turnover_clean = turnover_df.sort_index().astype(float)
    min_periods = max(5, window // 2)
    baseline = turnover_clean.rolling(window=window, min_periods=min_periods).mean().shift(1)
    ratio = turnover_clean.div(baseline)
    return ratio.replace([math.inf, -math.inf], float("nan"))
