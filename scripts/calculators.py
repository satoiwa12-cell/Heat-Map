from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Mapping, Tuple
import numpy as np
import pandas as pd

HORIZON_WINDOWS: Dict[str, int] = {
    "1D": 1,
    "3D": 3,
    "5D": 5,
    "20D": 20,
}


@dataclass(frozen=True)
class BasketResult:
    close: pd.Series
    turnover: pd.Series
    valid_counts: pd.Series
    coverage_ratio: pd.Series
    turnover_coverage_ratio: pd.Series
    quality_flags: dict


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
        valid_bm = bm_ret.notna()
        rs_df.loc[valid_bm, benchmark_ticker] = 0.0
        rs_df.loc[~valid_bm, benchmark_ticker] = float("nan")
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


def synthesize_basket_series(
    close_df: pd.DataFrame,
    turnover_df: pd.DataFrame,
    weights: Mapping[str, float],
    min_constituents: int = 3,
    base_level: float = 100.0,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Synthesize basket close and summed turnover with per-day weight renormalization."""
    index = pd.DatetimeIndex(close_df.index).sort_values()
    if not weights:
        empty_nan = pd.Series(np.nan, index=index, dtype=float)
        empty_cnt = pd.Series(0, index=index, dtype=int)
        return empty_nan, empty_nan.copy(), empty_cnt

    raw_weights = pd.Series({str(k): float(v) for k, v in weights.items()}, dtype=float)
    raw_weights = raw_weights[raw_weights > 0.0]
    if raw_weights.empty:
        empty_nan = pd.Series(np.nan, index=index, dtype=float)
        empty_cnt = pd.Series(0, index=index, dtype=int)
        return empty_nan, empty_nan.copy(), empty_cnt

    aligned_close = close_df.reindex(index)
    aligned_turnover = turnover_df.reindex(index)

    present_cols = [t for t in raw_weights.index if t in aligned_close.columns]
    if not present_cols:
        empty_nan = pd.Series(np.nan, index=index, dtype=float)
        empty_cnt = pd.Series(0, index=index, dtype=int)
        return empty_nan, empty_nan.copy(), empty_cnt

    w_sub = raw_weights[present_cols]
    c_sub = aligned_close[present_cols].astype(float)
    ret_sub = c_sub.pct_change(1, fill_method=None)

    valid_mask = ret_sub.notna()
    valid_counts = valid_mask.sum(axis=1).astype(int)

    w_matrix = pd.DataFrame(
        np.where(valid_mask.to_numpy(), w_sub.to_numpy()[None, :], 0.0),
        index=index,
        columns=present_cols,
    )
    w_sum = w_matrix.sum(axis=1)
    norm_w = w_matrix.div(w_sum.replace(0.0, np.nan), axis=0)

    basket_ret = ret_sub.fillna(0.0).mul(norm_w.fillna(0.0)).sum(axis=1)
    enough = valid_counts >= int(min_constituents)
    basket_ret = basket_ret.where(enough, np.nan)

    # First valid observation seeds base_level; subsequent valid days compound.
    basket_close = pd.Series(np.nan, index=index, dtype=float)
    first_valid_pos = None
    for pos in range(len(index)):
        if pd.notna(basket_ret.iloc[pos]):
            first_valid_pos = pos
            break

    if first_valid_pos is not None:
        running = float(base_level)
        basket_close.iloc[first_valid_pos] = running
        for pos in range(first_valid_pos + 1, len(index)):
            r = basket_ret.iloc[pos]
            if pd.notna(r):
                running = running * (1.0 + float(r))
                basket_close.iloc[pos] = running
            else:
                basket_close.iloc[pos] = np.nan

    t_cols = [t for t in present_cols if t in aligned_turnover.columns]
    if t_cols:
        t_sub = aligned_turnover[t_cols].astype(float)
        t_valid_cnt = t_sub.notna().sum(axis=1)
        basket_turnover = t_sub.sum(axis=1, min_count=1).where(
            t_valid_cnt >= int(min_constituents), np.nan
        )
    else:
        basket_turnover = pd.Series(np.nan, index=index, dtype=float)

    return basket_close, basket_turnover, valid_counts


def calc_coverage_ratio(valid_count: int, total_count: int) -> float:
    if total_count <= 0:
        return 0.0
    ratio = float(valid_count) / float(total_count)
    return max(0.0, min(1.0, ratio))


def calc_rs_safe(
    ret,
    bm_ret,
    bm_status: str,
    allow_carry_audit: bool = False,
    bm_carry_ret=None,
):
    if ret is None or not math.isfinite(float(ret)):
        return None, "MISSING_RET"
    if bm_status == "OK" and bm_ret is not None and math.isfinite(float(bm_ret)):
        return round(float(ret) - float(bm_ret), 6), "BM_EXACT"
    if allow_carry_audit and bm_carry_ret is not None and math.isfinite(float(bm_carry_ret)):
        return None, "BM_CARRY_AUDIT_ONLY"
    return None, f"BM_{bm_status}"


def synthesize_basket_series_v2(
    close_df: pd.DataFrame,
    turnover_df: pd.DataFrame,
    weights: dict,
    min_constituents: int = 3,
    min_coverage: float = 0.60,
    min_turnover_coverage: float = 0.50,
    base_level: float = 100.0,
) -> BasketResult:
    """Audit-oriented basket synthesizer with explicit coverage and carry flags."""
    index = pd.DatetimeIndex(close_df.index)
    tickers = [str(t) for t in weights.keys() if str(t) in close_df.columns]
    total_cnt = len(weights)

    aligned_close = close_df.reindex(index)
    aligned_turnover = turnover_df.reindex(index)
    ret_df = (
        aligned_close[tickers].pct_change(fill_method=None)
        if tickers
        else pd.DataFrame(index=index)
    )

    out_close = pd.Series(index=index, dtype="float64")
    out_turnover = pd.Series(index=index, dtype="float64")
    out_valid_cnt = pd.Series(0, index=index, dtype="int64")
    out_cov = pd.Series(index=index, dtype="float64")
    out_to_cov = pd.Series(index=index, dtype="float64")
    quality_flags = {}

    prev_close = float(base_level)
    for i, dt in enumerate(index):
        flags = []
        if total_cnt == 0 or not tickers:
            out_valid_cnt.iloc[i] = 0
            out_cov.iloc[i] = 0.0
            out_to_cov.iloc[i] = 0.0
            out_close.iloc[i] = prev_close
            out_turnover.iloc[i] = float("nan")
            quality_flags[str(dt)] = ["EMPTY_BASKET", "LOW_COVERAGE"]
            continue

        if i == 0:
            valid_px = [
                t
                for t in tickers
                if pd.notna(aligned_close.loc[dt, t])
                and math.isfinite(float(aligned_close.loc[dt, t]))
                and float(aligned_close.loc[dt, t]) > 0.0
            ]
            cnt = len(valid_px)
            cov = calc_coverage_ratio(cnt, total_cnt)
            out_valid_cnt.iloc[i] = cnt
            out_cov.iloc[i] = cov
            out_close.iloc[i] = prev_close
        else:
            row_ret = ret_df.loc[dt]
            active = {
                t: float(weights[t])
                for t in tickers
                if pd.notna(row_ret[t]) and math.isfinite(float(row_ret[t]))
            }
            cnt = len(active)
            cov = calc_coverage_ratio(cnt, total_cnt)
            out_valid_cnt.iloc[i] = cnt
            out_cov.iloc[i] = cov

            w_sum = sum(active.values())
            if cnt < min_constituents or w_sum <= 0.0:
                flags.append("INSUFFICIENT_CONSTITUENTS")
                out_close.iloc[i] = prev_close
            else:
                port_ret = sum((w / w_sum) * float(row_ret[t]) for t, w in active.items())
                prev_close = prev_close * (1.0 + port_ret)
                out_close.iloc[i] = prev_close

        to_cols = [t for t in tickers if t in aligned_turnover.columns]
        valid_to = [
            float(aligned_turnover.loc[dt, t])
            for t in to_cols
            if pd.notna(aligned_turnover.loc[dt, t])
            and math.isfinite(float(aligned_turnover.loc[dt, t]))
        ]
        to_cov = calc_coverage_ratio(len(valid_to), total_cnt)
        out_to_cov.iloc[i] = to_cov
        out_turnover.iloc[i] = sum(valid_to) if valid_to else float("nan")

        if cov < min_coverage:
            flags.append("LOW_COVERAGE")
        if to_cov < min_turnover_coverage:
            flags.append("LOW_TURNOVER_COVERAGE")

        quality_flags[str(dt)] = flags

    return BasketResult(
        close=out_close,
        turnover=out_turnover,
        valid_counts=out_valid_cnt,
        coverage_ratio=out_cov,
        turnover_coverage_ratio=out_to_cov,
        quality_flags=quality_flags,
    )
