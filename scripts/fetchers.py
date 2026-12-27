from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Dict, Iterable, List, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
USER_AGENT = "Mozilla/5.0 (compatible; SectorHeatmapFetcher/1.0)"


@dataclass
class FetchResult:
    close_df: pd.DataFrame
    turnover_df: pd.DataFrame
    meta: Dict[str, Dict[str, object]] = field(default_factory=dict)


def estimate_turnover_from_ohlcv(df: pd.DataFrame) -> pd.Series:
    """Estimate turnover (JPY) as Close * Volume when explicit turnover is unavailable."""
    if df.empty or "close" not in df.columns or "volume" not in df.columns:
        return pd.Series(dtype=float)
    close = pd.to_numeric(df["close"], errors="coerce")
    volume = pd.to_numeric(df["volume"], errors="coerce")
    proxy = close * volume
    proxy = proxy.where(np.isfinite(proxy) & (proxy > 0), np.nan)
    return proxy


def _read_ticker_cache(cache_dir: Optional[Path], ticker: str) -> Optional[pd.DataFrame]:
    if cache_dir is None:
        return None
    path = cache_dir / f"{ticker}.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("rows") or []
        if not rows:
            return None
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        df = df.set_index("date").sort_index()
        return df[~df.index.duplicated(keep="last")]
    except Exception:
        return None


def _write_ticker_cache(cache_dir: Optional[Path], ticker: str, df: pd.DataFrame) -> None:
    if cache_dir is None or df.empty:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    records = [
        {
            "date": idx.strftime("%Y-%m-%d"),
            "close": None if pd.isna(row.get("close")) else float(row["close"]),
            "volume": None if pd.isna(row.get("volume")) else float(row["volume"]),
            "turnover": None if pd.isna(row.get("turnover")) else float(row["turnover"]),
        }
        for idx, row in df.iterrows()
    ]
    payload = {
        "ticker": ticker,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "rows": records[-240:],
    }
    (cache_dir / f"{ticker}.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )


def fetch_single_ticker_chart(
    ticker: str,
    range_days: int = 120,
    timeout_sec: int = 15,
    retries: int = 2,
) -> pd.DataFrame:
    """Fetch OHLCV series for one ticker from Yahoo chart API."""
    range_param = f"{max(30, range_days)}d"
    url = f"{YAHOO_CHART_URL.format(ticker=ticker)}?range={range_param}&interval=1d&includePrePost=false"

    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            with urlopen(req, timeout=timeout_sec) as resp:
                raw = json.loads(resp.read().decode("utf-8"))

            result = (raw.get("chart") or {}).get("result") or []
            if not result:
                raise ValueError(f"Empty chart result for {ticker}")

            entry = result[0]
            timestamps = entry.get("timestamp") or []
            quote = ((entry.get("indicators") or {}).get("quote") or [{}])[0]
            closes = quote.get("close") or []
            volumes = quote.get("volume") or []

            if not timestamps or not closes:
                raise ValueError(f"Missing timestamps/closes for {ticker}")

            idx = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("Asia/Tokyo").tz_localize(None).normalize()
            df = pd.DataFrame(
                {
                    "close": pd.to_numeric(pd.Series(closes, index=idx), errors="coerce"),
                    "volume": pd.to_numeric(pd.Series(volumes, index=idx), errors="coerce"),
                },
                index=idx,
            )
            df = df[~df.index.duplicated(keep="last")].sort_index()
            df["turnover"] = estimate_turnover_from_ohlcv(df)
            return df
        except (HTTPError, URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(0.6 * (2 ** attempt))

    raise RuntimeError(f"Failed to fetch {ticker}: {last_err}")


def load_optional_turnover_csv(turnover_csv: Optional[Path]) -> Optional[pd.DataFrame]:
    if turnover_csv is None or not turnover_csv.exists():
        return None
    df = pd.read_csv(turnover_csv, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df.sort_index()


def fetch_market_data(
    tickers: Iterable[str],
    lookback_days: int = 120,
    cache_dir: Optional[Path] = Path("data/cache"),
    turnover_override_csv: Optional[Path] = None,
    timeout_sec: int = 15,
    polite_delay_sec: float = 0.15,
) -> FetchResult:
    """Fetch close & turnover matrices per ticker with cache fallback and proxy calculation."""
    ticker_list = list(dict.fromkeys(str(t) for t in tickers))
    override_df = load_optional_turnover_csv(turnover_override_csv)

    series_map: Dict[str, pd.DataFrame] = {}
    meta: Dict[str, Dict[str, object]] = {}

    for i, ticker in enumerate(ticker_list):
        if i > 0 and polite_delay_sec > 0:
            time.sleep(polite_delay_sec)

        try:
            df = fetch_single_ticker_chart(ticker=ticker, range_days=lookback_days, timeout_sec=timeout_sec)
            _write_ticker_cache(cache_dir, ticker, df)
            series_map[ticker] = df
            meta[ticker] = {
                "source": "yahoo_chart",
                "turnover_source": "proxy_close_volume",
                "last_date": df.dropna(subset=["close"]).index[-1].strftime("%Y-%m-%d") if not df.dropna(subset=["close"]).empty else None,
            }
        except Exception as exc:
            cached = _read_ticker_cache(cache_dir, ticker)
            if cached is not None and not cached.empty:
                series_map[ticker] = cached
                meta[ticker] = {
                    "source": "cache_fallback",
                    "turnover_source": "proxy_close_volume",
                    "error": str(exc),
                    "last_date": cached.dropna(subset=["close"]).index[-1].strftime("%Y-%m-%d") if not cached.dropna(subset=["close"]).empty else None,
                }
            else:
                series_map[ticker] = pd.DataFrame(columns=["close", "volume", "turnover"])
                meta[ticker] = {
                    "source": "missing",
                    "turnover_source": "none",
                    "error": str(exc),
                    "last_date": None,
                }

    all_dates = sorted(
        {dt for df in series_map.values() for dt in df.index}
        | (set(override_df.index) if override_df is not None else set())
    )
    if not all_dates:
        empty = pd.DataFrame(columns=ticker_list)
        return FetchResult(close_df=empty, turnover_df=empty, meta=meta)

    index = pd.DatetimeIndex(all_dates).sort_values()
    close_df = pd.DataFrame(index=index, columns=ticker_list, dtype=float)
    turnover_df = pd.DataFrame(index=index, columns=ticker_list, dtype=float)

    for ticker in ticker_list:
        df = series_map[ticker]
        if not df.empty:
            close_df[ticker] = df["close"].reindex(index)
            turnover_df[ticker] = df["turnover"].reindex(index)

        if override_df is not None and ticker in override_df.columns:
            override_series = pd.to_numeric(override_df[ticker].reindex(index), errors="coerce")
            has_override = override_series.notna()
            turnover_df.loc[has_override, ticker] = override_series[has_override]
            if meta[ticker]["turnover_source"] != "none":
                meta[ticker]["turnover_source"] = "override_csv"

    return FetchResult(close_df=close_df, turnover_df=turnover_df, meta=meta)
