from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date as dt_date
from pathlib import Path
from typing import Any

from scripts.market_history_fetcher import fetch_market_history_with_fallback
from scripts.series_aligner import align_series_to_calendar


@dataclass
class TickerSeries:
    ticker: str
    as_of: str | None
    lag_bdays: int | None
    closes: list[float | None]
    volumes: list[float | None]
    missing: bool = False
    corr_spy_hint: float | None = None
    corr_source: str = "missing"
    ret_space: str = "missing"  # "raw_price" | "archive_seed" | "missing"
    latest_is_ffilled: bool = False


def collect_unique_tickers(items: list[dict[str, Any]], benchmark: str = "SPY") -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()

    for ticker in [benchmark, *(str(x.get("us", "")).strip() for x in items)]:
        if not ticker or ticker in seen:
            continue
        seen.add(ticker)
        ordered.append(ticker)
    return ordered


def load_seed_dataset(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _count_business_days_between(start_iso: str | None, end_iso: str | None) -> int | None:
    if not start_iso or not end_iso:
        return None
    try:
        d0 = dt_date.fromisoformat(start_iso[:10])
        d1 = dt_date.fromisoformat(end_iso[:10])
    except ValueError:
        return None
    if d1 <= d0:
        return 0
    days = 0
    cur = d0
    while cur < d1:
        cur = dt_date.fromordinal(cur.toordinal() + 1)
        if cur.weekday() < 5:
            days += 1
    return days


def _extract_hints_by_us(seed_dataset: dict[str, Any] | None) -> dict[str, float | None]:
    hints: dict[str, float | None] = {}
    if not seed_dataset or not isinstance(seed_dataset.get("frames"), list) or not seed_dataset["frames"]:
        return hints
    latest = seed_dataset["frames"][-1]
    for tile in latest.get("tiles") or []:
        us = tile.get("us")
        if us and us not in hints and isinstance(tile.get("corr_spy"), (int, float)):
            hints[str(us)] = float(tile["corr_spy"])
    return hints


def _load_archive_series(
    archive_dir: Path,
    ticker: str,
    benchmark: str,
    *,
    corr_hint: float | None = None,
) -> TickerSeries | None:
    index_path = archive_dir / "index.json"
    if not index_path.exists():
        return None
    try:
        idx = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    entries = idx.get("entries") if isinstance(idx, dict) else None
    if not isinstance(entries, list) or not entries:
        return None

    dates: list[str] = []
    closes: list[float | None] = []
    volumes: list[float | None] = []
    last_as_of: str | None = None
    last_lag: int | None = None
    resolved_hint = 1.0 if ticker == benchmark else corr_hint

    for entry in entries[-60:]:
        fname = entry.get("file") if isinstance(entry, dict) else None
        if not fname:
            continue
        snap_path = archive_dir / str(fname)
        if not snap_path.exists():
            continue
        try:
            snap = json.loads(snap_path.read_text(encoding="utf-8"))
            frame = (snap.get("frames") or [None])[-1]
            if not isinstance(frame, dict):
                continue
            f_date = str(frame.get("date") or "").strip()
            if not f_date:
                continue

            if ticker == benchmark:
                bm = frame.get("benchmark") or {}
                h1d = (bm.get("horizons") or {}).get("1D") or {}
                ret_1d = h1d.get("ret")
                vol_r = h1d.get("vol_ratio")
                if isinstance(ret_1d, (int, float)) and math.isfinite(float(ret_1d)):
                    prev_c = closes[-1] if closes else 100.0
                    dates.append(f_date)
                    closes.append(round((prev_c or 100.0) * (1.0 + float(ret_1d)), 6))
                    volumes.append(float(vol_r) if isinstance(vol_r, (int, float)) else None)
                    last_as_of = str(bm.get("as_of") or f_date)
                    last_lag = bm.get("lag_bdays") if isinstance(bm.get("lag_bdays"), int) else None
            else:
                tile = next((t for t in (frame.get("tiles") or []) if t.get("us") == ticker), None)
                if not isinstance(tile, dict):
                    continue
                h1d = (tile.get("horizons") or {}).get("1D") or {}
                ret_1d = h1d.get("ret")
                vol_r = h1d.get("vol_ratio")
                if isinstance(ret_1d, (int, float)) and math.isfinite(float(ret_1d)):
                    prev_c = closes[-1] if closes else 100.0
                    dates.append(f_date)
                    closes.append(round((prev_c or 100.0) * (1.0 + float(ret_1d)), 6))
                    volumes.append(float(vol_r) if isinstance(vol_r, (int, float)) else None)
                    last_as_of = str(tile.get("as_of") or f_date)
                    last_lag = tile.get("lag_bdays") if isinstance(tile.get("lag_bdays"), int) else None
                    if resolved_hint is None and isinstance(tile.get("corr_spy"), (int, float)):
                        resolved_hint = float(tile["corr_spy"])
        except Exception:
            continue

    if not dates:
        return None

    return TickerSeries(
        ticker=ticker,
        as_of=last_as_of,
        lag_bdays=last_lag,
        closes=closes,
        volumes=volumes,
        missing=False,
        corr_spy_hint=resolved_hint,
        corr_source="hint_seed" if resolved_hint is not None else "missing",
        ret_space="archive_seed",
        latest_is_ffilled=False,
    )


def fetch_us_spdr_series_live(
    items: list[dict[str, Any]],
    seed_dataset: dict[str, Any] | None,
    *,
    benchmark: str = "SPY",
    calendar_as_of: str | None = None,
    archive_dir: Path | None = None,
    enable_yf: bool | None = None,
    enable_twelvedata_fallback: bool | None = None,
) -> dict[str, TickerSeries]:
    """Live (YF -> TD) -> Archive -> MISSING の順で us 単位に取得し、シード数値補完は行わない。"""
    tickers = collect_unique_tickers(items, benchmark=benchmark)
    use_yf = _env_flag("ENABLE_YF_FETCH", True) if enable_yf is None else enable_yf
    use_td = (
        _env_flag("ENABLE_TWELVEDATA_FALLBACK", False)
        if enable_twelvedata_fallback is None
        else enable_twelvedata_fallback
    )

    hints_by_us = _extract_hints_by_us(seed_dataset)
    raw_histories: dict[str, Any] = {}
    for ticker in tickers:
        raw_histories[ticker] = fetch_market_history_with_fallback(
            ticker,
            range_str="6mo",
            enable_yahoo=use_yf,
            enable_twelvedata_fallback=use_td,
        )

    bench_hist = raw_histories.get(benchmark)
    bench_calendar = list(bench_hist.dates) if bench_hist and bench_hist.dates else []
    ref_as_of = (bench_hist.as_of if bench_hist and bench_hist.as_of else None) or calendar_as_of

    series_map: dict[str, TickerSeries] = {}
    for ticker in tickers:
        hint = 1.0 if ticker == benchmark else hints_by_us.get(ticker)
        hist = raw_histories.get(ticker)
        if hist is not None and hist.closes:
            if ticker != benchmark and bench_calendar:
                aligned = align_series_to_calendar(
                    bench_calendar,
                    hist.dates,
                    hist.closes,
                    hist.volumes,
                    max_ffill_days=1,
                )
                closes = aligned.closes
                volumes = aligned.volumes
                effective_as_of = aligned.effective_as_of or hist.as_of
                latest_ffilled = aligned.latest_is_ffilled
            else:
                closes = list(hist.closes)
                volumes = list(hist.volumes)
                effective_as_of = hist.as_of
                latest_ffilled = False

            lag = _count_business_days_between(effective_as_of, ref_as_of)
            series_map[ticker] = TickerSeries(
                ticker=ticker,
                as_of=effective_as_of,
                lag_bdays=lag,
                closes=closes,
                volumes=volumes,
                missing=False,
                corr_spy_hint=hint,
                corr_source="rolling_20d",
                ret_space="raw_price",
                latest_is_ffilled=latest_ffilled,
            )
            continue

        if archive_dir is not None:
            arch = _load_archive_series(archive_dir, ticker, benchmark, corr_hint=hint)
            if arch is not None:
                arch.lag_bdays = _count_business_days_between(arch.as_of, ref_as_of)
                series_map[ticker] = arch
                continue

        series_map[ticker] = TickerSeries(
            ticker=ticker,
            as_of=None,
            lag_bdays=None,
            closes=[],
            volumes=[],
            missing=True,
            corr_spy_hint=hint,
            corr_source="missing",
            ret_space="missing",
            latest_is_ffilled=False,
        )

    return series_map


def fetch_us_spdr_series_from_seed(
    items: list[dict[str, Any]],
    seed_dataset: dict[str, Any] | None,
    *,
    benchmark: str = "SPY",
    calendar_as_of: str | None = None,
) -> dict[str, TickerSeries]:
    """テスト/オフライン互換用のシード復元エントリ（本番ビルドは fetch_us_spdr_series_live を使用）。"""
    tickers = collect_unique_tickers(items, benchmark=benchmark)
    series_map: dict[str, TickerSeries] = {}

    seed_bench: dict[str, Any] = {}
    seed_tiles_by_us: dict[str, dict[str, Any]] = {}
    seed_date: str | None = None

    if seed_dataset and isinstance(seed_dataset.get("frames"), list) and seed_dataset["frames"]:
        latest = seed_dataset["frames"][-1]
        seed_date = latest.get("date")
        seed_bench = latest.get("benchmark") or {}
        for tile in latest.get("tiles") or []:
            us = tile.get("us")
            if us and us not in seed_tiles_by_us:
                seed_tiles_by_us[us] = tile

    for ticker in tickers:
        if ticker == benchmark and seed_bench:
            h1d = (seed_bench.get("horizons") or {}).get("1D") or {}
            ret_1d = h1d.get("ret")
            closes = [100.0, round(100.0 * (1.0 + float(ret_1d)), 6)] if isinstance(ret_1d, (int, float)) else []
            vol = h1d.get("vol_ratio")
            volumes = [1.0, float(vol)] if isinstance(vol, (int, float)) else []
            flags = seed_bench.get("flags") or []
            lag = seed_bench.get("lag_bdays")
            missing = "MISSING" in flags or not closes
            series_map[ticker] = TickerSeries(
                ticker=ticker,
                as_of=None if missing else (seed_bench.get("as_of") or seed_date or calendar_as_of),
                lag_bdays=None if missing else (lag if isinstance(lag, int) else None),
                closes=closes,
                volumes=volumes,
                missing=missing,
                corr_spy_hint=1.0,
                corr_source="missing" if missing else "hint_seed",
                ret_space="missing" if missing else "archive_seed",
            )
            continue

        tile = seed_tiles_by_us.get(ticker)
        if not tile:
            series_map[ticker] = TickerSeries(
                ticker=ticker,
                as_of=None,
                lag_bdays=None,
                closes=[],
                volumes=[],
                missing=True,
                corr_spy_hint=None,
                corr_source="missing",
                ret_space="missing",
            )
            continue

        flags = tile.get("flags") or []
        lag = tile.get("lag_bdays")
        h1d = (tile.get("horizons") or {}).get("1D") or {}
        ret_1d = h1d.get("ret")
        vol = h1d.get("vol_ratio")
        missing = "MISSING" in flags or not isinstance(ret_1d, (int, float))

        closes = [] if missing else [100.0, round(100.0 * (1.0 + float(ret_1d)), 6)]
        volumes = [] if missing else [1.0, float(vol) if isinstance(vol, (int, float)) else 1.0]
        corr_hint = tile.get("corr_spy")
        series_map[ticker] = TickerSeries(
            ticker=ticker,
            as_of=None if missing else (tile.get("as_of") or seed_date or calendar_as_of),
            lag_bdays=None if missing else (lag if isinstance(lag, int) else None),
            closes=closes,
            volumes=volumes,
            missing=missing,
            corr_spy_hint=float(corr_hint) if isinstance(corr_hint, (int, float)) else None,
            corr_source="missing" if missing else str(tile.get("corr_source") or "hint_seed"),
            ret_space="missing" if missing else "archive_seed",
        )

    return series_map


def fetch_fred_context_from_seed(seed_dataset: dict[str, Any] | None) -> dict[str, Any]:
    default_ctx = {
        "as_of": None,
        "ust_10y": None,
        "vix": None,
        "hy_spread_bps": None,
        "regime_label": "UNKNOWN",
    }
    if not seed_dataset or not isinstance(seed_dataset.get("fred_context"), dict):
        return default_ctx
    merged = dict(default_ctx)
    merged.update(seed_dataset["fred_context"])
    return merged


def _fetch_fred_latest_obs_api(
    series_id: str,
    api_key: str,
    *,
    timeout_sec: float = 15.0,
    retries: int = 1,
    limit: int = 10,
) -> tuple[float | None, str | None]:
    """FRED 公式 JSON API から直近の有効数値と観測日を返す。失敗時は (None, None)。"""
    query = urllib.parse.urlencode(
        {
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "sort_order": "desc",
            "limit": str(limit),
        }
    )
    url = f"https://api.stlouisfed.org/fred/series/observations?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "us-spdr-heatmap/1.0"})

    payload: dict[str, Any] | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                payload = parsed
            break
        except urllib.error.HTTPError as exc:
            print(f"[fred] {series_id}: HTTP {exc.code} ({exc.reason})")
            return None, None
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            if attempt < retries:
                time.sleep(1.0)
                continue
            print(f"[fred] {series_id}: fetch error: {exc}")
            return None, None

    if not payload:
        return None, None

    observations = payload.get("observations")
    if not isinstance(observations, list):
        print(f"[fred] {series_id}: missing observations list")
        return None, None

    for obs in observations:
        if not isinstance(obs, dict):
            continue
        obs_date = str(obs.get("date") or "").strip()
        raw_val = str(obs.get("value") or "").strip()
        if not obs_date or not raw_val or raw_val == ".":
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if math.isfinite(val):
            print(f"[fred] {series_id}: latest={val} ({obs_date})")
            return val, obs_date

    print(f"[fred] {series_id}: no valid observations in response")
    return None, None


def _derive_regime_label(
    ust_10y: float | None,
    vix: float | None,
    hy_spread_bps: float | None,
) -> str:
    """非加算の文脈ラベル算出。1つでも欠損があれば UNKNOWN に固定。"""
    if ust_10y is None or vix is None or hy_spread_bps is None:
        return "UNKNOWN"
    if vix >= 25.0 or hy_spread_bps >= 500.0:
        return "RISK_OFF"
    if vix < 18.0 and hy_spread_bps < 350.0:
        return "RISK_ON"
    return "NEUTRAL"


def fetch_fred_context_live(
    seed_dataset: dict[str, Any] | None,
    *,
    api_key: str | None = None,
    enable_network: bool | None = None,
    timeout_sec: float = 15.0,
) -> dict[str, Any]:
    """FRED API を優先し、未設定・欠損時はシード補完または None/UNKNOWN に縮退する。"""
    base = fetch_fred_context_from_seed(seed_dataset)
    if enable_network is None:
        env_flag = os.environ.get("ENABLE_FRED_FETCH", "1").strip().lower()
        enable_network = env_flag not in {"0", "false", "no", "off"}

    resolved_key = (api_key if api_key is not None else os.environ.get("FRED_API_KEY", "")).strip()
    if not enable_network:
        print("[fred] network fetch disabled via ENABLE_FRED_FETCH; using seed")
        return base
    if not resolved_key:
        print("[fred] FRED_API_KEY not set; using seed/fallback")
        return base

    ust_val, ust_date = _fetch_fred_latest_obs_api("DGS10", resolved_key, timeout_sec=timeout_sec)
    vix_val, vix_date = _fetch_fred_latest_obs_api("VIXCLS", resolved_key, timeout_sec=timeout_sec)
    hy_pct, hy_date = _fetch_fred_latest_obs_api("BAMLH0A0HYM2", resolved_key, timeout_sec=timeout_sec)
    hy_bps = round(hy_pct * 100.0, 2) if hy_pct is not None else None

    ust_10y = ust_val if ust_val is not None else base.get("ust_10y")
    vix = vix_val if vix_val is not None else base.get("vix")
    hy_spread_bps = hy_bps if hy_bps is not None else base.get("hy_spread_bps")

    live_dates = [d for d in (ust_date, vix_date, hy_date) if isinstance(d, str) and d]
    if live_dates:
        as_of = max(live_dates)
    elif ust_10y is not None and vix is not None and hy_spread_bps is not None:
        as_of = base.get("as_of") if isinstance(base.get("as_of"), str) else None
    else:
        as_of = None

    regime_label = _derive_regime_label(
        ust_10y if isinstance(ust_10y, (int, float)) else None,
        vix if isinstance(vix, (int, float)) else None,
        hy_spread_bps if isinstance(hy_spread_bps, (int, float)) else None,
    )

    print(
        f"[fred] summary: as_of={as_of}, ust_10y={ust_10y}, vix={vix}, "
        f"hy_spread_bps={hy_spread_bps}, regime={regime_label}"
    )
    return {
        "as_of": as_of,
        "ust_10y": ust_10y,
        "vix": vix,
        "hy_spread_bps": hy_spread_bps,
        "regime_label": regime_label,
    }
