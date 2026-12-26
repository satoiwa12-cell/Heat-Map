from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from calculators import (
    HORIZON_WINDOWS,
    compute_returns_and_rs,
    compute_turnover_ratio,
    synthesize_basket_series,
)
from exporter import build_horizon_entry, write_dataset_outputs
from fetchers import fetch_market_data
from validators import (
    DEFAULT_THRESHOLDS,
    build_flags,
    classify_signal,
    compute_lag_bdays,
    resolve_low_liquidity_jpy,
)

from pathlib import Path
from typing import Any
import json

from validators import build_quality_summary

BENCHMARK_TICKER = "1306.T"
BENCHMARK_NAME = "TOPIX連動(基準BM)"

BASKET_CONFIGS: Dict[str, Dict[str, object]] = {
    # PX 系（10セクター）
    "1628.T": {
        "min_constituents": 3,
        "weights": {
            "9020.T": 0.25,  # JR東日本
            "9022.T": 0.25,  # JR東海
            "9101.T": 0.20,  # 日本郵船
            "9107.T": 0.10,  # 川崎汽船
            "9064.T": 0.20,  # ヤマトHD
        },
    },
    "1619.T": {
        "min_constituents": 3,
        "weights": {
            "5332.T": 0.20,  # TOTO
            "5938.T": 0.20,  # LIXIL
            "5201.T": 0.20,  # AGC
            "5233.T": 0.20,  # 太平洋セメント
            "1925.T": 0.20,  # 大和ハウス工業
        },
    },
    "1633.T": {
        "min_constituents": 3,
        "weights": {
            "8801.T": 0.30,  # 三井不動産
            "8802.T": 0.30,  # 三菱地所
            "8830.T": 0.20,  # 住友不動産
            "3289.T": 0.20,  # 東急不動産HD
        },
    },
    "1623.T": {
        "min_constituents": 3,
        "weights": {
            "5401.T": 0.30,  # 日本製鉄
            "5713.T": 0.25,  # 住友金属鉱山
            "5411.T": 0.20,  # JFEホールディングス
            "5802.T": 0.25,  # 住友電気工業
        },
    },
    "1620.T": {
        "min_constituents": 3,
        "weights": {
            "4063.T": 0.30,  # 信越化学工業
            "4452.T": 0.25,  # 花王
            "4901.T": 0.25,  # 富士フイルムHD
            "4188.T": 0.20,  # 三菱ケミカルグループ
        },
    },
    "1618.T": {
        "min_constituents": 2,
        "weights": {
            "1605.T": 0.35,  # INPEX
            "5020.T": 0.35,  # ENEOSホールディングス
            "5019.T": 0.30,  # 出光興産
        },
    },
    "1624.T": {
        "min_constituents": 3,
        "weights": {
            "6367.T": 0.30,  # ダイキン工業
            "7011.T": 0.25,  # 三菱重工業
            "6301.T": 0.25,  # コマツ
            "6273.T": 0.20,  # SMC
        },
    },
    "1622.T": {
        "min_constituents": 3,
        "weights": {
            "7203.T": 0.40,  # トヨタ自動車
            "7267.T": 0.25,  # 本田技研工業
            "7201.T": 0.15,  # 日産自動車
            "6902.T": 0.20,  # デンソー
        },
    },
    "1630.T": {
        "min_constituents": 3,
        "weights": {
            "9983.T": 0.30,  # ファーストリテイリング
            "3382.T": 0.25,  # セブン&アイ・HD
            "8267.T": 0.25,  # イオン
            "7532.T": 0.20,  # パン・パシフィック・インターナショナルHD
        },
    },
    "1627.T": {
        "min_constituents": 3,
        "weights": {
            "9501.T": 0.20,  # 東京電力HD
            "9502.T": 0.25,  # 中部電力
            "9503.T": 0.25,  # 関西電力
            "9531.T": 0.30,  # 東京ガス
        },
    },
    # ETF 系（1625.T 反映済み + 1632.T / 1626.T / 1617.T 追加; 1615.T は基準維持）
    "1625.T": {
        "min_constituents": 3,
        "weights": {
            "6758.T": 0.30,  # ソニーグループ
            "6861.T": 0.25,  # キーエンス
            "8035.T": 0.25,  # 東京エレクトロン
            "6501.T": 0.20,  # 日立製作所
        },
    },
    "1632.T": {
        "min_constituents": 3,
        "weights": {
            "8725.T": 0.30,  # MS&ADインシュアランスG HD
            "8766.T": 0.30,  # 東京海上HD
            "8630.T": 0.20,  # SOMPO HD
            "8591.T": 0.20,  # オリックス
        },
    },
    "1626.T": {
        "min_constituents": 3,
        "weights": {
            "9432.T": 0.25,  # 日本電信電話
            "9433.T": 0.25,  # KDDI
            "9984.T": 0.25,  # ソフトバンクグループ
            "4689.T": 0.25,  # LINEヤフー
        },
    },
    "1617.T": {
        "min_constituents": 3,
        "weights": {
            "2914.T": 0.30,  # JT
            "2502.T": 0.25,  # アサヒグループHD
            "2802.T": 0.25,  # 味の素
            "2269.T": 0.20,  # 明治HD
        },
    },
}

UNIVERSE: List[Dict[str, object]] = [
    {"band": "topOuter", "ticker": "1623.T", "name": "鉄鋼非鉄", "src": "PX", "corr": 0.72, "th": 1.5},
    {"band": "topOuter", "ticker": "1620.T", "name": "素材化学", "src": "PX", "corr": 0.69, "th": 1.5},
    {"band": "topOuter", "ticker": "1619.T", "name": "建設資材", "src": "PX", "corr": 0.64, "th": 1.5},
    {"band": "topOuter", "ticker": "1618.T", "name": "エネルギー", "src": "PX", "corr": 0.58, "th": 1.5},
    {"band": "topInner", "ticker": "1625.T", "name": "電機精密", "src": "ETF", "corr": 0.91, "th": 1.2},
    {"band": "topInner", "ticker": "1629.T", "name": "商社卸売", "src": "ETF", "corr": 0.86, "th": 1.2},
    {"band": "topInner", "ticker": "1624.T", "name": "機械", "src": "PX", "corr": 0.83, "th": 1.5},
    {"band": "topInner", "ticker": "1622.T", "name": "自動車", "src": "PX", "corr": 0.80, "th": 1.5},
    {"band": "bottomInner", "ticker": "1615.T", "name": "銀行", "src": "ETF", "corr": 0.71, "th": 1.2},
    {"band": "bottomInner", "ticker": "1632.T", "name": "金融除銀", "src": "ETF", "corr": 0.67, "th": 1.2},
    {"band": "bottomInner", "ticker": "1626.T", "name": "情報通信", "src": "ETF", "corr": 0.63, "th": 1.2},
    {"band": "bottomInner", "ticker": "1617.T", "name": "食品", "src": "ETF", "corr": 0.56, "th": 1.2},
    {"band": "bottomInner", "ticker": "1621.T", "name": "医薬品", "src": "ETF", "corr": 0.48, "th": 1.2},
    {"band": "bottomInner", "ticker": "1630.T", "name": "小売", "src": "PX", "corr": 0.42, "th": 1.5},
    {"band": "bottomInner", "ticker": "1628.T", "name": "運輸物流", "src": "PX", "corr": 0.46, "th": 1.5},
    {"band": "bottomInner", "ticker": "1633.T", "name": "不動産", "src": "PX", "corr": 0.42, "th": 1.5},
    {"band": "bottomOuter", "ticker": "1627.T", "name": "電力ガス", "src": "PX", "corr": 0.34, "th": 1.5},
    {"band": "bottomOuter", "ticker": "1489.T", "name": "高配当50", "src": "TH", "corr": 0.51, "th": 1.2},
    {"band": "bottomOuter", "ticker": "200A.T", "name": "日経半導", "src": "TH", "corr": 0.78, "th": 1.2},
    {"band": "bottomOuter", "ticker": "1540.T", "name": "純金信託", "src": "TH", "corr": 0.15, "th": 1.2},
    {"band": "bottomOuter", "ticker": "1357.T", "name": "日経ダブルインバース", "src": "TH", "corr": -0.85, "th": 1.2},
    {"band": "bottomOuter", "ticker": "1321.T", "name": "N225参考", "src": "TH", "corr": 0.93, "th": 1.2},
]


def _collect_basket_tickers() -> List[str]:
    tickers: List[str] = []
    for cfg in BASKET_CONFIGS.values():
        weights = cfg.get("weights", {})
        if isinstance(weights, dict):
            tickers.extend(str(t) for t in weights.keys())
    return tickers


def _make_synthetic_ohlcv(days: int = 45) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2026-10-20", periods=days)
    tickers = list(
        dict.fromkeys(
            [BENCHMARK_TICKER]
            + [str(u["ticker"]) for u in UNIVERSE]
            + _collect_basket_tickers()
        )
    )

    close_data: Dict[str, List[float]] = {}
    turnover_data: Dict[str, List[float]] = {}
    bm_ret = rng.normal(0.0005, 0.011, size=days)
    bm_close = 2800.0 * np.cumprod(1.0 + bm_ret)
    close_data[BENCHMARK_TICKER] = bm_close.tolist()
    turnover_data[BENCHMARK_TICKER] = (rng.uniform(2.5e10, 5.5e10, size=days)).tolist()

    for i, t in enumerate(tickers[1:]):
        alpha = rng.normal(0.0, 0.008, size=days)
        beta = 0.85 if i % 2 == 0 else 0.55
        ret = bm_ret * beta + alpha
        close_data[t] = (1500.0 * np.cumprod(1.0 + ret)).tolist()
        turnover_data[t] = (rng.uniform(3.0e8, 2.5e9, size=days)).tolist()

    return pd.DataFrame(close_data, index=idx), pd.DataFrame(turnover_data, index=idx)


def load_inputs(
    close_csv: Optional[Path],
    turnover_csv: Optional[Path],
    live: bool = False,
    cache_dir: Optional[Path] = Path("data/cache"),
    turnover_override_csv: Optional[Path] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if live:
        tickers = list(
            dict.fromkeys(
                [BENCHMARK_TICKER]
                + [str(u["ticker"]) for u in UNIVERSE]
                + _collect_basket_tickers()
            )
        )
        fetched = fetch_market_data(
            tickers=tickers,
            lookback_days=120,
            cache_dir=cache_dir,
            turnover_override_csv=turnover_override_csv,
        )
        return fetched.close_df, fetched.turnover_df

    if close_csv and turnover_csv and close_csv.exists() and turnover_csv.exists():
        close_df = pd.read_csv(close_csv, index_col=0, parse_dates=True).sort_index()
        turnover_df = pd.read_csv(turnover_csv, index_col=0, parse_dates=True).sort_index()
        return close_df, turnover_df

    return _make_synthetic_ohlcv()


def build_payload(
    close_df: pd.DataFrame,
    turnover_df: pd.DataFrame,
    lookback_frames: int = 15,
    provisional: bool = False,
    strict_bm: bool = False,
) -> Dict[str, object]:
    if close_df.empty or BENCHMARK_TICKER not in close_df.columns:
        raise RuntimeError(f"Benchmark {BENCHMARK_TICKER} missing from close_df")

    bm_valid = close_df[BENCHMARK_TICKER].dropna()
    if bm_valid.empty and strict_bm:
        raise RuntimeError(f"Benchmark {BENCHMARK_TICKER} has no valid observations")

    calc_close_df = close_df.sort_index().copy()
    calc_turnover_df = (
        turnover_df.sort_index().copy()
        if not turnover_df.empty
        else pd.DataFrame(index=calc_close_df.index)
    )

    for target_ticker, cfg in BASKET_CONFIGS.items():
        weights = cfg.get("weights", {})
        min_constituents = int(cfg.get("min_constituents", 3))
        if not isinstance(weights, dict) or not weights:
            continue
        basket_close, basket_turnover, _ = synthesize_basket_series(
            close_df=calc_close_df,
            turnover_df=calc_turnover_df,
            weights=weights,
            min_constituents=min_constituents,
        )
        calc_close_df[target_ticker] = basket_close
        calc_turnover_df[target_ticker] = basket_turnover

    metrics_by_horizon = compute_returns_and_rs(calc_close_df, BENCHMARK_TICKER)
    vol_ratio_df = compute_turnover_ratio(calc_turnover_df, window=20)

    trading_index = pd.DatetimeIndex(calc_close_df.index).sort_values()
    frame_dates = trading_index[-lookback_frames:]
    calendar_as_of = frame_dates[-1]

    frames: List[Dict[str, object]] = []
    for dt in frame_dates:
        dt_str = dt.strftime("%Y-%m-%d")

        bm_series = calc_close_df[BENCHMARK_TICKER].loc[:dt].dropna()
        bm_last_dt = bm_series.index[-1] if not bm_series.empty else None
        bm_lag, bm_missing = compute_lag_bdays(trading_index, dt, bm_last_dt)
        bm_turnover = (
            float(calc_turnover_df.loc[dt, BENCHMARK_TICKER])
            if (BENCHMARK_TICKER in calc_turnover_df.columns and pd.notna(calc_turnover_df.loc[dt, BENCHMARK_TICKER]))
            else None
        )
        bm_flags = build_flags(
            is_missing=bm_missing,
            lag_bdays=bm_lag,
            turnover_jpy=bm_turnover,
            low_liquidity_jpy=resolve_low_liquidity_jpy("BM"),
        )
        bm_horizons: Dict[str, object] = {}
        for h in HORIZON_WINDOWS:
            ret_raw = metrics_by_horizon[h]["ret"].loc[dt, BENCHMARK_TICKER]
            vol_raw = vol_ratio_df.loc[dt, BENCHMARK_TICKER] if BENCHMARK_TICKER in vol_ratio_df.columns else np.nan
            ret_val = None if pd.isna(ret_raw) else float(ret_raw)
            vol_val = None if pd.isna(vol_raw) else float(vol_raw)
            sig = classify_signal(
                ticker=BENCHMARK_TICKER,
                benchmark_ticker=BENCHMARK_TICKER,
                ret=ret_val,
                rs=0.0,
                vol_ratio=vol_val,
                threshold=DEFAULT_THRESHOLDS["ETF"],
                flags=bm_flags,
                is_missing=bm_missing,
            )
            bm_horizons[h] = build_horizon_entry(ret_val, 0.0, vol_val, sig)

        tiles: List[Dict[str, object]] = []
        for item in UNIVERSE:
            ticker = str(item["ticker"])
            src = str(item["src"])
            th = float(item["th"])
            series = calc_close_df[ticker].loc[:dt].dropna() if ticker in calc_close_df.columns else pd.Series(dtype=float)
            last_dt = series.index[-1] if not series.empty else None
            lag_bdays, is_missing = compute_lag_bdays(trading_index, dt, last_dt)
            turnover_val = (
                float(calc_turnover_df.loc[dt, ticker])
                if (ticker in calc_turnover_df.columns and pd.notna(calc_turnover_df.loc[dt, ticker]))
                else None
            )
            flags = build_flags(
                is_missing=is_missing,
                lag_bdays=lag_bdays,
                turnover_jpy=turnover_val,
                low_liquidity_jpy=resolve_low_liquidity_jpy(src),
            )

            h_map: Dict[str, object] = {}
            for h in HORIZON_WINDOWS:
                ret_raw = metrics_by_horizon[h]["ret"].loc[dt, ticker] if ticker in metrics_by_horizon[h]["ret"].columns else np.nan
                rs_raw = metrics_by_horizon[h]["rs"].loc[dt, ticker] if ticker in metrics_by_horizon[h]["rs"].columns else np.nan
                vol_raw = vol_ratio_df.loc[dt, ticker] if ticker in vol_ratio_df.columns else np.nan
                ret_val = None if pd.isna(ret_raw) else float(ret_raw)
                rs_val = None if pd.isna(rs_raw) else float(rs_raw)
                vol_val = None if pd.isna(vol_raw) else float(vol_raw)
                sig = classify_signal(
                    ticker=ticker,
                    benchmark_ticker=BENCHMARK_TICKER,
                    ret=ret_val,
                    rs=rs_val,
                    vol_ratio=vol_val,
                    threshold=th,
                    flags=flags,
                    is_missing=is_missing,
                )
                h_map[h] = build_horizon_entry(ret_val, rs_val, vol_val, sig)

            tiles.append(
                {
                    "band": item["band"],
                    "ticker": ticker,
                    "name": item["name"],
                    "src": src,
                    "corr": item["corr"],
                    "th": th,
                    "as_of": last_dt.strftime("%Y-%m-%d") if last_dt is not None else dt_str,
                    "lag_bdays": lag_bdays,
                    "flags": flags,
                    "horizons": h_map,
                }
            )

        frames.append(
            {
                "date": dt_str,
                "is_provisional": provisional and (dt == calendar_as_of),
                "benchmark": {
                    "ticker": BENCHMARK_TICKER,
                    "name": BENCHMARK_NAME,
                    "as_of": bm_last_dt.strftime("%Y-%m-%d") if bm_last_dt is not None else dt_str,
                    "lag_bdays": bm_lag,
                    "flags": bm_flags,
                    "horizons": bm_horizons,
                },
                "tiles": tiles,
            }
        )

    return {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "calendar_as_of": calendar_as_of.strftime("%Y-%m-%d"),
        "thresholds": DEFAULT_THRESHOLDS,
        "frames": frames,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sector heatmap JSON dataset.")
    parser.add_argument("--close-csv", type=Path, default=None)
    parser.add_argument("--turnover-csv", type=Path, default=None)
    parser.add_argument("--turnover-override-csv", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--strict-bm", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("data/heatmap_dataset_v1.json"))
    parser.add_argument("--archive-dir", type=Path, default=Path("data/archive"))
    parser.add_argument("--frames", type=int, default=15)
    parser.add_argument("--provisional", action="store_true")
    args = parser.parse_args()

    close_df, turnover_df = load_inputs(
        close_csv=args.close_csv,
        turnover_csv=args.turnover_csv,
        live=args.live,
        cache_dir=args.cache_dir,
        turnover_override_csv=args.turnover_override_csv,
    )
    payload = build_payload(
        close_df=close_df,
        turnover_df=turnover_df,
        lookback_frames=args.frames,
        provisional=args.provisional,
        strict_bm=args.strict_bm,
    )
    write_dataset_outputs(payload, latest_path=args.out, archive_dir=args.archive_dir)
def apply_signal_guardrails(payload: dict[str, Any]) -> None:
    for frame in payload.get("frames", []):
        quality = frame.get("quality") or {}
        bm_status = quality.get("bm_status", "OK")

        for tile in frame.get("tiles", []):
            horizons = tile.get("horizons", {})
            for h_key, h_val in horizons.items():
                if not isinstance(h_val, dict):
                    continue
                rs = h_val.get("rs")
                if bm_status != "OK":
                    if h_key in ("1D", "20D"):
                        h_val["signal"] = "NONE"
                    h_val["rs_audit"] = {
                        "method": f"BM_{bm_status}",
                        "coverage_ratio": tile.get("coverage_ratio"),
                    }
                else:
                    h_val["rs_audit"] = {
                        "method": "BM_EXACT" if rs is not None else "MISSING_RS",
                        "coverage_ratio": tile.get("coverage_ratio"),
                    }


def write_dataset_and_audit(
    payload: dict[str, Any],
    output_json_path: str | Path,
) -> Path:
    out_path = Path(output_json_path)
    summary = build_quality_summary(payload.get("frames", []))
    apply_signal_guardrails(payload)

    payload.setdefault("meta", {})["quality_summary"] = {
        "frame_count": summary["frame_count"],
        "bm_status_counts": summary["bm_status_counts"],
        "excluded_for_training_count": summary["excluded_for_training_count"],
    }

    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    audit_path = out_path.with_name(f"{out_path.stem}_quality.json")
    audit_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return audit_path

if __name__ == "__main__":
    main()
