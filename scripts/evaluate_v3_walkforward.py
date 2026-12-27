#!/usr/bin/env python3
"""Evaluate J-Quants v3 walk-forward folds for 1D / 3D / 5D / 20D horizons."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BOUNDARY_DATE = pd.Timestamp("2026-10-03")
DEFAULT_ALPHAS = [50.0, 100.0, 250.0, 500.0]
HORIZON_DEFAULTS: dict[int, tuple[int, int]] = {
    1: (45, 10),
    3: (35, 8),
    5: (40, 10),
    20: (30, 5),
}


@dataclass(frozen=True)
class HorizonConfig:
    horizon: int
    min_train: int
    test_step: int
    alphas: tuple[float, ...] = tuple(DEFAULT_ALPHAS)


@dataclass
class FoldResult:
    fold: int
    train_end: str
    test_range: list[str]
    alpha: float
    train_samples: int
    test_samples: int
    rmse: float
    hit_rate: float
    hit_rate_abs_ref: float
    corr: float
    pred_mean: float
    y_mean: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run non-destructive v3 walk-forward evaluation for a horizon."
    )
    parser.add_argument("--horizon", type=int, required=True, choices=[1, 3, 5, 20])
    parser.add_argument("--merged-close", type=Path, default=Path("/tmp/v3_merged_close.csv"))
    parser.add_argument("--merged-turnover", type=Path, default=Path("/tmp/v3_merged_turnover.csv"))
    parser.add_argument(
        "--continuity-report", type=Path, default=Path("/tmp/v3_continuity_report.json")
    )
    parser.add_argument("--manifest-path", type=Path, default=Path("/tmp/v3_manifest.json"))
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--min-train", type=int, default=None)
    parser.add_argument("--test-step", type=int, default=None)
    return parser.parse_args()


def load_outlier_tickers(report_path: Path) -> set[str]:
    if not report_path.exists() or report_path.stat().st_size == 0:
        return set()
    try:
        rep = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return set()
    tickers = (rep.get("boundary_continuity") or {}).get("outlier_ratio_tickers") or []
    return {str(t) for t in tickers}


def load_merged_panels(
    close_path: Path, turnover_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    close = pd.read_csv(close_path, index_col=0, parse_dates=True).sort_index()
    if turnover_path.exists() and turnover_path.stat().st_size > 0:
        turn = pd.read_csv(turnover_path, index_col=0, parse_dates=True).sort_index()
    else:
        turn = pd.DataFrame(index=close.index)
    return close, turn


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    _, p = X.shape
    gram = X.T @ X + alpha * np.eye(p)
    rhs = X.T @ y
    return np.linalg.solve(gram, rhs)


def standardize_split(
    X_train: np.ndarray, X_eval: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mu = np.nanmean(X_train, axis=0)
    sd = np.nanstd(X_train, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    X_train_s = np.clip((X_train - mu) / sd, -5.0, 5.0)
    X_eval_s = np.clip((X_eval - mu) / sd, -5.0, 5.0)
    return X_train_s, X_eval_s


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return 0.0
    val = float(np.corrcoef(a, b)[0, 1])
    return 0.0 if not np.isfinite(val) else val


def select_ridge_alpha(
    X_tr: np.ndarray, y_tr: np.ndarray, alphas: tuple[float, ...]
) -> float:
    split = max(20, int(len(y_tr) * 0.8))
    if split >= len(y_tr):
        return float(alphas[len(alphas) // 2])
    X_sub, y_sub = X_tr[:split], y_tr[:split]
    X_val, y_val = X_tr[split:], y_tr[split:]
    X_sub_s, X_val_s = standardize_split(X_sub, X_val)

    best_alpha = float(alphas[len(alphas) // 2])
    best_score = -1e9
    for alpha in alphas:
        weights = fit_ridge(X_sub_s, y_sub, alpha)
        pred_val = X_val_s @ weights
        rmse_val = float(np.sqrt(np.mean((y_val - pred_val) ** 2)))
        hit_val = float(np.mean(np.sign(pred_val) == np.sign(y_val)))
        corr_val = safe_corr(pred_val, y_val)
        score = hit_val + 0.15 * corr_val - 0.25 * rmse_val
        if score > best_score:
            best_score = score
            best_alpha = float(alpha)
    return best_alpha


def build_panels(
    close: pd.DataFrame,
    turn: pd.DataFrame,
    peer_cols: list[str],
    bm_col: str,
    horizon: int,
) -> dict[str, Any]:
    seg_id = (close.index > BOUNDARY_DATE).astype(int)
    ret_1d = close.groupby(seg_id).pct_change(1)
    ret_h = close.groupby(seg_id).pct_change(horizon)
    ret_20d = close.groupby(seg_id).pct_change(20)
    log_ret_1d = np.log((1.0 + ret_1d).clip(lower=1e-6))

    bm_ret_h = ret_h[bm_col]
    rs_h = ret_h.sub(bm_ret_h, axis=0)
    vol_20d = (
        log_ret_1d.groupby(seg_id)
        .rolling(20, min_periods=10)
        .std()
        .reset_index(level=0, drop=True)
    )
    risk_adj_h = ret_h / (vol_20d + 1e-4)

    if not turn.empty:
        common_cols = [c for c in close.columns if c in turn.columns]
        t_aligned = turn.reindex(index=close.index, columns=common_cols)
        t_seg = t_aligned.index > BOUNDARY_DATE
        t_ma_h = (
            t_aligned.groupby(t_seg)
            .rolling(horizon, min_periods=max(2, horizon // 2) if horizon >= 4 else 1)
            .mean()
            .reset_index(level=0, drop=True)
        )
        t_ma20 = (
            t_aligned.groupby(t_seg)
            .rolling(20, min_periods=10)
            .mean()
            .reset_index(level=0, drop=True)
        )
        turn_ratio_h = np.log((t_ma_h + 1.0) / (t_ma20 + 1.0))
    else:
        turn_ratio_h = pd.DataFrame(0.0, index=close.index, columns=close.columns)

    fwd_ret_h = ret_h.shift(-horizon)
    fwd_bm_h = bm_ret_h.shift(-horizon)
    same_seg_target = pd.Series(seg_id, index=close.index).shift(-horizon) == seg_id
    target_excess_h = fwd_ret_h.sub(fwd_bm_h, axis=0).where(same_seg_target)
    cs_mean_h = target_excess_h[peer_cols].mean(axis=1)
    target_cs_h = target_excess_h.sub(cs_mean_h, axis=0)

    return {
        "ret_1d": ret_1d,
        "ret_h": ret_h,
        "ret_20d": ret_20d,
        "rs_h": rs_h,
        "risk_adj_h": risk_adj_h,
        "turn_ratio_h": turn_ratio_h,
        "fwd_bm_h": fwd_bm_h,
        "target_cs_h": target_cs_h,
        "target_excess_h": target_excess_h,
    }


def build_samples(
    panels: dict[str, Any],
    peer_cols: list[str],
    date_slice: pd.DatetimeIndex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[pd.Timestamp]]:
    X_list: list[list[float]] = []
    y_list: list[float] = []
    y_raw_list: list[float] = []
    d_list: list[pd.Timestamp] = []

    fwd_bm_h = panels["fwd_bm_h"]
    ret_1d = panels["ret_1d"]
    ret_h = panels["ret_h"]
    ret_20d = panels["ret_20d"]
    rs_h = panels["rs_h"]
    risk_adj_h = panels["risk_adj_h"]
    turn_ratio_h = panels["turn_ratio_h"]
    target_cs_h = panels["target_cs_h"]
    target_excess_h = panels["target_excess_h"]

    for dt in date_slice:
        bm_v = fwd_bm_h.loc[dt] if dt in fwd_bm_h.index else np.nan
        if not np.isfinite(bm_v):
            continue
        for col in peer_cols:
            vals = [
                ret_1d.loc[dt, col],
                ret_h.loc[dt, col],
                ret_20d.loc[dt, col],
                rs_h.loc[dt, col],
                risk_adj_h.loc[dt, col],
                turn_ratio_h.loc[dt, col] if col in turn_ratio_h.columns else 0.0,
            ]
            yt_cs = target_cs_h.loc[dt, col]
            yt_raw = target_excess_h.loc[dt, col]
            if all(np.isfinite(v) for v in vals) and np.isfinite(yt_cs) and np.isfinite(yt_raw):
                X_list.append([float(v) for v in vals])
                y_list.append(float(np.clip(yt_cs, -0.5, 0.5)))
                y_raw_list.append(float(np.clip(yt_raw, -0.5, 0.5)))
                d_list.append(dt)

    if not X_list:
        return np.empty((0, 6)), np.empty((0,)), np.empty((0,)), []
    return (
        np.asarray(X_list, dtype=float),
        np.asarray(y_list, dtype=float),
        np.asarray(y_raw_list, dtype=float),
        d_list,
    )


def evaluate_walkforward(
    close: pd.DataFrame,
    turn: pd.DataFrame,
    outliers: set[str],
    cfg: HorizonConfig,
) -> dict[str, Any]:
    bm_col = "1306.T" if "1306.T" in close.columns else close.columns[0]
    peer_cols = [c for c in close.columns if c != bm_col and c not in outliers]
    panels = build_panels(close, turn, peer_cols, bm_col, cfg.horizon)

    dates = close.index
    folds: list[FoldResult] = []
    chosen_alphas: list[float] = []
    fold_idx = 0

    for train_end in range(cfg.min_train, len(dates) - cfg.horizon, cfg.test_step):
        test_start = train_end
        test_end = min(train_end + cfg.test_step, len(dates) - cfg.horizon)
        train_dates = dates[: train_end - cfg.horizon]
        test_dates = dates[test_start:test_end]

        X_tr, y_tr, _, _ = build_samples(panels, peer_cols, train_dates)
        X_te, y_te, y_te_raw, d_te = build_samples(panels, peer_cols, test_dates)
        if len(y_tr) < 40 or len(y_te) < 5:
            continue

        best_alpha = select_ridge_alpha(X_tr, y_tr, cfg.alphas)
        X_tr_s, X_te_s = standardize_split(X_tr, X_te)
        w_final = fit_ridge(X_tr_s, y_tr, best_alpha)
        pred_cs = X_te_s @ w_final

        pred_df = pd.DataFrame({"dt": d_te, "pred_cs": pred_cs})
        cs_te_mean = pd.Series(y_te_raw, index=d_te).groupby(level=0).mean()
        pred_abs = pred_cs + pred_df["dt"].map(cs_te_mean).to_numpy(dtype=float)

        err = y_te - pred_cs
        rmse = float(np.sqrt(np.mean(err**2)))
        hit_cs = float(np.mean(np.sign(pred_cs) == np.sign(y_te)))
        hit_abs = float(np.mean(np.sign(pred_abs) == np.sign(y_te_raw)))
        corr = safe_corr(pred_cs, y_te)

        chosen_alphas.append(best_alpha)
        folds.append(
            FoldResult(
                fold=fold_idx,
                train_end=str(train_dates[-1].date()),
                test_range=[str(test_dates[0].date()), str(test_dates[-1].date())],
                alpha=best_alpha,
                train_samples=int(len(y_tr)),
                test_samples=int(len(y_te)),
                rmse=round(rmse, 6),
                hit_rate=round(hit_cs, 4),
                hit_rate_abs_ref=round(hit_abs, 4),
                corr=round(corr, 4),
                pred_mean=round(float(np.mean(pred_cs)), 6),
                y_mean=round(float(np.mean(y_te)), 6),
            )
        )
        fold_idx += 1

    h = cfg.horizon
    return {
        "horizon": f"{h}d",
        "source": "v3_merged_close",
        "target": f"excess_ret_{h}d_vs_1306_seg_guarded_cs_demeaned",
        "excluded_outlier_tickers": sorted(outliers),
        "features": [
            "ret_1d",
            f"ret_{h}d",
            "ret_20d",
            f"rs_{h}d",
            f"risk_adj_{h}d",
            f"turn_ratio_{h}d",
        ],
        "rows": int(len(close)),
        "cols": int(len(close.columns)),
        "active_peer_cols": int(len(peer_cols)),
        "date_range": [str(dates[0].date()), str(dates[-1].date())],
        "folds_count": int(len(folds)),
        "median_alpha": float(np.median(chosen_alphas)) if chosen_alphas else None,
        "overall_rmse": round(float(np.mean([f.rmse for f in folds])), 6) if folds else None,
        "overall_hit_rate": (
            round(float(np.mean([f.hit_rate for f in folds])), 4) if folds else None
        ),
        "overall_hit_rate_abs_ref": (
            round(float(np.mean([f.hit_rate_abs_ref for f in folds])), 4) if folds else None
        ),
        "overall_corr": round(float(np.mean([f.corr for f in folds])), 4) if folds else None,
        "folds": [asdict(f) for f in folds],
    }


def update_manifest(manifest_path: Path, horizon: int, summary: dict[str, Any]) -> None:
    if not manifest_path.exists():
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return
    wf_blocks = manifest.setdefault("v3_walkforward", {})
    block = {
        "target": summary["target"],
        "excluded_outlier_tickers": summary["excluded_outlier_tickers"],
        "median_alpha": summary["median_alpha"],
        "folds_count": summary["folds_count"],
        "overall_rmse": summary["overall_rmse"],
        "overall_hit_rate": summary["overall_hit_rate"],
        "overall_hit_rate_abs_ref": summary["overall_hit_rate_abs_ref"],
        "overall_corr": summary["overall_corr"],
    }
    wf_blocks[f"{horizon}d"] = block
    if horizon == 5:
        manifest["v3_walkforward_5d"] = block
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    horizon = args.horizon
    out_json = args.out_json or Path(f"/tmp/v3_walkforward_{horizon}d.json")

    if not args.merged_close.exists() or args.merged_close.stat().st_size == 0:
        print(f"v3_wf({horizon}d) skip: {args.merged_close} not found")
        return 0

    default_min_train, default_test_step = HORIZON_DEFAULTS[horizon]
    cfg = HorizonConfig(
        horizon=horizon,
        min_train=args.min_train if args.min_train is not None else default_min_train,
        test_step=args.test_step if args.test_step is not None else default_test_step,
    )

    close, turn = load_merged_panels(args.merged_close, args.merged_turnover)
    outliers = load_outlier_tickers(args.continuity_report)
    summary = evaluate_walkforward(close, turn, outliers, cfg)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    update_manifest(args.manifest_path, horizon, summary)

    print(
        f"v3_wf({horizon}d) folds={summary['folds_count']} alpha_med={summary['median_alpha']} "
        f"rmse={summary['overall_rmse']} hit_rate={summary['overall_hit_rate']} "
        f"hit_abs={summary['overall_hit_rate_abs_ref']} corr={summary['overall_corr']} "
        f"peers={summary['active_peer_cols']} outliers={summary['excluded_outlier_tickers']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
