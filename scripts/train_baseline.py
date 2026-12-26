#!/usr/bin/env python3
"""3D / 5D / 20D 共通ベースライン学習・診断スクリプト.

5Dベースラインの設計思想（品質ゲート、Huber重み、ウォークフォワード検証、
ティッカー別・全体RMSE診断）を維持しつつ、ホライゾン別の設定プロファイルと
Purge/Embargoギャップを組み込んで3D/5D/20Dへ横展開する。
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("train_baseline")

HORIZON_CONFIGS: dict[int, dict[str, Any]] = {
    3: {
        "name": "3d",
        "target_col": "target_ret_3d",
        "purge_gap_days": 3,
        "min_samples": 120,
        "huber_delta": 1.35,
        "ridge_alpha": 10.0,
        "decay_half_life": 60.0,
        "features": [
            "ret_1d",
            "ret_3d",
            "rs_1d",
            "rs_3d",
            "vol_ratio_1d",
            "vol_ratio_3d",
        ],
    },
    5: {
        "name": "5d",
        "target_col": "target_ret_5d",
        "purge_gap_days": 5,
        "min_samples": 120,
        "huber_delta": 1.50,
        "ridge_alpha": 20.0,
        "decay_half_life": 120.0,
        "features": [
            "ret_1d",
            "ret_3d",
            "ret_5d",
            "ret_20d",
            "rs_3d",
            "rs_5d",
            "vol_ratio_1d",
        ],
    },
    20: {
        "name": "20d",
        "target_col": "target_ret_20d",
        "purge_gap_days": 20,
        "min_samples": 150,
        "huber_delta": 1.50,
        "ridge_alpha": 50.0,
        "decay_half_life": None,
        "features": [
            "ret_5d",
            "ret_20d",
            "rs_5d",
            "rs_20d",
            "vol_ratio_5d",
        ],
    },
}

DEFAULT_INPUT_CANDIDATES: list[Path] = [
    Path("data/dataset_baseline.parquet"),
    Path("data/dataset_baseline.csv"),
    Path("data/dataset_baseline.json"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and diagnose 3D/5D/20D Ridge+Huber baseline models."
    )
    parser.add_argument(
        "--horizon",
        type=int,
        choices=sorted(HORIZON_CONFIGS.keys()),
        default=5,
        help="Prediction horizon in trading days (3, 5, or 20).",
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=None,
        help="Path to input dataset (CSV, JSON, or Parquet).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: artifacts/models/{horizon}d).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=4,
        help="Number of walk-forward validation folds.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run validation and quality gate without writing model artifacts.",
    )
    parser.add_argument(
        "--strict-gate",
        action="store_true",
        help="Exit with non-zero status if quality gate fails.",
    )
    return parser.parse_args(argv)


def resolve_input_path(explicit_path: Path | None) -> Path:
    if explicit_path is not None:
        return explicit_path
    for candidate in DEFAULT_INPUT_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Input dataset not found. Pass --input-path explicitly."
    )


def load_and_validate_data(input_path: Path, cfg: dict[str, Any]) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset does not exist: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(input_path)
    elif suffix == ".parquet":
        df = pd.read_parquet(input_path)
    elif suffix == ".json":
        raw = json.loads(input_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "rows" in raw:
            df = pd.DataFrame(raw["rows"])
        elif isinstance(raw, list):
            df = pd.DataFrame(raw)
        else:
            raise ValueError("Unsupported JSON structure for dataset.")
    else:
        raise ValueError(f"Unsupported input format: {suffix}")

    target_col = cfg["target_col"]
    features = list(cfg["features"])
    required_cols = ["date", "ticker", target_col, *features]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing required columns: {missing_cols}")

    raw_count = len(df)
    work = df[required_cols].copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["ticker"] = work["ticker"].astype(str)

    numeric_cols = [target_col, *features]
    for col in numeric_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work = work.replace([np.inf, -np.inf], np.nan)
    work = work.dropna(subset=["date", "ticker", target_col, *features])
    work = work.sort_values(["date", "ticker"]).reset_index(drop=True)

    LOGGER.info(
        "Loaded %s: raw=%d -> clean=%d (horizon=%s)",
        input_path,
        raw_count,
        len(work),
        cfg["name"],
    )
    return work


def run_quality_gate(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    target_col = cfg["target_col"]
    min_samples = int(cfg["min_samples"])
    n_samples = len(df)

    reasons: list[str] = []
    if n_samples < min_samples:
        reasons.append(f"sample_count={n_samples} < min_samples={min_samples}")

    if n_samples > 0:
        targets = df[target_col].to_numpy(dtype=float)
        std_val = float(np.std(targets))
        if std_val < 1e-12:
            reasons.append("target_variance_near_zero")
            outlier_ratio = 0.0
        else:
            mean_val = float(np.mean(targets))
            z_scores = np.abs((targets - mean_val) / std_val)
            outlier_ratio = float(np.mean(z_scores > 3.0))
        ticker_counts = df["ticker"].value_counts()
        min_ticker_samples = int(ticker_counts.min())
        ticker_count = int(ticker_counts.shape[0])
    else:
        outlier_ratio = 1.0
        min_ticker_samples = 0
        ticker_count = 0

    passed = len(reasons) == 0
    report = {
        "passed": passed,
        "samples": n_samples,
        "min_samples": min_samples,
        "tickers": ticker_count,
        "min_ticker_samples": min_ticker_samples,
        "outlier_ratio_3sigma": round(outlier_ratio, 6),
        "reasons": reasons,
    }
    LOGGER.info("Quality gate (%s): %s", cfg["name"], report)
    return report


def build_walk_forward_splits(
    unique_dates: np.ndarray,
    n_splits: int,
    purge_gap_days: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    n_dates = len(unique_dates)
    if n_dates < (n_splits + 1) * 5:
        return []

    fold_sizes = np.full(n_splits, n_dates // (n_splits + 1), dtype=int)
    remainder = n_dates % (n_splits + 1)
    for i in range(remainder):
        fold_sizes[i % n_splits] += 1

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    cursor = int(fold_sizes[0]) if n_splits > 0 else 0
    # 最初のテストブロック開始位置を末尾側へ揃える
    test_starts: list[int] = []
    pos = n_dates - int(np.sum(fold_sizes))
    if pos < 5:
        pos = max(5, n_dates // 2)
    block = max(1, (n_dates - pos) // max(1, n_splits))
    for i in range(n_splits):
        start = pos + i * block
        end = n_dates if i == n_splits - 1 else min(n_dates, start + block)
        if end > start:
            test_starts.append((start, end))

    _ = cursor
    for start, end in test_starts:
        train_end = start - int(purge_gap_days)
        if train_end < 10:
            continue
        train_dates = unique_dates[:train_end]
        test_dates = unique_dates[start:end]
        splits.append((train_dates, test_dates))

    return splits


def compute_decay_weights(dates: pd.Series, half_life_days: float | None) -> np.ndarray:
    n = len(dates)
    if n == 0:
        return np.array([], dtype=float)
    if half_life_days is None or half_life_days <= 0:
        return np.ones(n, dtype=float)

    max_date = dates.max()
    age_days = (max_date - dates).dt.total_seconds().to_numpy(dtype=float) / 86400.0
    age_days = np.maximum(age_days, 0.0)
    weights = np.power(0.5, age_days / float(half_life_days))
    mean_w = float(np.mean(weights))
    return weights / mean_w if mean_w > 0 else np.ones(n, dtype=float)


def fit_ridge_huber(
    x_raw: np.ndarray,
    y: np.ndarray,
    base_weights: np.ndarray,
    alpha: float,
    huber_delta: float,
    max_iter: int = 25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    mean = np.mean(x_raw, axis=0)
    std = np.std(x_raw, axis=0)
    safe_std = np.where(std < 1e-12, 1.0, std)
    x_scaled = (x_raw - mean) / safe_std
    x_scaled[:, std < 1e-12] = 0.0

    n_samples, n_features = x_scaled.shape
    design = np.column_stack([np.ones(n_samples, dtype=float), x_scaled])
    reg_diag = np.concatenate([[0.0], np.full(n_features, float(alpha), dtype=float)])
    reg_matrix = np.diag(reg_diag)

    sample_weights = np.asarray(base_weights, dtype=float).copy()
    y_mean = float(np.average(y, weights=sample_weights)) if np.sum(sample_weights) > 0 else float(np.mean(y))
    coef_full = np.zeros(n_features + 1, dtype=float)
    coef_full[0] = y_mean

    for _ in range(max_iter):
        w_sqrt = np.sqrt(np.maximum(sample_weights, 0.0))
        xw = design * w_sqrt[:, None]
        yw = y * w_sqrt
        lhs = xw.T @ xw + reg_matrix
        rhs = xw.T @ yw
        coef_next = np.linalg.solve(lhs, rhs)
        residuals = y - (design @ coef_next)

        mad = float(np.median(np.abs(residuals - np.median(residuals))))
        scale = mad * 1.4826 if mad > 1e-12 else float(np.std(residuals))
        if scale < 1e-12:
            coef_full = coef_next
            break

        abs_norm_res = np.abs(residuals) / scale
        huber_w = np.where(
            abs_norm_res <= huber_delta,
            1.0,
            huber_delta / np.maximum(abs_norm_res, 1e-12),
        )
        sample_weights = np.asarray(base_weights, dtype=float) * huber_w
        if np.max(np.abs(coef_next - coef_full)) < 1e-7:
            coef_full = coef_next
            break
        coef_full = coef_next

    intercept = float(coef_full[0])
    weights = coef_full[1:]
    return weights, mean, safe_std, intercept


def predict_linear(
    x_raw: np.ndarray,
    weights: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    intercept: float,
) -> np.ndarray:
    x_scaled = (x_raw - mean) / std
    return intercept + (x_scaled @ weights)


def evaluate_predictions(
    df_eval: pd.DataFrame,
    target_col: str,
    preds: np.ndarray,
) -> dict[str, Any]:
    y_true = df_eval[target_col].to_numpy(dtype=float)
    errors = y_true - preds
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    hit_rate = float(np.mean(np.sign(y_true) == np.sign(preds)))

    per_ticker: dict[str, dict[str, float | int]] = {}
    eval_copy = df_eval[["ticker"]].copy()
    eval_copy["err_sq"] = np.square(errors)
    eval_copy["hit"] = (np.sign(y_true) == np.sign(preds)).astype(float)

    for ticker, grp in eval_copy.groupby("ticker"):
        per_ticker[str(ticker)] = {
            "count": int(len(grp)),
            "rmse": round(float(np.sqrt(grp["err_sq"].mean())), 6),
            "hit_rate": round(float(grp["hit"].mean()), 6),
        }

    return {
        "samples": int(len(df_eval)),
        "rmse": round(rmse, 6),
        "hit_rate": round(hit_rate, 6),
        "per_ticker": per_ticker,
    }


def run_walk_forward(df: pd.DataFrame, cfg: dict[str, Any], n_splits: int) -> dict[str, Any]:
    target_col = cfg["target_col"]
    features = list(cfg["features"])
    unique_dates = np.sort(df["date"].unique())
    splits = build_walk_forward_splits(
        unique_dates=unique_dates,
        n_splits=n_splits,
        purge_gap_days=int(cfg["purge_gap_days"]),
    )

    fold_metrics: list[dict[str, Any]] = []
    all_eval_frames: list[pd.DataFrame] = []

    for fold_idx, (train_dates, test_dates) in enumerate(splits, start=1):
        train_df = df[df["date"].isin(train_dates)]
        test_df = df[df["date"].isin(test_dates)]
        if len(train_df) < 20 or len(test_df) == 0:
            continue

        x_train = train_df[features].to_numpy(dtype=float)
        y_train = train_df[target_col].to_numpy(dtype=float)
        decay_w = compute_decay_weights(train_df["date"], cfg["decay_half_life"])

        weights, mean, std, intercept = fit_ridge_huber(
            x_raw=x_train,
            y=y_train,
            base_weights=decay_w,
            alpha=float(cfg["ridge_alpha"]),
            huber_delta=float(cfg["huber_delta"]),
        )

        x_test = test_df[features].to_numpy(dtype=float)
        preds = predict_linear(x_test, weights, mean, std, intercept)

        fold_eval = evaluate_predictions(test_df, target_col, preds)
        fold_eval["fold"] = fold_idx
        fold_metrics.append(fold_eval)

        eval_record = test_df[["date", "ticker", target_col]].copy()
        eval_record["pred"] = preds
        all_eval_frames.append(eval_record)

    if not all_eval_frames:
        return {
            "folds": 0,
            "overall_rmse": None,
            "overall_hit_rate": None,
            "fold_metrics": [],
            "per_ticker": {},
        }

    merged = pd.concat(all_eval_frames, ignore_index=True)
    overall = evaluate_predictions(
        merged.rename(columns={"pred": "_unused"}),
        target_col,
        merged["pred"].to_numpy(dtype=float),
    )
    return {
        "folds": len(fold_metrics),
        "overall_rmse": overall["rmse"],
        "overall_hit_rate": overall["hit_rate"],
        "fold_metrics": fold_metrics,
        "per_ticker": overall["per_ticker"],
    }


def fit_final_model(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    target_col = cfg["target_col"]
    features = list(cfg["features"])
    x_all = df[features].to_numpy(dtype=float)
    y_all = df[target_col].to_numpy(dtype=float)
    decay_w = compute_decay_weights(df["date"], cfg["decay_half_life"])

    weights, mean, std, intercept = fit_ridge_huber(
        x_raw=x_all,
        y=y_all,
        base_weights=decay_w,
        alpha=float(cfg["ridge_alpha"]),
        huber_delta=float(cfg["huber_delta"]),
    )

    return {
        "horizon_days": int(cfg["name"].rstrip("d")),
        "target_col": target_col,
        "features": features,
        "ridge_alpha": float(cfg["ridge_alpha"]),
        "huber_delta": float(cfg["huber_delta"]),
        "decay_half_life": cfg["decay_half_life"],
        "purge_gap_days": int(cfg["purge_gap_days"]),
        "intercept": intercept,
        "weights": {feat: float(w) for feat, w in zip(features, weights)},
        "scaler_mean": {feat: float(m) for feat, m in zip(features, mean)},
        "scaler_std": {feat: float(s) for feat, s in zip(features, std)},
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def save_artifacts(
    output_dir: Path,
    horizon_name: str,
    metrics_payload: dict[str, Any],
    model_bundle: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / f"metrics_{horizon_name}.json"
    model_path = output_dir / f"model_{horizon_name}.json"

    metrics_path.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    model_path.write_text(
        json.dumps(model_bundle, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("Saved artifacts to %s and %s", metrics_path, model_path)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    cfg = HORIZON_CONFIGS[args.horizon]
    horizon_name = cfg["name"]

    input_path = resolve_input_path(args.input_path)
    df = load_and_validate_data(input_path, cfg)
    gate = run_quality_gate(df, cfg)

    if not gate["passed"] and args.strict_gate:
        LOGGER.error("Quality gate failed in strict mode for %s.", horizon_name)
        return 1

    wf_summary = run_walk_forward(df, cfg, n_splits=args.n_splits)
    metrics_payload = {
        "horizon": horizon_name,
        "input_path": str(input_path),
        "quality_gate": gate,
        "walk_forward": wf_summary,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    if args.dry_run:
        LOGGER.info("Dry-run enabled; skipping artifact output for %s.", horizon_name)
        print(json.dumps(metrics_payload, ensure_ascii=False, indent=2))
        return 0

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else Path("artifacts/models") / horizon_name
    )
    model_bundle = fit_final_model(df, cfg)
    save_artifacts(output_dir, horizon_name, metrics_payload, model_bundle)
    return 0


if __name__ == "__main__":
    sys.exit(main())

