
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HORIZONS = ("1D", "3D", "5D", "20D")


def _to_float(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return float("nan")
    try:
        f = float(val)
        return f if math.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _is_frame_ok(frame: Dict[str, Any]) -> bool:
    q = frame.get("quality") or {}
    if bool(q.get("excluded_for_training", True)):
        return False
    bm_status = str(q.get("bm_status", "")).upper()
    if bm_status != "OK":
        return False
    bm = frame.get("benchmark") or {}
    h1d = (bm.get("horizons") or {}).get("1D") or {}
    return math.isfinite(_to_float(h1d.get("ret")))


def _build_tile_map(frame: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for tile in frame.get("tiles") or []:
        ticker = str(tile.get("ticker") or "")
        if not ticker:
            continue
        status = str(tile.get("tile_status", "OK")).upper()
        if status == "MISSING":
            continue
        out[ticker] = tile
    return out


def _extract_features(tile: Dict[str, Any]) -> List[float]:
    horizons = tile.get("horizons") or {}
    rets: List[float] = []
    rss: List[float] = []
    vols: List[float] = []

    for h in HORIZONS:
        hd = horizons.get(h) or {}
        rets.append(_to_float(hd.get("ret")))
        rss.append(_to_float(hd.get("rs")))
        vols.append(_to_float(hd.get("vol_ratio")))

    r_1d, r_3d, r_5d, r_20d = rets
    rs_1d, rs_3d, rs_5d, rs_20d = rss
    v_1d, v_3d, v_5d, v_20d = vols

    corr = _to_float(tile.get("corr"))
    th = _to_float(tile.get("th"))
    cov = _to_float(tile.get("coverage_ratio"))

    diff_3_1 = rs_3d - rs_1d if (math.isfinite(rs_3d) and math.isfinite(rs_1d)) else float("nan")
    diff_20_5 = rs_20d - rs_5d if (math.isfinite(rs_20d) and math.isfinite(rs_5d)) else float("nan")
    ret_diff_20_5 = r_20d - r_5d if (math.isfinite(r_20d) and math.isfinite(r_5d)) else float("nan")

    return [
        r_1d, r_3d, r_5d, r_20d,
        rs_1d, rs_3d, rs_5d, rs_20d,
        v_1d, v_3d, v_5d, v_20d,
        diff_3_1, diff_20_5, ret_diff_20_5,
        corr, th, cov,
    ]


def _fit_ridge_closed_form(X: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    sw = np.sqrt(np.clip(w, 1e-6, None))
    Xw = X * sw[:, None]
    yw = y * sw
    n_features = X.shape[1]
    reg = np.eye(n_features, dtype=float) * alpha
    reg[0, 0] = 0.0  # intercept term is not penalized
    return np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ yw)


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = math.sqrt(float((ra * ra).sum() * (rb * rb).sum()))
    if denom == 0.0:
        return float("nan")
    return float((ra * rb).sum()) / denom


def build_5d_dataset(
    frames: List[Dict[str, Any]],
    horizon_steps: int = 5,
    min_coverage: float = 0.60,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    # Sort chronologically by date string (YYYY-MM-DD)
    ordered = sorted(frames, key=lambda f: str(f.get("date") or ""))
    ok_flags = [_is_frame_ok(f) for f in ordered]
    tile_maps = [_build_tile_map(f) for f in ordered]

    X_rows: List[List[float]] = []
    y_rows: List[float] = []
    w_rows: List[float] = []
    dates: List[str] = []
    tickers: List[str] = []

    n_frames = len(ordered)
    for i in range(n_frames):
        j = i + horizon_steps
        if j >= n_frames:
            break
        if not ok_flags[i] or not ok_flags[j]:
            continue
        # Disallow any excluded/non-OK frame inside the forward window
        if not all(ok_flags[k] for k in range(i, j + 1)):
            continue

        date_i = str(ordered[i].get("date") or "")
        map_i = tile_maps[i]
        map_j = tile_maps[j]

        for ticker, tile_i in map_i.items():
            tile_j = map_j.get(ticker)
            if tile_j is None:
                continue

            cov = _to_float(tile_i.get("coverage_ratio"))
            if math.isfinite(cov) and cov < min_coverage:
                continue

            rs_i = _to_float(((tile_i.get("horizons") or {}).get("5D") or {}).get("rs"))
            rs_j = _to_float(((tile_j.get("horizons") or {}).get("5D") or {}).get("rs"))
            if not (math.isfinite(rs_i) and math.isfinite(rs_j)):
                continue

            feats = _extract_features(tile_i)
            # Require core 5D RS and at least one return feature
            if not math.isfinite(feats[6]) or not math.isfinite(feats[2]):
                continue

            target_delta_rs = rs_j - rs_i
            weight = min(1.0, (cov if math.isfinite(cov) else 0.8) / 0.8)

            X_rows.append(feats)
            y_rows.append(target_delta_rs)
            w_rows.append(weight)
            dates.append(date_i)
            tickers.append(ticker)

    if not X_rows:
        return (
            np.empty((0, 19), dtype=float),
            np.empty((0,), dtype=float),
            np.empty((0,), dtype=float),
            [],
            [],
        )

    X_raw = np.array(X_rows, dtype=float)
    # Column-wise median imputation for remaining NaNs (fit-safe later inside fold)
    col_medians = np.nanmedian(X_raw, axis=0)
    col_medians = np.where(np.isfinite(col_medians), col_medians, 0.0)
    nan_mask = ~np.isfinite(X_raw)
    X_raw[nan_mask] = np.take(col_medians, np.where(nan_mask)[1])

    # Prepend intercept column
    X = np.column_stack([np.ones(X_raw.shape[0], dtype=float), X_raw])
    return X, np.array(y_rows, dtype=float), np.array(w_rows, dtype=float), dates, tickers


def evaluate_walk_forward(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    dates: List[str],
    alpha: float = 10.0,
    min_train_samples: int = 100,
) -> Dict[str, Any]:
    unique_dates = sorted(set(dates))
    preds: List[float] = []
    trues: List[float] = []
    eval_dates: List[str] = []

    date_arr = np.array(dates)
    for idx in range(len(unique_dates)):
        test_date = unique_dates[idx]
        # Purged gap of 5 dates before test_date to avoid overlapping 5D label leakage
        cutoff_idx = idx - 5
        if cutoff_idx <= 0:
            continue
        allowed_train_dates = set(unique_dates[:cutoff_idx])
        train_mask = np.array([d in allowed_train_dates for d in date_arr], dtype=bool)
        test_mask = date_arr == test_date

        if int(train_mask.sum()) < min_train_samples or int(test_mask.sum()) == 0:
            continue

        X_tr, y_tr, w_tr = X[train_mask], y[train_mask], w[train_mask]
        # Standardize non-intercept features using train stats only
        mu = X_tr[:, 1:].mean(axis=0)
        sd = X_tr[:, 1:].std(axis=0)
        sd = np.where(sd > 1e-9, sd, 1.0)

        X_tr_s = X_tr.copy()
        X_tr_s[:, 1:] = (X_tr[:, 1:] - mu) / sd

        X_te = X[test_mask].copy()
        X_te[:, 1:] = (X_te[:, 1:] - mu) / sd

        beta = _fit_ridge_closed_form(X_tr_s, y_tr, w_tr, alpha=alpha)
        y_hat = X_te @ beta

        preds.extend(y_hat.tolist())
        trues.extend(y[test_mask].tolist())
        eval_dates.extend([test_date] * int(test_mask.sum()))

    if not preds:
        return {
            "status": "INSUFFICIENT_HISTORY",
            "total_samples": int(len(y)),
            "unique_dates": len(unique_dates),
            "min_train_samples": min_train_samples,
            "evaluated_samples": 0,
        }

    p_arr = np.array(preds, dtype=float)
    t_arr = np.array(trues, dtype=float)
    mae = float(np.mean(np.abs(p_arr - t_arr)))
    rmse = float(np.sqrt(np.mean((p_arr - t_arr) ** 2)))
    dir_acc = float(np.mean(np.sign(p_arr) == np.sign(t_arr)))
    ic = _spearman_corr(p_arr, t_arr)

    return {
        "status": "OK",
        "total_samples": int(len(y)),
        "unique_dates": len(unique_dates),
        "evaluated_samples": int(len(preds)),
        "evaluated_dates": len(set(eval_dates)),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "directional_accuracy": round(dir_acc, 4),
        "rank_ic": round(ic, 4) if math.isfinite(ic) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="5D Ridge baseline evaluation with quality gates.")
    parser.add_argument("--input", default="data/heatmap_dataset_v1.json")
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--min-coverage", type=float, default=0.60)
    parser.add_argument("--min-train-samples", type=int, default=100)
    parser.add_argument("--report-out", default="")
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    frames = payload.get("frames") or []

    X, y, w, dates, _ = build_5d_dataset(
        frames=frames,
        horizon_steps=5,
        min_coverage=args.min_coverage,
    )
    report = evaluate_walk_forward(
        X=X,
        y=y,
        w=w,
        dates=dates,
        alpha=args.alpha,
        min_train_samples=args.min_train_samples,
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.report_out:
        out_path = Path(args.report_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
