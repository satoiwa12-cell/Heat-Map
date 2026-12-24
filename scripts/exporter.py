from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional


def _clean_float(val: Optional[float], digits: int = 6) -> Optional[float]:
    if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
        return None
    return round(float(val), digits)


def validate_dataset_payload(payload: Dict[str, Any]) -> None:
    if payload.get("schema_version") != "1.0.0":
        raise ValueError(f"Unsupported schema_version: {payload.get('schema_version')}")
    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("frames must be a non-empty list")
    for frame in frames:
        if "date" not in frame or "benchmark" not in frame or "tiles" not in frame:
            raise ValueError("frame missing required keys (date/benchmark/tiles)")
        if "horizons" not in frame["benchmark"]:
            raise ValueError("benchmark missing horizons")


def build_horizon_entry(
    ret: Optional[float],
    rs: Optional[float],
    vol_ratio: Optional[float],
    signal: str,
) -> Dict[str, Any]:
    return {
        "ret": _clean_float(ret, 6),
        "rs": _clean_float(rs, 6),
        "vol_ratio": _clean_float(vol_ratio, 4),
        "signal": signal,
    }


def write_dataset_outputs(
    payload: Dict[str, Any],
    latest_path: Path,
    archive_dir: Optional[Path] = None,
) -> None:
    validate_dataset_payload(payload)
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    latest_path.write_text(serialized, encoding="utf-8")

    if archive_dir is not None:
        archive_dir.mkdir(parents=True, exist_ok=True)
        calendar_as_of = str(payload["calendar_as_of"])
        archive_file = archive_dir / f"{calendar_as_of}.json"
        archive_file.write_text(serialized, encoding="utf-8")
