from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Archive latest SPDR dataset frame")
    parser.add_argument("--input", type=Path, default=Path("data/spdr_dataset_v1.json"))
    parser.add_argument("--archive-dir", type=Path, default=Path("data/archive/spdr"))
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Missing input dataset: {args.input}")

    ds = json.loads(args.input.read_text(encoding="utf-8"))
    frames = ds.get("frames") or []
    if not frames:
        raise SystemExit("No frames to archive")

    latest_date = str(frames[-1]["date"])
    args.archive_dir.mkdir(parents=True, exist_ok=True)
    out = args.archive_dir / f"{latest_date}.json"
    out.write_text(json.dumps(ds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Archived snapshot: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
