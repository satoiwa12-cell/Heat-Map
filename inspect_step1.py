cd /path/to/Heat-Map
python - <<'PY'
import json
from pathlib import Path

dataset_path = Path("data/heatmap_dataset_v1.json")
data = json.loads(dataset_path.read_text(encoding="utf-8"))
frame = data["frames"][-1]
target_tickers = {"1615.T", "1632.T", "1623.T", "1622.T", "1540.T", "1357.T"}

print(f"calendar_as_of: {data.get('calendar_as_of')} / frame_date: {frame.get('date')}")
for tile in frame.get("tiles", []):
    t = tile.get("ticker")
    if t in target_tickers:
        h5 = tile.get("horizons", {}).get("5D", {})
        print(
            f"{t:7s} | src={tile.get('src'):3s} | flags={tile.get('flags')} "
            f"| vol_ratio={h5.get('vol_ratio')} | ret={h5.get('ret')} | rs={h5.get('rs')} | sig={h5.get('signal')}"
        )
PY
