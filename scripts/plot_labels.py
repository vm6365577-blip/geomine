"""Step 1.8: eyeball check - grid footprint with IOCG deposits on top."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
g = pd.read_parquet(ROOT / "data/interim/grid.parquet")
d = pd.read_parquet(ROOT / "data/interim/deposits_iocg.parquet")

fig, ax = plt.subplots(figsize=(9, 7.5))
ax.scatter(g.lon, g.lat, s=0.05, c="#d9d9d9", rasterized=True, label=f"grid cells ({len(g):,})")
for src, style in {"principal": dict(c="#c0392b", marker="o"), "related": dict(c="#2471a3", marker="^")}.items():
    s = d[d.label_source == src]
    ax.scatter(s.lon, s.lat, s=28, edgecolor="k", linewidth=0.4, label=f"IOCG {src} ({len(s)})", **style)
for name, lon, lat in [("Tennant Creek", 134.19, -19.65), ("Cloncurry", 140.50, -20.70), ("Mount Isa", 139.49, -20.73)]:
    ax.annotate(name, (lon, lat), xytext=(6, 6), textcoords="offset points", fontsize=9)
ax.set(xlabel="Longitude", ylabel="Latitude", title="Study grid (2 km, EPSG:3577) and IOCG labels", aspect="equal")
ax.legend(loc="upper right", fontsize=8)
out = ROOT / "reports/figures/deposits_check.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"wrote {out.relative_to(ROOT)}")
