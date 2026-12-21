"""Формулы (matplotlib mathtext, шрифт STIX, близкий к Times New Roman) → PNG 300 dpi.

    uv run --with matplotlib python eqs.py список.json

список.json: [{"tex": "...", "out": "путь.png"}, ...]
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "STIXGeneral"

for item in json.load(open(sys.argv[1], encoding="utf-8")):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${item['tex']}$", fontsize=14)
    fig.savefig(item["out"], dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print("eq", item["out"])
