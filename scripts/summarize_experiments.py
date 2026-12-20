"""Print a Markdown table of every run's metrics in experiments/.

    python scripts/summarize_experiments.py            # validation
    python scripts/summarize_experiments.py --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = PROJECT_ROOT / "experiments"

COLUMNS = [("median_km", "Median km", "{:,.0f}"), ("mean_km", "Mean km", "{:,.0f}"),
           ("acc@1km", "≤1 km", "{:.1%}"), ("acc@25km", "≤25 km", "{:.1%}"), ("acc@100km", "≤100 km", "{:.1%}"),
           ("acc@250km", "≤250 km", "{:.1%}"), ("acc@750km", "≤750 km", "{:.1%}"),
           ("country_acc", "Country", "{:.1%}"), ("geoscore", "GeoScore", "{:,.0f}")]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--filter", default="", help="only runs whose name contains this text")
    args = p.parse_args()

    rows = []
    for f in sorted(EXPERIMENTS.glob(f"*/metrics_{args.split}.json")):
        name = f.parent.name
        if args.filter and args.filter not in name:
            continue
        rows.append((name, json.loads(f.read_text(encoding="utf-8"))))
    rows.sort(key=lambda r: r[1]["median_km"])

    print("| Run | " + " | ".join(c[1] for c in COLUMNS) + " |")
    print("|---|" + "---|" * len(COLUMNS))
    for name, m in rows:
        cells = [fmt.format(m[key]) if key in m else "–" for key, _, fmt in COLUMNS]
        print(f"| {name} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
