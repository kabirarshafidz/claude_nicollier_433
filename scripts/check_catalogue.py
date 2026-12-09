"""Format checks of a catalogue written by scripts/write_catalogue.py.

Checks (counts only, no archive content is printed):
  * the columns are exactly those of the archivists' index;
  * every timecode parses, uses drop-frame notation (";") exactly for NTSC
    videos, and tc out >= tc in;
  * segments of a video are in order and do not overlap;
  * categories are labels of the index; comments are not empty (unless --no-comments).

Usage:
    python scripts/check_catalogue.py --labels data/Indexation_selection.csv --meta outputs/video_meta.csv \
        --catalogue outputs/catalogue/catalogue_described.xlsx
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from nicollier.catalogue import COLUMNS
from nicollier.labels import read_label_table
from nicollier.timecode import parse_timecode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--catalogue", required=True)
    parser.add_argument(
        "--no-comments", action="store_true", help="catalogue without descriptions (catalogue_predicted)"
    )
    args = parser.parse_args()
    cat = pd.read_excel(args.catalogue, dtype={"fichier": str})
    fps = pd.read_csv(args.meta, dtype={"file_id": str}).set_index("file_id")["fps"].to_dict()
    categories = set(read_label_table(args.labels)["category"].dropna())
    problems: dict[str, int] = {}

    def fail(name: str, n: int = 1) -> None:
        problems[name] = problems.get(name, 0) + n

    if tuple(cat.columns) != COLUMNS:
        fail("columns differ from the index")
    for f, g in cat.groupby("fichier"):
        rate = float(fps[f])
        ntsc = abs(rate - 30000 / 1001) < 1e-3
        prev_out = -1.0
        if list(g["ordre"]) != list(range(1, len(g) + 1)):
            fail("order numbers not 1..n")
        for row in g.itertuples(index=False):
            tin, tout = str(row[2]), str(row[3])
            if (";" in tin) != ntsc or (";" in tout) != ntsc:
                fail("drop-frame notation inconsistent with fps")
            try:
                a, b = parse_timecode(tin).to_seconds(rate), parse_timecode(tout).to_seconds(rate)
            except ValueError:
                fail("unreadable timecode")
                continue
            if b < a:
                fail("tc out before tc in")
            if a <= prev_out:
                fail("overlap with the previous segment")
            prev_out = b
    fail("category not in the index", int((~cat["intitulé event"].isin(categories)).sum()))
    for col in () if args.no_comments else ("commentaire fr", "commentaire en"):
        fail(f"empty {col}", int(cat[col].astype(object).fillna("").astype(str).str.strip().eq("").sum()))
    problems = {k: v for k, v in problems.items() if v}
    print(f"catalogue: {len(cat)} segments, {cat['fichier'].nunique()} videos")
    if problems:
        for k, v in problems.items():
            print(f"  FAIL {k}: {v}")
        sys.exit(1)
    print("  all checks passed")


if __name__ == "__main__":
    main()
