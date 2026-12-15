"""Final catalogue: predicted segments, categories and descriptions, in the
format of the archivists' index.

Reads the predicted segments and categories of scripts/pipeline_e2e.py
(<out>/cache/pred_segments.pkl) and the descriptions given in --descriptions.

Usage (final descriptions D6, vlm_hybrid, as in slurm/reproduce.sbatch, step 7):
    python scripts/write_catalogue.py --meta outputs/video_meta.csv --out outputs \
        --descriptions outputs/describe_pred/vlm_hybrid.json

Writes <out>/catalogue/catalogue_described.xlsx (stays on SCITAS). Prints counts only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from nicollier.catalogue import catalogue_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--descriptions", required=True, type=Path)
    args = parser.parse_args()
    pred = pd.read_pickle(args.out / "cache" / "pred_segments.pkl")
    fps = pd.read_csv(args.meta, dtype={"file_id": str}).set_index("file_id")["fps"].to_dict()
    descriptions = json.loads(args.descriptions.read_text())
    table = catalogue_table(pred, fps, descriptions)
    path = args.out / "catalogue" / "catalogue_described.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_excel(path, index=False)
    filled = (table["commentaire en"] != "").mean()
    print(f"catalogue: {len(table)} segments, {table['fichier'].nunique()} videos, described: {filled:.1%}")


if __name__ == "__main__":
    main()
