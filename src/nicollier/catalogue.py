"""Catalogue in the format of the archivists' index (Indexation_selection)."""

from __future__ import annotations

import pandas as pd

from nicollier.timecode import seconds_to_timecode

COLUMNS = ("ordre", "fichier", "tc in", "tc out", "intitulé event", "commentaire fr", "commentaire en")


def segment_key(file_id: str, order: int) -> str:
    return f"{file_id}:{order}"


def catalogue_table(pred: pd.DataFrame, fps: dict[str, float], descriptions: dict | None = None) -> pd.DataFrame:
    """One row per predicted segment (``file_id``, ``start``, ``end``, ``pred``).

    Timecodes use drop-frame notation (``;``) for NTSC videos, like the index;
    ``tc out`` is the last frame of the segment. ``descriptions`` maps segment
    keys to {"en", "fr"}.
    """
    records = []
    for f in sorted(pred["file_id"].unique(), key=lambda x: int(x) if x.isdigit() else x):
        rate = float(fps[f])
        drop_frame = abs(rate - 30000 / 1001) < 1e-3
        p = pred[pred["file_id"] == f].sort_values("start")
        for order, seg in enumerate(p.itertuples(), 1):
            last_frame = max(seg.start, seg.end - 1.0 / rate)
            d = (descriptions or {}).get(segment_key(f, order), {})
            records.append(
                {
                    "ordre": order,
                    "fichier": int(f) if f.isdigit() else f,
                    "tc in": str(seconds_to_timecode(seg.start, rate, drop_frame)),
                    "tc out": str(seconds_to_timecode(last_frame, rate, drop_frame)),
                    "intitulé event": seg.pred,
                    "commentaire fr": d.get("fr", ""),
                    "commentaire en": d.get("en", ""),
                }
            )
    return pd.DataFrame(records, columns=list(COLUMNS))
