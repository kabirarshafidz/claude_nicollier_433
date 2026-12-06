"""Loading the archivists' index (``Indexation_selection.csv``) and turning it
into a reference for evaluation.

Each row of the index is one editorial segment of one video file::

    ordre | fichier | tc in | tc out | intitulé event | commentaire fr | commentaire en

Two properties of this index matter for evaluation:

* segments are editorial units (a training sequence, an interview, the
  opening credits), so one segment usually contains many camera shots;
* the indexing is selective: some parts of a video are not indexed at all.
  Predictions inside these gaps cannot be judged and must be ignored.
"""

from __future__ import annotations

import csv
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nicollier.timecode import Timecode, parse_timecode

NTSC_FPS = 30000 / 1001

# Normalized spreadsheet header -> canonical column name.
COLUMN_ALIASES = {
    "ordre": "order",
    "fichier": "file_id",
    "tc_in": "tc_in",
    "tc_out": "tc_out",
    "intitule_event": "category",
    "commentaire_fr": "desc_fr",
    "commentaire_en": "desc_en",
}
REQUIRED_COLUMNS = ("file_id", "tc_in", "tc_out", "category")


@dataclass(frozen=True)
class Segment:
    file_id: str
    order: int | None
    tc_in: Timecode
    tc_out: Timecode
    category: str
    desc_fr: str
    desc_en: str
    row: int  # 1-based row number in the spreadsheet (header = row 1)


@dataclass(frozen=True)
class LabelIssue:
    row: int
    message: str


@dataclass
class Reference:
    """Ground truth boundaries of one video, in seconds.

    ``required``: boundaries between two contiguous indexed segments. A method
    must find them (missed = false negative).
    ``optional``: edges of a non-indexed gap. Nobody judged what happens there,
    so finding them is not rewarded and not penalized.
    ``ignore``: non-indexed time intervals; predictions inside are discarded.
    """

    required: np.ndarray
    optional: np.ndarray
    ignore: list[tuple[float, float]] = field(default_factory=list)


def normalize_header(name: str) -> str:
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower().strip()
    out = "".join(c if c.isalnum() else "_" for c in text)
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def normalize_file_id(value: str) -> str:
    text = str(value).strip()
    for suffix in (".mp4", ".MP4", ".0"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    return text


def _read_csv(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with open(path, encoding=encoding, newline="") as f:
                sample = f.read(8192)
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
            except csv.Error:
                delimiter = ","
            return pd.read_csv(
                path, sep=delimiter, dtype=str, keep_default_na=False, encoding=encoding
            )
        except UnicodeDecodeError as error:
            last_error = error
    raise ValueError(f"cannot decode {path}") from last_error


def read_label_table(path: str | Path) -> pd.DataFrame:
    """Read the index (CSV or Excel) with canonical column names, as strings."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        table = pd.read_excel(path, dtype=str, keep_default_na=False)
    else:
        table = _read_csv(path)
    renamed = {}
    for column in table.columns:
        canonical = COLUMN_ALIASES.get(normalize_header(column))
        if canonical is not None and canonical not in renamed.values():
            renamed[column] = canonical
    table = table.rename(columns=renamed)
    missing = [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"missing columns {missing}; found {list(table.columns)}")
    for column in ("order", "desc_fr", "desc_en"):
        if column not in table.columns:
            table[column] = ""
    table = table[["order", "file_id", "tc_in", "tc_out", "category", "desc_fr", "desc_en"]]
    table = table.apply(lambda col: col.astype(str).str.strip())
    table.insert(0, "row", np.arange(2, len(table) + 2))
    empty = (table["file_id"] == "") & (table["tc_in"] == "") & (table["tc_out"] == "")
    return table[~empty].reset_index(drop=True)


def load_segments(path: str | Path) -> tuple[list[Segment], list[LabelIssue]]:
    """Parse every row; rows that cannot be parsed are reported, not raised."""
    segments: list[Segment] = []
    issues: list[LabelIssue] = []
    for rec in read_label_table(path).to_dict("records"):
        row = int(rec["row"])
        try:
            tc_in = parse_timecode(rec["tc_in"])
            tc_out = parse_timecode(rec["tc_out"])
        except ValueError as error:
            issues.append(LabelIssue(row, f"timecode: {error}"))
            continue
        file_id = normalize_file_id(rec["file_id"])
        if not file_id:
            issues.append(LabelIssue(row, "empty file id"))
            continue
        try:
            order = int(float(rec["order"])) if rec["order"] else None
        except ValueError:
            order = None
            issues.append(LabelIssue(row, f"order is not a number: {rec['order']!r}"))
        if not rec["category"]:
            issues.append(LabelIssue(row, "empty category"))
        segments.append(
            Segment(file_id, order, tc_in, tc_out, rec["category"], rec["desc_fr"], rec["desc_en"], row)
        )
    return segments, issues


def group_by_file(segments: list[Segment]) -> dict[str, list[Segment]]:
    groups: dict[str, list[Segment]] = {}
    for seg in segments:
        groups.setdefault(seg.file_id, []).append(seg)
    return groups


def guess_fps(segments: list[Segment]) -> float:
    """Frame rate guess when the video file is not available.

    Drop-frame notation or a frame field above 24 means NTSC (29.97 fps),
    otherwise PAL (25 fps). The real rate read from the file always wins.
    """
    if any(s.tc_in.drop_frame or s.tc_out.drop_frame for s in segments):
        return NTSC_FPS
    max_frame = max(max(s.tc_in.frames, s.tc_out.frames) for s in segments)
    return NTSC_FPS if max_frame >= 25 else 25.0


def label_timebase(segments: list[Segment], video_fps: float) -> float:
    """Frame rate in which the timecodes of one file were written.

    * drop-frame notation: 29.97 fps;
    * frame fields that fit the video rate: the video rate;
    * otherwise (e.g. frame field 27 on a 25 fps PAL video) the index was
      written in a 30 fps timebase, so ``HH:MM:SS`` stays wall-clock time.
    """
    if any(s.tc_in.drop_frame or s.tc_out.drop_frame for s in segments):
        return NTSC_FPS
    max_frame = max(max(s.tc_in.frames, s.tc_out.frames) for s in segments)
    if max_frame < round(video_fps):
        return video_fps
    return 30.0


def segments_to_seconds(segments: list[Segment], fps: float) -> pd.DataFrame:
    """Segments of ONE file as a table with ``start`` and ``end`` in seconds, sorted.

    ``fps`` is the frame rate of the video; the timebase of the timecodes is
    inferred with :func:`label_timebase`.
    """
    base = label_timebase(segments, fps)
    rows = [
        {
            "row": s.row,
            "order": s.order,
            "start": s.tc_in.to_seconds(base),
            "end": s.tc_out.to_seconds(base) + 1.0 / base,  # tc out is the last frame, inclusive
            "category": s.category,
        }
        for s in segments
    ]
    return pd.DataFrame(rows).sort_values(["start", "end"]).reset_index(drop=True)


def build_reference(
    spans: pd.DataFrame, contiguity_tol: float = 1.0, duration: float | None = None
) -> Reference:
    """Ground truth boundaries from the ``start``/``end`` table of one file.

    Two consecutive segments separated by at most ``contiguity_tol`` seconds
    (or overlapping) share a required boundary. A larger gap is a non-indexed
    interval: its two edges are optional and its inside is ignored.
    """
    starts = spans["start"].to_numpy(dtype=float)
    ends = spans["end"].to_numpy(dtype=float)
    required: list[float] = []
    optional: list[float] = []
    ignore: list[tuple[float, float]] = []
    if len(starts) == 0:
        return Reference(np.array([]), np.array([]), [(0.0, float("inf"))])

    if starts[0] > contiguity_tol:
        optional.append(starts[0])
        ignore.append((0.0, starts[0]))
    for prev_end, next_start in zip(ends[:-1], starts[1:]):
        if next_start - prev_end <= contiguity_tol:
            required.append((prev_end + next_start) / 2)
        else:
            optional.extend([prev_end, next_start])
            ignore.append((prev_end, next_start))
    if duration is None or ends[-1] < duration - contiguity_tol:
        optional.append(ends[-1])
        ignore.append((ends[-1], float("inf") if duration is None else duration))
    return Reference(np.array(required), np.array(optional), ignore)
