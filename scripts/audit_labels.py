"""Aggregate statistics of the archivists' index.

NDA: this script only prints counts, durations and category names, never the
descriptions, so its output can be shared with the team and pasted in notes.

Usage:
    python scripts/audit_labels.py --labels data/Indexation_selection.csv
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import pandas as pd

from nicollier.labels import (
    build_reference,
    group_by_file,
    guess_fps,
    load_segments,
    segments_to_seconds,
)


def describe(values: list[float]) -> str:
    if not values:
        return "n/a"
    a = np.asarray(values)
    return (
        f"n={len(a)}  min={a.min():.1f}  median={np.median(a):.1f}  "
        f"mean={a.mean():.1f}  max={a.max():.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", required=True)
    parser.add_argument("--contiguity-tol", type=float, default=1.0)
    args = parser.parse_args()

    segments, issues = load_segments(args.labels)
    by_file = group_by_file(segments)

    print("== Rows ==")
    print(f"segments parsed: {len(segments)}   issues: {len(issues)}   files: {len(by_file)}")
    for issue in issues[:20]:
        print(f"  row {issue.row}: {issue.message}")

    print("\n== Categories (count, total minutes, median segment seconds) ==")
    per_cat: dict[str, list[float]] = {}
    fps_by_file = {}
    tables = []
    for file_id, segs in by_file.items():
        fps = guess_fps(segs)
        fps_by_file[file_id] = fps
        table = segments_to_seconds(segs, fps)
        table["file_id"] = file_id
        tables.append(table)
    spans = pd.concat(tables, ignore_index=True)
    spans["duration"] = spans["end"] - spans["start"]
    for cat, group in spans.groupby("category"):
        per_cat[cat] = group["duration"].tolist()
        print(
            f"  {cat!r:30s} {len(group):5d}  {group['duration'].sum() / 60:8.1f} min"
            f"  {group['duration'].median():8.1f} s"
        )

    print("\n== Timecodes ==")
    drop = sum(s.tc_in.drop_frame or s.tc_out.drop_frame for s in segments)
    print(f"segments in drop-frame notation (;): {drop} / {len(segments)}")
    print(f"guessed fps per file: {dict(Counter(round(f, 2) for f in fps_by_file.values()))}")
    bad = spans[spans["duration"] <= 0]
    print(f"segments with tc out <= tc in: {len(bad)}  (rows {bad['row'].tolist()[:20]})")

    print("\n== Structure per file ==")
    n_required, n_optional, gaps, overlaps, order_breaks = 0, 0, [], 0, 0
    per_file_counts = []
    for file_id, segs in by_file.items():
        table = spans[spans["file_id"] == file_id].sort_values("start")
        ref = build_reference(table, contiguity_tol=args.contiguity_tol)
        n_required += len(ref.required)
        n_optional += len(ref.optional)
        starts, ends = table["start"].to_numpy(), table["end"].to_numpy()
        between = starts[1:] - ends[:-1]
        overlaps += int((between < -1e-6).sum())
        gaps += [g for g in between if g > args.contiguity_tol]
        orders = [s.order for s in sorted(segs, key=lambda s: s.tc_in.frame_index(round(fps_by_file[file_id])))]
        if None not in orders and orders != sorted(orders):
            order_breaks += 1
        per_file_counts.append(len(segs))
    print(f"segments per file: {describe(per_file_counts)}")
    print(f"required boundaries: {n_required}   optional (gap edges): {n_optional}")
    print(f"non-indexed gaps > {args.contiguity_tol}s between segments: {describe(gaps)}")
    print(f"overlapping consecutive segments: {overlaps}")
    print(f"files where 'ordre' is not increasing with time: {order_breaks}")
    indexed = spans.groupby("file_id").apply(lambda t: (t["end"] - t["start"]).sum(), include_groups=False)
    print(f"indexed minutes per file: {describe((indexed / 60).tolist())}")

    print("\n== Segment durations (s) by category ==")
    for cat, values in per_cat.items():
        print(f"  {cat!r:30s} {describe(values)}")

    print("\n== Descriptions (presence only) ==")
    print(f"non-empty fr: {sum(bool(s.desc_fr) for s in segments)}   en: {sum(bool(s.desc_en) for s in segments)}")


if __name__ == "__main__":
    main()
