"""Read technical metadata of every video and compare it with the index.

Writes ``<out>/video_meta.csv`` (one row per video: duration, frame rate,
resolution, embedded start timecode) and prints aggregate checks only:
does the index fit inside each video, or are the timecodes shifted?

Usage:
    python scripts/probe_videos.py --videos data/videos \
        --labels data/Indexation_selection.csv --out outputs
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pandas as pd

from nicollier.labels import group_by_file, label_timebase, load_segments, segments_to_seconds


def probe(path: Path) -> dict:
    # Some files carry Latin-1 metadata (accents): do not fail on them.
    with av.open(str(path), metadata_errors="replace") as container:
        video = container.streams.video[0]
        rate = video.average_rate or video.guessed_rate or Fraction(0)
        duration = (
            float(video.duration * video.time_base) if video.duration is not None else (container.duration or 0) / 1e6
        )
        tags = {**container.metadata, **video.metadata}
        timecode = tags.get("timecode", "")
        if not timecode:
            for stream in container.streams:
                timecode = stream.metadata.get("timecode", "") or timecode
        return {
            "file_id": path.stem,
            "duration": duration,
            "fps": float(rate) if rate else np.nan,
            "fps_exact": str(rate),
            "width": video.codec_context.width,
            "height": video.codec_context.height,
            "codec": video.codec_context.name,
            "has_audio": len(container.streams.audio) > 0,
            "embedded_timecode": timecode,
            "size_mb": path.stat().st_size / 1e6,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in sorted(args.videos.glob("*.mp4"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0):
        try:
            rows.append(probe(path))
        except Exception as error:  # report, do not crash on one broken file
            print(f"cannot probe {path.name}: {type(error).__name__}: {error}")
    meta = pd.DataFrame(rows)

    by_file = group_by_file(load_segments(args.labels)[0])
    checks = []
    for rec in meta.to_dict("records"):
        segs = by_file.get(rec["file_id"], [])
        if not segs or not rec["fps"] == rec["fps"]:
            continue
        fps = rec["fps"]
        spans = segments_to_seconds(segs, fps)
        first, last = spans["start"].min(), spans["end"].max()
        max_frame = max(max(s.tc_in.frames, s.tc_out.frames) for s in segs)
        checks.append(
            {
                "file_id": rec["file_id"],
                "first_tc_s": first,
                "last_tc_s": last,
                "duration": rec["duration"],
                "overshoot_s": last - rec["duration"],
                "first_tc_hour": int(first // 3600),
                "frame_field_ok": max_frame < round(fps),
                "label_timebase": round(label_timebase(segs, fps), 2),
                "drop_notation": any(s.tc_in.drop_frame for s in segs),
            }
        )
    check = pd.DataFrame(checks)
    meta = meta.merge(check, on=["file_id", "duration"], how="left")
    meta.to_csv(args.out / "video_meta.csv", index=False)

    print(f"videos probed: {len(meta)}   with labels: {len(check)}")
    print(
        f"total duration: {meta['duration'].sum() / 3600:.1f} h   "
        f"median: {meta['duration'].median() / 60:.1f} min   max: {meta['duration'].max() / 60:.1f} min"
    )
    print("frame rates:", meta["fps_exact"].value_counts().to_dict())
    print("resolutions:", (meta["width"].astype(str) + "x" + meta["height"].astype(str)).value_counts().to_dict())
    print("codecs:", meta["codec"].value_counts().to_dict(), "  with audio:", int(meta["has_audio"].sum()))
    print(
        "embedded timecode present:",
        int((meta["embedded_timecode"] != "").sum()),
        "  values:",
        meta.loc[meta["embedded_timecode"] != "", "embedded_timecode"].value_counts().head(8).to_dict(),
    )
    if len(check):
        print("\n== Does the index fit in the video? ==")
        print(f"last tc_out <= duration + 1 s: {(check['overshoot_s'] <= 1).sum()} / {len(check)}")
        bad = check[check["overshoot_s"] > 1]
        if len(bad):
            print(
                f"overshoot (s) for the others: min={bad['overshoot_s'].min():.0f} "
                f"median={bad['overshoot_s'].median():.0f} max={bad['overshoot_s'].max():.0f}"
            )
            print("first tc hour of overshooting files:", bad["first_tc_hour"].value_counts().to_dict())
            print("overshooting file ids:", bad["file_id"].tolist())
        print("first tc hour (all files):", check["first_tc_hour"].value_counts().to_dict())
        print(f"frame field < nominal fps: {check['frame_field_ok'].sum()} / {len(check)}")
        print("label timebase vs video fps:", meta.groupby(["fps_exact", "label_timebase"]).size().to_dict())
        print(
            "files whose index uses a 30 fps timebase on a 25 fps video:",
            meta.loc[(meta["fps_exact"] == "25") & (meta["label_timebase"] == 30.0), "file_id"].tolist(),
        )
        print("drop-frame notation vs fps:", meta.groupby(["drop_notation", "fps_exact"]).size().to_dict())


if __name__ == "__main__":
    main()
