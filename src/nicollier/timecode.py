"""SMPTE timecode parsing and formatting.

The archivists' spreadsheet uses two notations:

* ``HH:MM:SS:FF`` for non-drop-frame timecode,
* ``HH;MM;SS;FF`` for drop-frame timecode (29.97 or 59.94 fps).

A timecode is a frame label, not a duration. To turn it into seconds we first
compute the frame index (taking dropped labels into account), then divide by
the real frame rate of the video file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TC_RE = re.compile(r"^\s*(\d{1,2})([:;])(\d{2})([:;])(\d{2})([:;])(\d{2,3})\s*$")


@dataclass(frozen=True)
class Timecode:
    hours: int
    minutes: int
    seconds: int
    frames: int
    drop_frame: bool

    def frame_index(self, nominal_fps: int) -> int:
        """Index of the frame labelled by this timecode (0 = first frame)."""
        if self.frames >= nominal_fps:
            raise ValueError(f"frame field {self.frames} is invalid at {nominal_fps} fps")
        index = ((self.hours * 60 + self.minutes) * 60 + self.seconds) * nominal_fps + self.frames
        if self.drop_frame:
            drop = _drop_per_minute(nominal_fps)
            total_minutes = 60 * self.hours + self.minutes
            index -= drop * (total_minutes - total_minutes // 10)
        return index

    def to_seconds(self, fps: float) -> float:
        """Time in seconds, for a timecode written at frame rate ``fps``.

        ``fps`` is the rate of the timecode, which is usually but not always
        the rate of the video (see ``labels.label_timebase``).
        """
        return self.frame_index(round(fps)) / fps

    def __str__(self) -> str:
        sep = ";" if self.drop_frame else ":"
        return f"{self.hours:02d}{sep}{self.minutes:02d}{sep}{self.seconds:02d}{sep}{self.frames:02d}"


def _drop_per_minute(nominal_fps: int) -> int:
    if nominal_fps % 30 != 0:
        raise ValueError(f"drop-frame timecode needs a 30 or 60 nominal fps, got {nominal_fps}")
    return 2 * nominal_fps // 30


def parse_timecode(text: str) -> Timecode:
    """Parse ``HH:MM:SS:FF`` or ``HH;MM;SS;FF`` (any ``;`` means drop-frame)."""
    match = _TC_RE.match(str(text))
    if match is None:
        raise ValueError(f"not a timecode: {text!r}")
    hh, s1, mm, s2, ss, s3, ff = match.groups()
    hours, minutes, seconds, frames = int(hh), int(mm), int(ss), int(ff)
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"minutes or seconds out of range: {text!r}")
    return Timecode(hours, minutes, seconds, frames, drop_frame=";" in (s1, s2, s3))


def frames_to_timecode(index: int, fps: float, drop_frame: bool = False) -> Timecode:
    """Inverse of :meth:`Timecode.frame_index`."""
    if index < 0:
        raise ValueError("frame index must be non-negative")
    nominal = round(fps)
    if drop_frame:
        drop = _drop_per_minute(nominal)
        per_10_min = nominal * 600 - 9 * drop
        per_min = nominal * 60 - drop
        tens, rest = divmod(index, per_10_min)
        index += 9 * drop * tens
        if rest > drop:
            index += drop * ((rest - drop) // per_min)
    frames = index % nominal
    total_seconds = index // nominal
    return Timecode(
        hours=total_seconds // 3600,
        minutes=(total_seconds // 60) % 60,
        seconds=total_seconds % 60,
        frames=frames,
        drop_frame=drop_frame,
    )


def seconds_to_timecode(seconds: float, fps: float, drop_frame: bool = False) -> Timecode:
    """Timecode of the frame displayed at time ``seconds``."""
    return frames_to_timecode(int(round(seconds * fps)), fps, drop_frame)
