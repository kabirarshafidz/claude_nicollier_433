"""Second decoding pass: one full-resolution keyframe per second (JPEG) and
the soundtrack as 16 kHz mono PCM.

For each ``<id>.mp4`` writes into ``<out>/``:
    keyframes/<id>_key.npz   times (n,), offsets (n+1,), jpeg (bytes as uint8)
    audio/<id>.wav           16 kHz mono int16

Keyframes feed SigLIP (semantic content) and OCR (credits, names on screen);
audio feeds Whisper (speech, language) and simple audio features.

Usage:
    python scripts/extract_keyframes_audio.py --videos data/videos --out outputs --workers 36
"""

from __future__ import annotations

import argparse
import io
import time
import wave
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import av
import numpy as np
from PIL import Image

SAMPLE_RATE = 16000


def keyframes(path: Path, period: float = 1.0, quality: int = 90) -> dict[str, np.ndarray]:
    times, blobs = [], []
    next_t = 0.0
    with av.open(str(path), metadata_errors="replace") as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            if frame.time is None or frame.time + 1e-6 < next_t:
                continue
            buf = io.BytesIO()
            Image.fromarray(frame.to_ndarray(format="rgb24")).save(buf, format="JPEG", quality=quality)
            times.append(float(frame.time))
            blobs.append(np.frombuffer(buf.getvalue(), dtype=np.uint8))
            next_t = (np.floor(frame.time / period) + 1) * period
    offsets = np.concatenate([[0], np.cumsum([len(b) for b in blobs])]).astype(np.int64)
    jpeg = np.concatenate(blobs) if blobs else np.empty(0, np.uint8)
    return {"times": np.asarray(times), "offsets": offsets, "jpeg": jpeg}


def audio(path: Path, dest: Path) -> float:
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    chunks = []
    with av.open(str(path), metadata_errors="replace") as container:
        if not container.streams.audio:
            return 0.0
        for frame in container.decode(container.streams.audio[0]):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    pcm = np.concatenate(chunks).astype(np.int16) if chunks else np.empty(0, np.int16)
    with wave.open(str(dest), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    return len(pcm) / SAMPLE_RATE


def process(video: Path, out: Path) -> tuple[str, int, float, float]:
    start = time.time()
    k = keyframes(video)
    np.savez(out / "keyframes" / f"{video.stem}_key.npz", **k)
    seconds = audio(video, out / "audio" / f"{video.stem}.wav")
    return video.stem, len(k["times"]), seconds, time.time() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    (args.out / "keyframes").mkdir(parents=True, exist_ok=True)
    (args.out / "audio").mkdir(parents=True, exist_ok=True)

    videos = sorted(args.videos.glob("*.mp4"), key=lambda p: -p.stat().st_size)
    if not args.overwrite:
        videos = [v for v in videos if not (args.out / "audio" / f"{v.stem}.wav").exists()]
    print(f"videos to process: {len(videos)} with {args.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process, v, args.out): v for v in videos}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                stem, n, secs, took = future.result()
                print(f"[{i}/{len(videos)}] {stem}: {n} keyframes, {secs / 60:.1f} min audio, {took:.0f} s", flush=True)
            except Exception as error:
                print(f"[{i}/{len(videos)}] {futures[future].stem}: FAILED {type(error).__name__}: {error}", flush=True)
    print(f"DONE in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
