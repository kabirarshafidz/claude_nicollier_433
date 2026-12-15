"""Checks to run before submitting the repository.

A private repository cannot be graded. Checks 1 to 3 read the files tracked
in the current checkout (`git ls-files` and their sizes on disk), whatever
--commit is: run the script with the commit to submit checked out. Only check 4
uses --commit (default: the current commit, `git rev-parse HEAD`). Checks:
  1. no archive data is tracked: no file with a data extension (as in
     .gitignore: videos, audio, tables, arrays, pickles, images) and nothing in
     a folder data/, outputs/, results/, frames/, keyframes/ or tasks/; images
     are allowed only under report/figures/;
  2. no tracked file is larger than --max-bytes;
  3. README.md and requirements.txt are tracked;
  4. without any credentials, https://github.com/<repo> and
     https://github.com/<repo>/tree/<commit> answer HTTP 200 (GitHub answers
     404 for a private repository or a commit that was not pushed); skipped
     with --offline.
Prints one line per check and exits with code 1 if a check fails. Reads file
names and sizes only, never file contents.

Usage:
    python scripts/check_release.py [--repo kabirarshafidz/claude_nicollier_433] [--commit <40-character hash>] \
        [--max-bytes 1000000] [--offline]
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import PurePosixPath
from typing import Callable, Iterable, Mapping, Sequence

DEFAULT_REPO = "kabirarshafidz/claude_nicollier_433"
DATA_SUFFIXES = tuple(
    ".mp4 .mov .mxf .avi .mkv .wav .mp3 .csv .tsv .xlsx .xls .jsonl .npy .npz .pt .pkl .parquet .jpg .jpeg .png".split()
)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
FORBIDDEN_DIRS = ("data", "outputs", "results", "frames", "keyframes", "tasks")
FIGURES_DIR = "report/figures/"
REQUIRED_FILES = ("README.md", "requirements.txt")
MAX_BYTES = 1_000_000


def forbidden_files(paths: Iterable[str]) -> list[str]:
    """Tracked paths that look like archive data, in the given order."""
    out = []
    for p in paths:
        path = PurePosixPath(p)
        suffix = path.suffix.lower()
        if any(part in FORBIDDEN_DIRS for part in path.parts[:-1]):
            out.append(p)
        elif suffix in IMAGE_SUFFIXES and p.startswith(FIGURES_DIR):
            continue
        elif suffix in DATA_SUFFIXES:
            out.append(p)
    return out


def large_files(sizes: Mapping[str, int], max_bytes: int = MAX_BYTES) -> list[str]:
    """Paths strictly larger than max_bytes, sorted by path."""
    return sorted(p for p, n in sizes.items() if n > max_bytes)


def missing_files(paths: Iterable[str], required: Sequence[str] = REQUIRED_FILES) -> list[str]:
    """Required files that are not tracked, in the order of required."""
    tracked = set(paths)
    return [r for r in required if r not in tracked]


def tree_url(repo: str, commit: str) -> str:
    """Submission link https://github.com/<repo>/tree/<commit>."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError(f"repository must be <owner>/<name>, got {repo!r}")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("commit must be a full 40-character lowercase hash")
    return f"https://github.com/{repo}/tree/{commit}"


def http_status(url: str, timeout: float = 20.0) -> int:
    """HTTP status of a GET without any credentials (0 if the server cannot be reached)."""
    request = urllib.request.Request(url, headers={"User-Agent": "release-check"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status
    except urllib.error.HTTPError as err:
        return err.code
    except urllib.error.URLError:
        return 0


def check_links(repo: str, commit: str, fetch: Callable[[str], int] = http_status) -> dict[str, int]:
    """Status of the repository page and of the submission link, in that order."""
    urls = (f"https://github.com/{repo}", tree_url(repo, commit))
    return {u: fetch(u) for u in urls}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def main(argv: Sequence[str] | None = None, fetch: Callable[[str], int] = http_status) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--commit", help="default: the current commit (git rev-parse HEAD)")
    parser.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    parser.add_argument("--offline", action="store_true", help="skip the two link checks")
    args = parser.parse_args(argv)
    commit = args.commit or _git("rev-parse", "HEAD").strip()
    paths = [p for p in _git("ls-files", "-z").split("\0") if p]
    sizes = {p: os.path.getsize(p) for p in paths if os.path.exists(p)}

    bad = forbidden_files(paths)
    big = large_files(sizes, args.max_bytes)
    missing = missing_files(paths)
    results = [
        (not bad, f"data files tracked: {', '.join(bad)}" if bad else f"no data file tracked ({len(paths)} files)"),
        (not big, f"files over {args.max_bytes} bytes: {', '.join(big)}" if big else "no file over the size limit"),
        (not missing, f"missing: {', '.join(missing)}" if missing else "README.md and requirements.txt tracked"),
    ]
    if args.offline:
        tree_url(args.repo, commit)
    else:
        for url, status in check_links(args.repo, commit, fetch).items():
            results.append((status == 200, f"{url} -> {status} without credentials"))

    for ok, message in results:
        print(f"[{'ok' if ok else 'FAIL'}] {message}")
    n_failed = sum(not ok for ok, _ in results)
    print("all checks passed" if n_failed == 0 else f"{n_failed} checks failed")
    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
