# Segmenting and cataloguing the Claude Nicollier video archive

CS-433 Machine Learning (EPFL, fall 2026), project 2, in collaboration with the
EPFL Cultural Heritage & Conservation Platform (CHC).

Goal: given the digitized videos of the Claude Nicollier archive, find the
editorial segments of each video (start and end timecodes), assign each
segment a category and write a short description, in the same format as the
archivists' index.

## Confidentiality (NDA)

The recordings may only be used for this course, inside EPFL, and must be
deleted afterwards. In practice:

* videos, labels and every derived file (frames, transcripts, features,
  predictions) stay on EPFL infrastructure (SCITAS);
* none of them is ever committed: see `.gitignore`;
* scripts that may be run by an AI coding assistant print aggregate
  statistics only.

## Layout

```
src/nicollier/   library code
  timecode.py    SMPTE timecodes (drop-frame and non-drop-frame)
  labels.py      reading the archivists' index, reference boundaries
  metrics.py     boundary precision / recall / F1 with tolerance
scripts/         command line entry points
tests/           unit tests on fabricated data only
report/          LaTeX report
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

The GPU stages (Kuma) also need `pip install -r requirements-gpu.txt`.

## Usage

```bash
python scripts/audit_labels.py --labels data/Indexation_selection.csv
```
