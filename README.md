# Segmenting and cataloguing the Claude Nicollier video archive

CS-433 Machine Learning (EPFL, fall 2026), project 2, in collaboration with the
EPFL Cultural Heritage & Conservation Platform (CHC).

Goal: given the digitized videos of the Claude Nicollier archive, find the
editorial segments of each video (start and end timecodes), assign each
segment a category and write a short description, in the same format as the
archivists' index.

## Main results

All evaluations use cross-validation by video (no video is seen in training and evaluation at the same time).

* Boundaries, F1 at 2 s: **0.466** (std 0.012 over CV seeds 0 to 4) for the final model (bagged gradient boosting on
  the base feature groups + a zero-shot Qwen3-VL judge), against 0.259 for the best unsupervised baseline (SigLIP 2
  change over 15 s).
* End to end (predicted segments, then predicted categories): category accuracy **0.856** and macro-F1 **0.762**
  (weighted by time), against 0.840 and 0.721 for one segment and one label per video.
* Final catalogue: 1,507 segments over 100 videos, all format checks pass. It is a **draft that an archivist must
  validate** before any use: of the titles, years and producers it states, 22%, 73% and 58% are correct against
  the archivists' index (precision; row "Descriptions of the catalogue" below, columns `title_precision`,
  `year_precision`, `producer_precision`).
* Every CPU stage was rerun from two SCITAS accounts: the 12 result tables are identical (within 0.001).

## Confidentiality (NDA)

The recordings may only be used for this course, inside EPFL, and must be
deleted afterwards. In practice:

* videos, labels and every derived file (frames, transcripts, features,
  trained models, predictions) stay on EPFL infrastructure (SCITAS);
* none of them is ever committed: see `.gitignore`;
* scripts that may be run by an AI coding assistant print aggregate
  statistics only.

The data cannot be shared: the videos and the archivists' index were provided by the CHC for this course only, under
a non-disclosure agreement, and any other access to the archive must be requested from the CHC. This repository
therefore holds the code only: the pipeline can only be rerun by people with access to the team folder on SCITAS
(`/work/cs-433/nicollier_433`). Without it, the unit tests (fabricated data) still run on any laptop.

For the same reason, the trained models are not in this repository: the final boundary and category models
(`boundary_model.pkl` and `category_model.pkl`, 3 MB, written by `scripts/pipeline_e2e.py`) are learned from the
archive and stay on SCITAS. `slurm/reproduce.sbatch` retrains them from the shared signals (see "Reproducing the
results"). The pretrained models below are public and are not modified.

## Layout

```
src/nicollier/            library code
  timecode.py             SMPTE timecode parsing and formatting
  labels.py               loading the archivists' index and turning it into a reference for evaluation
  dataset.py              one object per video (frame rate, duration, segments, reference boundaries), CV folds by video
  metrics.py              evaluation metrics (boundary precision, recall and F1 with a tolerance)
  video.py                video decoding and cheap per-frame features
  cuts.py                 baseline boundary detectors on the per-frame features
  boundary_features.py    candidate boundaries and their features
  boundary_context.py     second-stage (stacking) features: a candidate's score against its neighbours'
  ensemble.py             model-averaging helper (the bagged boundary classifier)
  prompts.py              text prompts of each category, for zero-shot SigLIP 2 and "concept" features
  segments.py             features of a segment (any time interval) for the category classifier
  category_model.py       hierarchical category model (C8, C9)
  describe.py             helpers for writing and scoring catalogue descriptions
  semantic.py             semantic similarity of generated descriptions to the archivists' ones
  catalogue.py            catalogue in the format of the archivists' index
scripts/                  command line entry points (each docstring has a "Usage" section)
slurm/                    Slurm jobs for Jed (CPU) and Kuma (GPU)
tests/                    unit tests on fabricated data only
report/figures/           LaTeX sources of the report figures
```

Scripts, by stage:

* **Data and signals**: `probe_videos.py`, `audit_labels.py`, `extract_frames.py`, `extract_keyframes_audio.py`,
  `run_captions.py`, `run_transnet.py`, `run_siglip.py`, `run_whisper.py`, `run_speech_embeddings.py`,
  `embed_texts.py`, `run_category_vlm.py`, `run_audio_events.py` and `run_faces.py` (the last two are not used by the
  final model).
* **Boundaries**: `train_boundaries.py` (candidate table, baselines B3, B4, classifiers), `eval_baselines.py` (frame
  baselines B0 to B2), `judge_pilot.py` and `judge_boundaries.py` (zero-shot judge), `compare_feature_sets.py`,
  `tune_boundaries.py`, `nested_selection.py`, `train_vs_validation.py`, `train_boundaries_context.py`,
  `compare_final_boundaries.py`.
* **Categories**: `train_categories.py`, `eval_retrieval.py`.
* **Descriptions**: `describe_segments.py`, `predict_producer.py`, `compose_descriptions.py`,
  `eval_descriptions.py`.
* **Catalogue**: `pipeline_e2e.py`, `write_catalogue.py`, `check_catalogue.py`, `eval_catalogue.py`.
* **Summaries and checks**: `summarize_models.py`, `summarize_train_val.py`, `summarize_ablation.py`,
  `summarize_nested.py`, `compare_results.py`, `check_release.py`.

## Setup

### Laptop (unit tests only, no data)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q --ignore=tests/test_video.py
```

### SCITAS

* Clusters: Jed (CPU, `ssh jed.hpc.epfl.ch`) and Kuma (GPU, `ssh kuma.hpc.epfl.ch`); EPFL VPN off campus. `/work`
  is shared between both.
* Team folder `/work/cs-433/nicollier_433` (written `<D>` below; private, access by ACL): `data/` (videos and
  labels), `outputs/` (shared signals, caches, models, results), `venv-jed/` (Jed), `venv/` (Kuma), `hf_cache/`
  (pre-trained models). Each member works in `<D>/users/<username>/` (written `<W>` below), with `code/` (a copy
  of this repository), `out/` (results) and `logs/`.
* Copy the code from the laptop (code only, never the other way):
  `rsync -rlt --exclude .git --exclude __pycache__ --exclude .pytest_cache --exclude .venv ./ jed:<W>/code/`
* Environment, in every job: `module load gcc/13.2.0 python/3.11.7`, then
  * Jed: `source <D>/venv-jed/bin/activate` (built from `requirements.txt`);
  * Kuma: `source <D>/venv/bin/activate` (`requirements.txt` + `requirements-gpu.txt`, torch and torchvision from
    the CUDA 12.6 index), and `export HF_HOME=<D>/hf_cache HF_HUB_OFFLINE=1`.
* Both venvs have an editable install of the package that points to `<D>/code/src`: jobs that run your own copy
  `export PYTHONPATH=<W>/code/src`.
* Slurm, Jed: `--account=cs-433 --partition=academic --qos=academic`, at most 7000 MB per CPU. Kuma:
  `--partition=mig24gb --gres=gpu:1` (one 24 GB slice of an H100, enough for Qwen3-VL-8B). Logs go to
  `<W>/logs/`. Run every job with `sbatch` from your code copy, never on the login node.

## Pipeline

Exact arguments are in each script's docstring ("Usage"). Jobs without their own Slurm file run through the generic
`slurm/cpu_job.sbatch` (`sbatch slurm/cpu_job.sbatch python scripts/<script>.py <args>`).

| Stage | Cluster | Scripts | Slurm |
|---|---|---|---|
| 1. Video metadata, label audit | Jed | `probe_videos.py` (writes `outputs/video_meta.csv`), `audit_labels.py` | `cpu_job.sbatch` |
| 2. Frames, keyframes, audio, on-screen text cues | Jed | `extract_frames.py`, `extract_keyframes_audio.py`, then `run_captions.py` | `extract_frames.sbatch`, `extract_keyframes_audio.sbatch`, `cpu_job.sbatch` |
| 3. GPU signals | Kuma | `run_transnet.py`, `run_siglip.py`, `run_whisper.py`, `run_speech_embeddings.py`, `embed_texts.py` (also `run_audio_events.py`, `run_faces.py`, not used by the final model) | `run_transnet.sbatch`, `run_siglip.sbatch`, `run_whisper.sbatch`, `run_speech_embeddings.sbatch`, `run_audio_events.sbatch`, `run_faces.sbatch` |
| 4. Candidate table | Jed | `train_boundaries.py --rebuild --features-only` (writes `outputs/cache/candidates.pkl`, one row per candidate) | `cpu_job.sbatch` |
| 5. Zero-shot boundary judge | Kuma, then Jed | `judge_boundaries.py` scores every candidate; then `train_boundaries.py --rebuild --features-only` again adds the `judge` columns | `judge_boundaries.sbatch`, then `cpu_job.sbatch` |
| 6. Boundary baselines and experiments | Jed | `eval_baselines.py`; `compare_feature_sets.py`, `tune_boundaries.py`, `compare_final_boundaries.py`, `train_vs_validation.py`, `nested_selection.py` | `model_comparison.sbatch`, `train_vs_validation.sbatch`, `class_weighting.sbatch`, `ablation.sbatch`, `nested_selection.sbatch` |
| 7. Categories | Jed | `train_categories.py` | `cpu_job.sbatch` |
| 8. Descriptions (archivists' segments) | Kuma | `describe_segments.py`, then `predict_producer.py`, `compose_descriptions.py`, `eval_descriptions.py` | `describe.sbatch`, `eval_semantic.sbatch` |
| 9. Final catalogue (predicted segments) | Jed and Kuma | `pipeline_e2e.py` -> `describe_segments.py --segments pred` (configs `ocr` then `vlm_fields`) -> `predict_producer.py --segments pred` -> `compose_descriptions.py --segments pred` -> `write_catalogue.py` -> `check_catalogue.py` -> `eval_catalogue.py` | `describe.sbatch` with `SEGMENTS=pred` (see its header) |

Feature groups (prefix of the columns of `candidates.pkl`): `cut`, `color`, `sem`, `concept`, `audio`, `speaker`,
`topic`, `caption` (the base set) and `judge`; `temp`, `novelty`, `face`, `aevent` and `judge2` exist but are not
used by the final model.

## Pretrained models

All pretrained models are used frozen (no fine-tuning) and run on SCITAS. The Hugging Face models are loaded from the
team cache `<D>/hf_cache` (offline); elsewhere, `transformers` downloads them from the Hugging Face Hub. Their
references are in the report.

| Model | Identifier | Used for | Scripts |
|---|---|---|---|
| TransNetV2 | `transnetv2-pytorch` package (pretrained weights) | shot transition probability of each frame (`cut`, baseline B3) | `run_transnet.py` |
| SigLIP 2 | `google/siglip2-so400m-patch16-256` | keyframe embeddings (`sem`, `concept`, categories, descriptions), category prompts, second text encoder of the semantic metric | `run_siglip.py`, `embed_texts.py`, `src/nicollier/semantic.py` |
| Silero VAD | as bundled in `faster-whisper` | speech regions | `run_whisper.py` |
| Whisper large-v3-turbo | `openai/whisper-large-v3-turbo` | transcript and language of each speech chunk | `run_whisper.py` |
| WavLM | `microsoft/wavlm-base-plus-sv` | speaker embeddings (`speaker`) | `run_speech_embeddings.py` |
| multilingual-E5 | `intfloat/multilingual-e5-base` | transcript embeddings (`topic`, categories), semantic metric | `run_speech_embeddings.py`, `src/nicollier/semantic.py` |
| Qwen3-VL | `Qwen/Qwen3-VL-8B-Instruct` | boundary judge (`judge`), on-screen text and description fields | `judge_boundaries.py`, `describe_segments.py` (also `run_category_vlm.py`, not used by the final model) |
| AST | `MIT/ast-finetuned-audioset-10-10-0.4593` | audio events (`aevent`), not used by the final model | `run_audio_events.py` |
| MTCNN and InceptionResnetV1 | `facenet-pytorch` package (VGGFace2 weights) | faces (`face`), not used by the final model | `run_faces.py` |

## Reproducing the results

### One command for every CPU stage

From your code copy on Jed:

```bash
sbatch slurm/reproduce.sbatch
```

* **What it reruns**: every CPU stage, from the candidate table to the evaluation of the catalogue: candidate table
  and baselines B3, B4; frame baselines B0 to B2; the final boundary model on CV seeds 0 to 4; categories; the end to
  end pipeline; the scores of the descriptions on the archivists' segments; the catalogue and its format checks; the
  scores of the catalogue descriptions.
* **What it reads**: the extracted signals and the GPU outputs (frame features, TransNet V2, SigLIP 2, Whisper,
  speech embeddings, judge scores, Qwen3-VL descriptions, ...) come from the shared `<D>/outputs/` through symbolic
  links. They take several GPU hours to compute and are kept, so they are not recomputed.
* **Where it writes**: `<W>/repro/` only (`cache/`, `results/`, `catalogue/`, `models/` are real folders); nothing is
  written in the shared `outputs/`.
* **How it compares**: its last step runs `scripts/compare_results.py`, which compares the 12 result tables of
  `<W>/repro/results/` with a reference folder (by default another member's reproduction, or the folder given as
  first argument), numbers within 0.001, and prints `<k> of 12 files reproduced within 0.001`.
* **Time**: 47 min to 1 h 20 min on 16 CPUs, depending on the load of the node (47 min for the first run, 1 h 18 min
  for the run from the second account).
* It was run from two SCITAS accounts: 12 of 12 tables identical, and in both runs a catalogue of 1,507 segments
  that passes every format check.

### Every result, its command and its value

`<D>` is `/work/cs-433/nicollier_433`, `<W>` is `<D>/users/<you>`. Values are means over CV seeds 0 to 4 unless
stated. The summary scripts are light: run them with the Jed environment above and `PYTHONPATH=<W>/code/src`.

| Result | Command | Output (in `results/`) | Value |
|---|---|---|---|
| Candidates and positives | `sbatch slurm/reproduce.sbatch` (step 1) | log `<W>/logs/nic-repro-<job>.out` | 120,179 candidates, 741 positives |
| Unsupervised baselines, F1@2s (CV seed 0) | `sbatch slurm/reproduce.sbatch` (step 1) | `<W>/repro/results/boundaries.csv` | B3 TransNet V2 peaks 0.118, B4 SigLIP change 15 s 0.259 |
| Frame baselines, F1@2s (CV seed 0) | `sbatch slurm/reproduce.sbatch` (step 2) | `<W>/repro/results/baselines.csv` (`tol` 2.0) | B0 uniform 0.019, B1 histogram cuts 0.216, B2 dark frames 0.149, B1+B2 0.161 |
| Boundary classifiers, F1@2s mean (std) | `sbatch slurm/model_comparison.sbatch`, then `python scripts/summarize_models.py --results-dir <W>/out/results` | `<W>/out/results/model_comparison.csv` | LR 0.405 (0.007), GB 0.446 (0.013), GB-slow 0.458 (0.005), GB-bag 0.466 (0.012) |
| Train, validation, test F1@2s | `sbatch slurm/train_vs_validation.sbatch`, then `python scripts/summarize_train_val.py --results-dir <W>/out/results` | `<W>/out/results/train_vs_validation.csv` | GB-bag 0.738 / 0.440 / 0.466; GB-slow 0.725 / 0.424 / 0.458; GB 0.776 / 0.412 / 0.446; LR 0.455 / 0.385 / 0.405 |
| Class weighting, F1@2s | `sbatch slurm/class_weighting.sbatch`, then `python scripts/summarize_models.py --results-dir <W>/out/results --out <W>/out/results/class_weighting.csv` | `<W>/out/results/class_weighting.csv` | LR-bal 0.391, GB-bag-bal 0.429 |
| Leave-one-group-out ablation, change of F1@2s | `sbatch slurm/ablation.sbatch`, then `python scripts/summarize_ablation.py --results-dir <W>/out/results` | `<W>/out/results/ablation_summary.csv` | sem -0.038, speaker -0.023, concept -0.021, cut -0.016, audio -0.015, caption -0.011, judge -0.011, topic -0.008, color -0.005 |
| Nested selection of the boundary classifier, F1@2s | `sbatch slurm/nested_selection.sbatch`, then `python scripts/summarize_nested.py --results-dir <W>/out/results` | `<W>/out/results/nested_selection.csv` | 0.465 (fixed GB-bag 0.466); GB-bag chosen in 24 of the 25 outer folds, GB-slow in 1 |
| Categories on the archivists' segments, accuracy / macro-F1 (CV seed 0) | `sbatch slurm/reproduce.sbatch` (step 4) | `<W>/repro/results/categories.csv` | C0 majority 0.581 / 0.147; C9 hierarchical 0.837 / 0.649 |
| End to end, time accuracy / macro-F1 | `sbatch slurm/reproduce.sbatch` (step 5) | `<W>/repro/results/end_to_end.csv` | E0 one segment per video 0.840 / 0.721; E1 oracle segments 0.861 / 0.774; E2 full pipeline 0.856 / 0.762 |
| Descriptions, archivists' segments (`nn`, `vlm_hybrid`) | `sbatch slurm/reproduce.sbatch` (step 6) | `<W>/repro/results/descriptions.csv` | chrF en: 40.7, 34.4; title recall: 0.087, 0.257; language: 0.406, 0.774; producer recall: 0.493, 0.634 |
| Semantic similarity (E5, rescaled, en) | `sbatch slurm/eval_semantic.sbatch` (Kuma) | `<W>/out/results/descriptions.csv` and `catalogue_descriptions.csv`, column `sem_en_resc` | archivists' segments: nn 0.299, vlm_hybrid 0.369; catalogue: nn 0.265, vlm_hybrid 0.328 |
| Semantic similarity with a second text encoder (SigLIP 2, rescaled, en) | `sbatch slurm/eval_semantic_siglip2.sbatch` (Kuma) | `<W>/out/results/descriptions_siglip2.csv` and `catalogue_descriptions_siglip2.csv`, column `sem_en_resc` | archivists' segments: nn 0.195, vlm_hybrid 0.134; catalogue: nn 0.193, vlm_hybrid 0.125 (ranking reversed compared with E5) |
| Final catalogue | `sbatch slurm/reproduce.sbatch` (step 7) | log `<W>/logs/nic-repro-<job>.out` | 1,507 segments, all format checks pass |
| Descriptions of the catalogue (`nn`, `vlm_hybrid`) | `sbatch slurm/reproduce.sbatch` (step 8) | `<W>/repro/results/catalogue_descriptions.csv` | chrF en: 39.2, 31.5; title recall: 0.081, 0.203; language: 0.308, 0.742; producer recall: 0.475, 0.661 |

Notes:
* `summarize_models.py` summarizes every `feature_sets_base_*+judge_seed*.csv` of the folder: run after
  `class_weighting.sbatch`, its table also lists LR-bal and GB-bag-bal (as in `class_weighting.csv`).
* Description configurations: `nn` (D0) copies the description of the most similar segment of the other folds;
  `vlm_hybrid` (D6, the final one) combines the fields extracted by Qwen3-VL-8B with the out-of-fold producer
  classifier, and takes the "what happens" part from D0 for the segments predicted as cutaways (see
  `scripts/compose_descriptions.py`).

## Use of AI

Claude Code (Anthropic) wrote most of the code of this repository under the team's supervision. The details are in
the appendix of the report.

## Authors and acknowledgements

Hafidz Arsha Kabira, Elias Rafoul and Pablo Vallbona (EPFL, CS-433, fall 2026).
We thank the EPFL Cultural Heritage & Conservation Platform (CHC) for access to the Claude Nicollier archive and to
the archivists' index.
