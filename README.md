# Segmenting and cataloguing the Claude Nicollier video archive

CS-433 Machine Learning (EPFL, fall 2026), project 2, in collaboration with the
EPFL Cultural Heritage & Conservation Platform (CHC).

Goal: given the digitized videos of the Claude Nicollier archive, find the
editorial segments of each video (start and end timecodes), assign each
segment a category and write a short description, in the same format as the
archivists' index.

## Main results

All evaluations use cross-validation by video (no video is seen in training and evaluation at the same time).

* Boundaries, F1 at 2 s: **0.466** (std 0.012 over CV seeds 0 to 4; 0.448 on the first CV split) for the final model
  (GB-bag, a seed ensemble of five gradient boosting models, on the base feature groups + a zero-shot Qwen3-VL
  judge; see "Final boundary classifier" below), against 0.256 (std 0.002) for the best unsupervised baseline (SigLIP 2
  change over 15 s) on the same five CV splits.
* End to end (predicted segments, then predicted categories, first CV split): category accuracy **0.856** and
  macro-F1 **0.762** (weighted by time), against 0.840 and 0.721 for one segment and one label per video.
* Final catalogue (out-of-fold predictions of the first CV split): 1,507 segments over 100 videos, all format checks
  pass. It is a **draft that an archivist must validate** before any use: of the titles, years and producers it
  states, 22%, 73% and 58% are correct against the archivists' index (precision; row "Descriptions of the
  catalogue" below).
* Reproduction: the CPU stages from the candidate table to the scores of the catalogue, except the producer
  classifier and the composition of the descriptions, were rerun with `slurm/reproduce.sbatch` from two SCITAS
  accounts, and the 12 result tables are identical (within 0.001). The signals, the judge scores and the
  descriptions (`describe_segments.py`, `predict_producer.py`, `compose_descriptions.py`) were computed once; the
  reproduction reads them from the shared folder.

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
(`/work/cs-433/nicollier_433`). Without it, the unit tests (fabricated data) still run on any laptop. The result
tables (`results/*.csv`, metrics only) also stay on SCITAS; the main values of the report are listed with their
commands in "Every result, its command and its value" below.

For the same reason, the trained models are not in this repository: the final boundary and category models
(`boundary_model.pkl` and `category_model.pkl`, 3 MB, written by `scripts/pipeline_e2e.py`) are learned from the
archive and stay on SCITAS. `slurm/reproduce.sbatch` retrains them from the shared signals (see "Reproducing the
results"). No script of this repository loads them: there is no inference script for new tapes. The pretrained
models below are public and are not modified.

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
  ensemble.py             model-averaging helper (GB-bag, the seed ensemble that is the final boundary classifier)
  prompts.py              text prompts of each category, for zero-shot SigLIP 2 and "concept" features
  segments.py             features of a segment (any time interval) for the category classifier
  category_model.py       hierarchical category model (C8 to C10)
  describe.py             helpers for writing and scoring catalogue descriptions
  semantic.py             semantic similarity of generated descriptions to the archivists' ones
  catalogue.py            catalogue in the format of the archivists' index
scripts/                  command line entry points (each docstring has a "Usage" section)
slurm/                    Slurm jobs for Jed (CPU) and Kuma (GPU)
tests/                    unit tests on fabricated data only
report/                   the report
  main.tex                LaTeX source of the report
  main.pdf                the submitted report
  literature.bib          bibliography
  IEEEtran.cls, .bst      class and bibliography style of the course template
  figures/                TikZ and pgfplots sources of the figures
CLAUDE.md                 instructions given to the AI coding assistant; see the appendix of the report on the use
                          of AI tools
```

The PDF was compiled with tectonic 0.17 (`cd report && tectonic main.tex`).

Scripts, by stage:

* **Data and signals**: `probe_videos.py`, `audit_labels.py`, `extract_frames.py`, `extract_keyframes_audio.py`,
  `run_captions.py`, `run_transnet.py`, `run_siglip.py`, `run_whisper.py`, `run_speech_embeddings.py`,
  `embed_texts.py`, `run_category_vlm.py`, `run_audio_events.py` and `run_faces.py` (the last three are not used by the
  final model).
* **Boundaries**: `train_boundaries.py` (candidate table, baselines B3, B4, classifiers), `eval_baselines.py` (frame
  baselines B0 to B2), `judge_pilot.py` and `judge_boundaries.py` (zero-shot judge), `compare_feature_sets.py`,
  `tune_boundaries.py`, `nested_selection.py`, `train_vs_validation.py`, `train_boundaries_context.py`,
  `compare_final_boundaries.py`.
* **Categories**: `train_categories.py`, `eval_retrieval.py`.
* **Descriptions**: `describe_segments.py`, `predict_producer.py`, `compose_descriptions.py`,
  `eval_descriptions.py`.
* **Catalogue**: `pipeline_e2e.py`, `write_catalogue.py`, `check_catalogue.py`, `eval_catalogue.py`.
* **Summaries and checks**: `summarize_models.py`, `summarize_baselines.py`, `summarize_train_val.py`,
  `summarize_ablation.py`, `summarize_nested.py`, `compare_results.py`, `check_release.py`.

What each script is for: the "Pipeline" table below for the pipeline stages, and "Experiments, summaries and
exploratory scripts" for the others.

## Setup

### Laptop (unit tests only, no data)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

All 147 tests run (fabricated data only).

### SCITAS

* Clusters: Jed (CPU, `ssh jed.hpc.epfl.ch`) and Kuma (GPU, `ssh kuma.hpc.epfl.ch`); EPFL VPN off campus. `/work`
  is shared between both.
* Team folder `/work/cs-433/nicollier_433` (written `<D>` below; private, access by ACL): `data/` (videos and
  labels), `outputs/` (shared signals, caches, models, results), `venv-jed/` (Jed), `venv/` (Kuma), `hf_cache/`
  (pre-trained models). Each member works in `<D>/users/<username>/` (written `<W>` below), with `code/` (a copy
  of this repository), `out/` (results) and `logs/`. The experiment jobs read the candidate table from
  `<W>/out/cache/`, a link to the shared cache: create it once with
  `mkdir -p <W>/out <W>/logs && ln -s <D>/outputs/cache <W>/out/cache`.
* Copy the code from the laptop (code only, never the other way):
  `rsync -rlt --exclude .git --exclude __pycache__ --exclude .pytest_cache --exclude .venv ./ jed:<W>/code/`
  (`jed` is an ssh alias defined in `~/.ssh/config`; without one, write `<username>@jed.hpc.epfl.ch`).
* Environment, in every job: `module load gcc/13.2.0 python/3.11.7`, then
  * Jed: `source <D>/venv-jed/bin/activate` (built from `requirements.txt`);
  * Kuma: `source <D>/venv/bin/activate` (`requirements.txt` + `requirements-gpu.txt`, torch and torchvision from
    the CUDA 12.6 index), and `export HF_HOME=<D>/hf_cache HF_HUB_OFFLINE=1`.
* To build a GPU environment like the Kuma one:
  `pip install -r requirements-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu126` (it includes
  `requirements.txt`), then `pip install -e .` from the code copy. Optional, only for `run_faces.py` (`face`
  features, not used by the final model):
  `pip install --no-deps facenet-pytorch==2.6.0 && pip install requests==2.34.2` (`facenet_pytorch` imports
  `requests`, which `--no-deps` skips; 2.34.2 is the version of the Kuma venv). facenet-pytorch is not in
  `requirements-gpu.txt` because the versions it declares (numpy<2, Pillow<10.3, torch<2.3, torchvision<0.18)
  conflict with the pinned ones.
* Both venvs have an editable install of the package that points to `<D>/code/src`, the team copy of the code.
* Two kinds of Slurm files:
  * production stages, which write the shared outputs: `cpu_job`, `extract_frames`, `extract_keyframes_audio`,
    `run_transnet`, `run_siglip`, `run_whisper`, `run_speech_embeddings`, `run_audio_events`, `run_faces`,
    `run_category_vlm`, `judge_boundaries` and `describe`. They run the team copy `<D>/code` (not yours), log to
    `<D>/outputs/logs/` and write to `<D>/outputs/` (`cpu_job.sbatch` runs its arguments in `<D>/code`: give it
    absolute paths, such as `--out /work/cs-433/nicollier_433/outputs`);
  * experiments and reproduction: `model_comparison`, `train_vs_validation`, `class_weighting`, `ablation`,
    `nested_selection`, `eval_semantic`, `eval_semantic_siglip2` and `reproduce`. They run your copy `<W>/code`
    with `export PYTHONPATH=<W>/code/src`, log to `<W>/logs/` and write to `<W>/out/results/` (`reproduce.sbatch`:
    `<W>/repro/`).
* Slurm, Jed: `--account=cs-433 --partition=academic --qos=academic`, at most 7000 MB per CPU. Kuma:
  `--partition=mig24gb --gres=gpu:1` (one 24 GB slice of an H100, enough for Qwen3-VL-8B). Submit every job with
  `sbatch` from your code copy; never run jobs on the login node.

## Pipeline

Exact arguments are in each script's docstring ("Usage"). CPU jobs without their own Slurm file run through the
generic `slurm/cpu_job.sbatch` (`sbatch slurm/cpu_job.sbatch python scripts/<script>.py <args>`), on Jed, whose
venv has no torch. `embed_texts.py` (stage 3) and `eval_retrieval.py` need torch and have no Slurm file: run them on
Kuma, with the Slurm options and environment lines of `slurm/run_siglip.sbatch` (`--partition=mig24gb`,
`--gres=gpu:1`, `<D>/venv`, `HF_HOME`).

| Stage | Cluster | Scripts | Slurm |
|---|---|---|---|
| 1. Video metadata, label audit | Jed | `probe_videos.py` (writes `outputs/video_meta.csv`), `audit_labels.py` | `cpu_job.sbatch` |
| 2. Frames, keyframes, audio, on-screen text cues | Jed | `extract_frames.py`, `extract_keyframes_audio.py`, then `run_captions.py` | `extract_frames.sbatch`, `extract_keyframes_audio.sbatch`, `cpu_job.sbatch` |
| 3. GPU signals | Kuma | `run_transnet.py`, `run_siglip.py`, `run_whisper.py`, `run_speech_embeddings.py`, `embed_texts.py` (also `run_audio_events.py`, `run_faces.py`, `run_category_vlm.py`, not used by the final model) | `run_transnet.sbatch`, `run_siglip.sbatch`, `run_whisper.sbatch`, `run_speech_embeddings.sbatch`, `run_audio_events.sbatch`, `run_faces.sbatch`, `run_category_vlm.sbatch` (`embed_texts.py`: no Slurm file, see above) |
| 4. Candidate table | Jed | `train_boundaries.py --rebuild --features-only` (writes `outputs/cache/candidates.pkl`, one row per candidate) | `cpu_job.sbatch` |
| 5. Zero-shot boundary judge | Kuma, then Jed | `judge_boundaries.py` scores every candidate; then `train_boundaries.py --rebuild --features-only` again adds the `judge` columns | `judge_boundaries.sbatch`, then `cpu_job.sbatch` |
| 6. Boundary baselines and experiments | Jed | `eval_baselines.py`; `compare_feature_sets.py`, `train_vs_validation.py`, `nested_selection.py` (exploratory: `tune_boundaries.py`, `compare_final_boundaries.py`, see below) | `model_comparison.sbatch`, `train_vs_validation.sbatch`, `class_weighting.sbatch`, `ablation.sbatch`, `nested_selection.sbatch` |
| 7. Categories | Jed | `train_categories.py` | `cpu_job.sbatch` |
| 8. Descriptions (archivists' segments) | Kuma for `describe_segments.py` and `eval_descriptions.py --semantic`, Jed for the others | `describe_segments.py`, then `predict_producer.py`, `compose_descriptions.py`, `eval_descriptions.py` | `describe.sbatch` (Kuma), `cpu_job.sbatch` (Jed), `eval_semantic.sbatch` (Kuma, `--semantic`) |
| 9. Final catalogue (predicted segments) | Jed and Kuma | `pipeline_e2e.py` -> `describe_segments.py --segments pred` (configs `ocr` then `vlm_fields`) -> `predict_producer.py --segments pred` -> `compose_descriptions.py --segments pred` -> `write_catalogue.py` -> `check_catalogue.py` -> `eval_catalogue.py` | `cpu_job.sbatch` (Jed, every step but `describe_segments.py`), `describe.sbatch` with `SEGMENTS=pred` (Kuma, see its header) |

Feature groups (prefix of the columns of `candidates.pkl`): `cut`, `color`, `sem`, `concept`, `audio`, `speaker`,
`topic`, `caption` (the base set) and `judge`; `temp`, `novelty`, `face`, `aevent` and `judge2` exist but are not
used by the final model.

Final boundary classifier (`make_model` in `scripts/train_boundaries.py`): GB-bag is the mean of the probabilities
of five GB-slow models with seeds 0 to 4, each drawing half of the features at every split; all five receive the
same training rows (a seed ensemble, without bootstrap of the rows). The iteration counts of GB (400) and GB-slow
(800) are maxima: scikit-learn 1.9.1 stops early by default when there are more than 10,000 training samples, on a
random 10 % of them drawn with the model's seed, so each model of GB-bag holds out a different 10 %.

### Experiments, summaries and exploratory scripts

Used for the results of the report (commands in "Every result, its command and its value"):

* `compare_feature_sets.py`: the final boundary model and its variants on one CV split (`--mode base`: one feature
  set, `--mode drop`: leave-one-group-out ablation).
* `train_vs_validation.py`: training, validation and test F1 of one boundary classifier.
* `nested_selection.py`: choice of the boundary classifier inside the training videos (nested CV).
* `summarize_models.py`, `summarize_train_val.py`, `summarize_ablation.py`, `summarize_nested.py`: mean and standard
  deviation over the CV seeds of the per-seed tables of the three scripts above.
* `summarize_baselines.py` (last step of `slurm/baselines_seeds.sbatch`): mean and standard deviation over CV seeds
  0 to 4 of the baselines B0 to B4 (`eval_baselines.py --seed`, `train_boundaries.py --baselines-only --seed`).
* `compare_results.py`: compares two folders of result tables (last step of `slurm/reproduce.sbatch`).
* `check_release.py`: checks before the submission (no data file tracked, file sizes, the GitHub links answer
  without credentials); not part of the pipeline.

Exploratory scripts (not used by the final model):

* `tune_boundaries.py`: nested grid search of the gradient boosting hyper-parameters on an earlier feature set and
  one CV split; it chose the GB-slow configuration, now fixed in `make_model`.
* `compare_final_boundaries.py`: paired bootstrap comparison of two boundary models on the same CV split.
* `train_boundaries_context.py`: two-stage (stacked) boundary classifier on the scores of the neighbouring
  candidates (`src/nicollier/boundary_context.py`).
* `judge_pilot.py`: pilot of the zero-shot judge on the candidates of one fold, before `judge_boundaries.py` scored
  every candidate.
* `run_category_vlm.py` (`slurm/run_category_vlm.sbatch`, Kuma): zero-shot Qwen3-VL category of each tape, the extra
  input of method C10 of `train_categories.py`; the end to end pipeline (`pipeline_e2e.py`) uses C9. C10 has the
  best macro-F1 (0.650 against 0.649), so `train_categories.py` now writes its predictions to
  `cache/category_oof.pkl`, which `describe_segments.py` and `compose_descriptions.py` read on the archivists'
  segments. The descriptions of the report were generated on 27 Nov 2026 with the category predictions of that
  day: a rerun could give slightly different descriptions (appendix "Implementation Details" of the report).
* `eval_retrieval.py` (Kuma): text-to-segment search with the archivists' descriptions as queries; writes
  `retrieval_hybrid.csv`.
* `run_audio_events.py`, `run_faces.py` (stage 3): signals of the `aevent` and `face` groups.

## Pretrained models

All pretrained models are used frozen (no fine-tuning) and run on SCITAS. The Hugging Face models are loaded from the
team cache `<D>/hf_cache` (offline); elsewhere, `transformers` downloads them from the Hugging Face Hub. Their
references are in the report (references and the appendix "Software and Pretrained Models").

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

### One command for the CPU stages

From your code copy on Jed:

```bash
sbatch slurm/reproduce.sbatch
```

* **What it reruns**: the CPU stages from the candidate table to the evaluation of the catalogue, except the
  producer classifier and the composition of the descriptions (see below): candidate table and baselines B3, B4;
  frame baselines B0 to B2; the final boundary model on CV seeds 0 to 4; categories; the end to end pipeline; the
  scores of the descriptions on the archivists' segments; the catalogue and its format checks; the scores of the
  catalogue descriptions.
* **What it reads**: the extracted signals and the GPU outputs (frame features, TransNetV2, SigLIP 2, Whisper,
  speech embeddings, judge scores, Qwen3-VL descriptions, ...) come from the shared `<D>/outputs/` through symbolic
  links. They take several GPU hours to compute and are kept, so they are not recomputed. The descriptions are read
  as they were composed (`describe/`, `describe_pred/`): `predict_producer.py` and `compose_descriptions.py` are CPU
  scripts but are not rerun.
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
stated; "(CV seed 0)" marks the rows computed on the first split only (the baselines of `reproduce.sbatch`, the categories, the end to
end pipeline, the descriptions and the catalogue). The summary scripts are light: run them with the Jed environment
above and `PYTHONPATH=<W>/code/src`.

| Result | Command | Output (in `results/`) | Value |
|---|---|---|---|
| Candidates and positives | `sbatch slurm/reproduce.sbatch` (step 1) | log `<W>/logs/nic-repro-<job>.out` | 120,179 candidates, 741 positives |
| Unsupervised baselines, F1@2s (CV seed 0) | `sbatch slurm/reproduce.sbatch` (step 1) | `<W>/repro/results/boundaries.csv` | B3 TransNetV2 peaks 0.118, B4 SigLIP change 15 s 0.259 |
| Frame baselines, F1@2s (CV seed 0) | `sbatch slurm/reproduce.sbatch` (step 2) | `<W>/repro/results/baselines.csv` (`tol` 2.0) | B0 uniform 0.019, B1 histogram cuts 0.216, B2 dark frames 0.149, B1+B2 0.161 |
| Baselines B0 to B4 over CV seeds 0 to 4, F1@2s mean (std) | `sbatch slurm/baselines_seeds.sbatch` (seed 0 repeats the two rows above) | `<W>/baselines/results/baselines_seeds.csv` | B0 uniform 0.019 (0.000), B1 histogram cuts 0.213 (0.004), B2 dark frames 0.147 (0.005), B1+B2 0.161 (0.000), B3 TransNetV2 peaks 0.112 (0.009), B4 SigLIP change 15 s 0.256 (0.002) |
| Boundary classifiers, F1@2s mean (std) | `sbatch slurm/model_comparison.sbatch`, then `python scripts/summarize_models.py --results-dir <W>/out/results` | `<W>/out/results/model_comparison.csv` | LR 0.405 (0.007), GB 0.446 (0.013), GB-slow 0.458 (0.005), GB-bag 0.466 (0.012) |
| Train, validation, test F1@2s | `sbatch slurm/train_vs_validation.sbatch`, then `python scripts/summarize_train_val.py --results-dir <W>/out/results` | `<W>/out/results/train_vs_validation.csv` | GB-bag 0.738 / 0.440 / 0.466; GB-slow 0.725 / 0.424 / 0.458; GB 0.776 / 0.412 / 0.446; LR 0.455 / 0.385 / 0.405 |
| Class weighting, F1@2s | `sbatch slurm/class_weighting.sbatch`, then `python scripts/summarize_models.py --results-dir <W>/out/results --out <W>/out/results/class_weighting.csv` | `<W>/out/results/class_weighting.csv` | LR-bal 0.391, GB-bag-bal 0.429 |
| Leave-one-group-out ablation, change of F1@2s | `sbatch slurm/ablation.sbatch`, then `python scripts/summarize_ablation.py --results-dir <W>/out/results` | `<W>/out/results/ablation_summary.csv` | sem -0.038, speaker -0.023, concept -0.021, cut -0.016, audio -0.015, caption -0.011, judge -0.011, topic -0.008, color -0.005 |
| Nested selection of the boundary classifier, F1@2s | `sbatch slurm/nested_selection.sbatch`, then `python scripts/summarize_nested.py --results-dir <W>/out/results` | `<W>/out/results/nested_selection.csv` | 0.465 (fixed GB-bag 0.466); GB-bag chosen in 24 of the 25 outer folds, GB-slow in 1 |
| Categories on the archivists' segments, accuracy / macro-F1 (CV seed 0) | `sbatch slurm/reproduce.sbatch` (step 4) | `<W>/repro/results/categories.csv` | C0 majority 0.581 / 0.147; C9 hierarchical 0.837 / 0.649 |
| End to end, time accuracy / macro-F1 (CV seed 0) | `sbatch slurm/reproduce.sbatch` (step 5) | `<W>/repro/results/end_to_end.csv` | E0 one segment per video 0.840 / 0.721; E1 oracle segments 0.861 / 0.774; E2 full pipeline 0.856 / 0.762 |
| Descriptions, archivists' segments (`nn`, `vlm_hybrid`; CV seed 0) | `sbatch slurm/reproduce.sbatch` (step 6) | `<W>/repro/results/descriptions.csv` | chrF en: 40.7, 34.4; title recall: 0.087, 0.257; language: 0.406, 0.774; producer recall: 0.493, 0.634; title precision: 0.083, 0.267; year precision: 0.433, 0.701; producer precision: 0.462, 0.571. Free text `vlm_full` (D2): chrF en 26.9; title recall 0.178; language 0.372; producer recall 0.009 |
| Semantic similarity (E5, rescaled, en; CV seed 0) | `sbatch slurm/eval_semantic.sbatch` (Kuma) | `<W>/out/results/descriptions.csv` and `catalogue_descriptions.csv`, column `sem_en_resc` | archivists' segments: nn 0.299, vlm_full 0.281, vlm_hybrid 0.369; catalogue: nn 0.265, vlm_hybrid 0.328 |
| Semantic similarity with a second text encoder (SigLIP 2, rescaled, en; CV seed 0) | `sbatch slurm/eval_semantic_siglip2.sbatch` (Kuma) | `<W>/out/results/descriptions_siglip2.csv` and `catalogue_descriptions_siglip2.csv`, column `sem_en_resc` | archivists' segments: nn 0.195, vlm_full 0.073, vlm_hybrid 0.134; catalogue: nn 0.193, vlm_hybrid 0.125 (ranking of nn and vlm_hybrid reversed compared with E5) |
| Final catalogue (CV seed 0) | `sbatch slurm/reproduce.sbatch` (step 7) | log `<W>/logs/nic-repro-<job>.out` | 1,507 segments, all format checks pass |
| Descriptions of the catalogue (`nn`, `vlm_hybrid`; CV seed 0) | `sbatch slurm/reproduce.sbatch` (step 8) | `<W>/repro/results/catalogue_descriptions.csv` | chrF en: 39.2, 31.5; title recall: 0.081, 0.203; language: 0.308, 0.742; producer recall: 0.475, 0.661; title precision: 0.077, 0.223; year precision: 0.419, 0.733; producer precision: 0.450, 0.581 |
| Alignment of the required boundaries with visual cuts and with the candidates | `sbatch slurm/reproduce.sbatch` (step 2, `eval_baselines.py`, and step 1, `train_boundaries.py`) | log `<W>/logs/nic-repro-<job>.out`: "Distance from each required boundary to the nearest visual cut (hist peak >= 0.15)" and "candidate recall@2s (ceiling)" | visual cut within 1 s: 77.7 %, within 2 s: 85.4 %; candidate within 2 s: 0.925 |
| Required boundaries by type | `sbatch slurm/reproduce.sbatch` (step 1, `train_boundaries.py`) | log `<W>/logs/nic-repro-<job>.out`, table "Recall at 2 s by boundary type", column `count` | 801 required boundaries, of which 452 between two segments of the same content category and 291 between a cutaway and a content segment |
| Recall at 2 s by boundary type, final model | `sbatch slurm/model_comparison.sbatch` (GB-bag tasks) or `sbatch slurm/reproduce.sbatch` (step 3) | `feature_sets_base_GB-bag+judge_seed<s>.csv` (`<W>/out/results/` or `<W>/repro/results/`), columns `recall_cutaway_other`, `recall_same_category` | between a cutaway and a content segment 0.804, between two segments of the same content category 0.270 |
| Second judge (`judge2`), F1@2s | `sbatch slurm/cpu_job.sbatch python scripts/compare_feature_sets.py --labels <D>/data/Indexation_selection.csv --meta <D>/outputs/video_meta.csv --out <D>/outputs --mode base --kind GB-bag --extra judge judge2 --seed <s>`, `<s>` = 0 to 4 (jobs `nic-j2-<s>`, 28 Nov 2026, logs in `<D>/outputs/logs/`) | `<D>/outputs/results/feature_sets_base_GB-bag+judge+judge2_seed<s>.csv` | 0.4665 with `judge2` against 0.4663 for the final model (0.466 in both cases) |
| Features that did not help (GB-bag without the judge), F1@2s, mean over CV seeds 0 to 2 | `sbatch slurm/cpu_job.sbatch python scripts/compare_feature_sets.py --labels <D>/data/Indexation_selection.csv --meta <D>/outputs/video_meta.csv --out <D>/outputs --mode base --kind GB-bag --seed <s>`, then the same with `--extra novelty` and with `--extra novelty face aevent`, `<s>` = 0 to 2 (jobs `nic-GB-bag-<s>`, `nic-bagnov-<s>`, `nic-bagall-<s>`, 28 Nov 2026, logs in `<D>/outputs/logs/`) | `<D>/outputs/results/feature_sets_base_GB-bag_seed<s>.csv`, `feature_sets_base_GB-bag+novelty_seed<s>.csv`, `feature_sets_base_GB-bag+novelty+face+aevent_seed<s>.csv` | base groups 0.449; + novelty 0.423; + novelty, face and audio events 0.440 |
| Zero-shot Qwen3-VL tape category added to C9 (C10), macro-F1 (CV seed 0) | `sbatch slurm/reproduce.sbatch` (step 4; its input `category_vlm/` comes from `slurm/run_category_vlm.sbatch`) | `<W>/repro/results/categories.csv`, rows C9 and C10 | C10 0.650 against C9 0.649 |

Notes:
* The second judge and the features that did not help were run on 28 Nov 2026, before the first commit of this
  repository (their tables lack the `kind` column that `compare_feature_sets.py` now writes), and these commands write
  into the shared `<D>/outputs/results/`: to rerun them without touching the shared tables, use `--out <W>/out` as the
  experiment jobs do.
* Recall by boundary type (`boundary_types` in `scripts/train_boundaries.py`) counts a required boundary as found
  when a predicted boundary is within 2 s, without one-to-one matching.
* `summarize_models.py` summarizes every `feature_sets_base_*+judge_seed*.csv` of the folder: run after
  `class_weighting.sbatch`, its table also lists LR-bal and GB-bag-bal (as in `class_weighting.csv`).
* Description configurations: `nn` (D0) copies the description of the most similar segment of the other folds;
  `vlm_full` (D2) asks Qwen3-VL-8B for one sentence of free text from the same inputs as D6; `vlm_hybrid` (D6, the
  final one) combines the fields extracted by Qwen3-VL-8B with the out-of-fold producer
  classifier, and takes the "what happens" part from D0 for the segments predicted as cutaways (see
  `scripts/compose_descriptions.py`).

## Use of AI

The use of AI tools is described in Appendix A of the report.

## Authors and acknowledgements

Hafidz Arsha Kabira, Elias Rafoul and Pablo Vallbona (EPFL, CS-433, fall 2026).
We thank the EPFL Cultural Heritage & Conservation Platform (CHC) for access to the Claude Nicollier archive and to
the archivists' index.
