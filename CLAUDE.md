# Instructions for Claude Code (all team members)

Read this file fully before doing anything in this repository. If a task file
(`tasks/...`) contradicts it, this file wins; stop and ask the human.

## Project

CS-433 Machine Learning (EPFL, fall 2026), project 2, with the EPFL Cultural
Heritage & Conservation Platform (CHC). Input: about 100 digitized video tapes
of the Claude Nicollier archive and the archivists' index of some of them.
Output: a catalogue in the archivists' format, one row per editorial segment
(start and end timecodes, category, description in French and English).

Three ML stages, each evaluated against the archivists' index with
cross-validation **by video**:
1. **Boundaries**: candidate cut points, then a classifier decides which ones
   start a new editorial segment (core ML part). Metric: F1 at 2 s.
2. **Categories** of the predicted segments (hierarchical model).
3. **Descriptions** (Qwen3-VL-8B run locally on SCITAS, plus rules from the
   archivists' template).

Deliverables, due **17 December 2026, 16:00**: a 4-page LaTeX report (+ an
"Ethical risks" section and an appendix describing AI usage) and this GitHub
repository, made public, submitted as a `.../tree/<commit hash>` link.

## Confidentiality (NDA): hard rules

The recordings may only be used for this course, inside EPFL, and must be
deleted afterwards. Claude is an AI service outside EPFL, so archive content
must never reach the conversation.

1. **Never read, print or summarize archive content**: videos, frames,
   keyframes or any image, the labels file (`Indexation_selection.csv`),
   transcripts (`outputs/whisper/`), on-screen text, generated descriptions
   (`outputs/describe*/`), catalogues (`*.xlsx`), titles, producer or person
   names. This includes `cat`, `head`, `less`, the Read tool, opening images,
   and `print(df.head())` on any table built from the data.
2. What you may see: aggregate numbers (counts, metrics, timings), column
   names, file ids (numbers), category names, code, and logs of scripts that
   print aggregates only.
3. Every script you write prints aggregates only. To debug, use fabricated
   data in a unit test, never real rows.
4. Data and every derived file stay on SCITAS. Never copy anything from
   `/work/cs-433/nicollier_433/` to a laptop or to any other service (no
   `scp`/`rsync` from SCITAS, no Colab, Google Drive, Dropbox or web API).
   Read aggregate result CSVs over `ssh`, with `cat` allowed **only** for
   files in a `results/` folder, which hold metrics only.
5. Never commit data or outputs. `.gitignore` covers them; never use
   `git add -f`.
6. The human never pastes screenshots of the data into Claude.
7. Passwords: never ask for one, never type one. The human types passwords
   in their own terminal.

## SCITAS (EPFL clusters)

- Jed (CPU): `ssh jed`. Kuma (GPU): `ssh kuma`. EPFL VPN needed off campus.
  `/work` is shared between both; `/tmp` is not shared with compute nodes.
- Team folder `/work/cs-433/nicollier_433/` (private, access by ACL):
  `data/` (videos + labels), `outputs/` (features, caches, models, results),
  `code/` (Elias's copy of the repo), `venv/` (Kuma, GPU), `venv-jed/` (Jed),
  `hf_cache/` (pre-trained models). **Read-only for you; never write there.**
- Your workspace: `/work/cs-433/nicollier_433/users/<your username>/` with
  `code/` (your copy of your branch), `out/` (your results; `out/cache` is a
  symlink to the shared `outputs/cache`) and `logs/`.
- Sync your code from the laptop (code only, never the other way):
  `rsync -a --exclude .git --exclude __pycache__ --exclude .pytest_cache ./ jed:/work/cs-433/nicollier_433/users/<you>/code/`
- Environment in every job: `module load gcc/13.2.0 python/3.11.7`, then
  `source /work/cs-433/nicollier_433/venv-jed/bin/activate` (Jed) or `venv/`
  (Kuma, plus `export HF_HOME=$D/hf_cache HF_HUB_OFFLINE=1`).
- **Pitfall**: the venv has an editable install pointing at `code/src`, i.e.
  Elias's copy. In your jobs, always `export PYTHONPATH=<your code>/src` so the
  package is imported from your own copy.
- Slurm, Jed: `--account=cs-433 --partition=academic --qos=academic`, at most
  7000 MB per CPU (e.g. 8 CPUs with 32G). Kuma: `--partition=mig24gb
  --gres=gpu:1` for Qwen3-VL-8B. Logs:
  `--output=/work/cs-433/nicollier_433/users/%u/logs/%x-%A_%a.out`.
  Never run heavy work on the login node; use `sbatch` or `srun`.
- The shared space is 1 TB for the whole course: no large copies, no new
  model downloads without asking.

## Pipeline order

Exact arguments are in each script's docstring ("Usage"). `<D>` stands for
`/work/cs-433/nicollier_433`.
1. Jed: `probe_videos.py` (video metadata, `outputs/video_meta.csv`),
   `audit_labels.py`.
2. Jed: `extract_frames.py`, `extract_keyframes_audio.py`, then
   `run_captions.py`.
3. Kuma: `run_transnet.py`, `run_siglip.py`, `run_whisper.py`,
   `run_speech_embeddings.py`, `embed_texts.py` (also `run_audio_events.py`
   and `run_faces.py`, whose features are not used by the final model).
4. Jed: `train_boundaries.py --rebuild --features-only` builds
   `outputs/cache/candidates.pkl` (one row per candidate, all features).
5. Kuma: `judge_boundaries.py` scores every candidate of that table (it
   reads the candidate times from it). Then, on Jed, run
   `train_boundaries.py --rebuild --features-only` again to add the
   `judge` columns.
6. Jed: `eval_baselines.py`; experiments: `compare_feature_sets.py`,
   `tune_boundaries.py`, `compare_final_boundaries.py`.
7. Jed: `train_categories.py`.
8. Kuma: `describe_segments.py`, then `predict_producer.py`,
   `compose_descriptions.py`, `eval_descriptions.py` (oracle segments).
9. Final catalogue: `pipeline_e2e.py` (final models, predicted segments) ->
   `describe_segments.py --segments pred` (configs `ocr` then `vlm_fields`)
   -> `predict_producer.py --segments pred` -> `compose_descriptions.py
   --segments pred` -> `write_catalogue.py` -> `check_catalogue.py` ->
   `eval_catalogue.py`.
Feature-group names (prefix of the columns of `candidates.pkl`): `cut`,
`color`, `sem`, `concept`, `audio`, `speaker`, `topic`, `caption` (the base
set), `judge`, plus unused `temp`, `novelty`, `face`, `aevent`, `judge2`.

## Current reference results (aggregates)

- Candidates: 120,179, of which 741 match a reference boundary.
- Boundaries, F1 at 2 s, 5-fold CV by video, mean over CV seeds 0 to 4:
  final model **GB-bag on the base groups + `judge`: 0.466** (per seed
  0.4479, 0.4691, 0.4740, 0.4610, 0.4796); GB-slow on the same features
  0.458; best unsupervised baseline (B4, SigLIP change over 15 s) 0.259.
- End to end (predicted segments): category accuracy 0.856, macro-F1 0.762,
  against 0.840 and 0.721 for one label per video.
- Final catalogue: 1,507 segments, all format checks pass.
Runs are deterministic: the same command must reproduce these numbers to
about 0.001. If it does not, stop and report; never adjust a result.

## Quality bar (lessons from the project 1 reviews)

Project 1 lost its whole code grade because the repository was private, and
the report was criticized for: methods described but not compared,
hyper-parameters tuned on an older pipeline, no train vs validation scores,
cumulative ablations only, class imbalance handled by the threshold only,
and a single figure. Therefore:
- Compare every method on the **same** final features and the **same** five
  CV splits (seeds 0 to 4); report mean and standard deviation; for the
  final claims, add the paired bootstrap over videos.
- Every choice (hyper-parameters, threshold, gap, feature groups) is made
  inside the training folds (nested CV). Never on held-out videos.
- Report train vs validation scores where overfitting is plausible.
- Ablations: leave-one-group-out on the final model.
- Every number in the report comes from a committed script and a documented
  command.
- Check the submission link **without credentials** (`curl` must return 200;
  a clone through your own GitHub login proves nothing).

## Git workflow

- **Claude never runs `git commit`, `git push`, `gh pr create` or
  `gh pr merge`** (team rule). Claude prepares the changes, then gives the
  human the exact commands to type in their own terminal, with the commit
  message. Pull requests are opened and merged by the humans on GitHub.
- One branch per task, `<name>/<NN>-<slug>` (e.g. `pablo/01-model-comparison`),
  then a pull request into `main`. Only Elias pushes to `main`, to merge.
- Commit messages: English, imperative, one logical change per commit. No
  empty or padding commits; never rewrite published history.
- AI usage is declared in the appendix of the report (course rule): Claude
  Code wrote most of the code under the team's supervision.
- Put task files in `tasks/` (ignored by git); never commit them.
- The whole code base is formatted with black 24.8.0 (line length 120, set
  in `pyproject.toml`). Run `black <file>` on every Python file you change;
  `black --check .` must pass before a pull request.

## Code conventions

- Python 3.11 on SCITAS (scikit-learn 1.9, pandas 3, NumPy 2). Code,
  comments, docstrings and commit messages in English.
- Library code in `src/nicollier/`; command-line entry points in
  `scripts/` with a docstring that has a "Usage" section; Slurm jobs in
  `slurm/`; unit tests in `tests/` on fabricated data only.
- Local tests (laptop, no data): `python -m venv .venv`, then
  `.venv/bin/pip install numpy pandas scikit-learn pillow openpyxl pytest`,
  then `.venv/bin/python -m pytest -q --ignore=tests/test_video.py`.
