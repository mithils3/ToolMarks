<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" width="220" alt="Tool Marks logo: a chisel lifting a pink shaving off a green fingerprint">
  </picture>
</p>

# Tool Marks

Code and stored losses for *Tool Marks: Tracing Distilled Models Through Their Tool Calls*.

## Overview

Tool Marks tests whether an open-weight model resembles Anthropic Claude or OpenAI GPT models in how it writes tool calls. Using public agent transcripts from ten teacher models (six Anthropic Claude models and four OpenAI GPT models across 13 run sets), the method fine-tunes student models on each teacher's runs and weights held-out tool-call characters by how many bits a teacher's student saves over rival teachers. A suspect model's released weights then score those held-out calls in bits per character, and its scores are calibrated against unrelated reference models (19 for Anthropic and 17 for OpenAI) using a one-sided predictive t-test at `p <= 0.0125`.

A positive call measures stylistic resemblance in tool calls to a company's models and does not prove training origin. A negative call does not rule out distillation, because relative scoring across companies can cancel mixtures distilled from both Anthropic and OpenAI teachers.

## Headline Results

All counts below are reproduced directly from the stored losses via `python -m analysis`.

| Evaluation | Result | Notes |
|---|---|---|
| Unseen students (4 base models) | **158 / 158** | 0 wrong-company calls across held-out, half-token, and cross-base splits |
| Reference false positives | **1 / 36** | Leave-one-out: 1 / 19 Anthropic (`LFM2.5-24B-A2B`), 0 / 17 OpenAI |
| Held-out public controls | **0 / 8** | Unrelated public models outside the reference sets |
| Pre-Opus-4.5 controls | **0 / 53** | All tested public models released before Claude Opus 4.5, including base models |
| Post-Opus-4.7 public releases (Claude-like) | **18 / 30** vs **2 / 15** | China-based labs vs other labs |

## Quickstart

### 1. Installation

Requires Python 3.11 or newer. Install the base package for stored-loss analysis, and add optional extras as needed:

```bash
pip install -e .              # core analysis from stored losses (numpy, scipy)
pip install -e ".[models]"    # PyTorch training and reading
pip install -e ".[vllm]"      # fast reading for large models with vLLM
pip install -e ".[detectors]" # baseline detectors (scikit-learn, nltk)
pip install -e ".[figures]"   # plain matplotlib versions of the paper figures
pip install -e ".[test]"      # pytest verification suite
```

### 2. Reproduce Paper Numbers and Figures

The repository includes the stored weighted losses `L_T` and baselines `B_T` for every evaluated model. Recomputing all tables, counts, and figures runs on CPU in under a minute with no GPU and no trajectory download:

```bash
python -m analysis
python -m analysis.figures --out figures   # requires pip install -e ".[figures]"
pytest                                     # requires pip install -e ".[test]"
```

Individual sub-modules can also be run on their own (for example, `python -m analysis.public_models` prints the public-model results). See [REPRODUCE.md](REPRODUCE.md) for the complete command-to-table mapping and full instructions for retraining students and reading models from scratch.

### 3. Test a New Open-Weight Model

Testing a new model requires its released weights and one GPU large enough to load it. Character weights and reference losses are shipped in `data/`, so only the suspect model needs to be read:

```bash
pip install -e ".[models,vllm]"
python -m toolmarks.runs runs                          # download public runs (2.2 GB)
python -m toolmarks.training_sets --runs runs --model Qwen/Qwen3.5-9B --tokens 110000 --seeds 1 --out sets
python -m toolmarks.rows held-out --split sets/split.json --runs runs --model ORG/MODEL --out rows/my-model.jsonl
python -m toolmarks.read --backend vllm --model ORG/MODEL --rows rows/my-model.jsonl \
    --runs runs --split sets/split.json --out bits/my-model.npz
python -m toolmarks.identify bits/my-model.npz
```

Models whose chat templates omit native tool-call formatting are handled automatically by serializing tool calls as text. For `GLM-5.3`, the final command prints:

```text
GLM-5.3: Anthropic
  Anthropic  v +2.37  t   4.73  p 8.30e-05  (19 reference models)
  OpenAI     v -2.16  t  -3.05  p 9.96e-01  (17 reference models)
  score by teacher: Opus 4.7 +0.090, Fable 5 +0.068, Opus 5 +0.068, Opus 4.8 +0.039, Opus 4.5 +0.001, Opus 4.6 -0.001, GPT-5.2 -0.038, GPT-5.4 -0.057, GPT-5.6 Sol -0.067, GPT-5.5 -0.103
```

## How the Score Works

The test scores a model `M` across ten teachers `T` (six Anthropic Claude models and four OpenAI GPT models across 13 run sets):

1. **Weighted cross-entropy (`L_T(M)`, `B_T`):** `L_T(M)` is the weighted mean bits per character that `M` needs on held-out tool calls, where characters that students of `T` predict better than students of rival teachers receive higher weight. `B_T` is the corresponding baseline loss of the 13 seed-1 students that set the character weights.
2. **Relative log-ratio (`r_T`, `s_T`):** Compute `r_T = ln(B_T / L_T(M))` and center across all ten teachers so `s_T = r_T - mean_T(r_T)`.
3. **Company composite (`z_T`, `v`):** Standardize each `s_T` into `z_T` using the mean and standard deviation of the company's reference models, then average `z_T` over that company's teachers to obtain `v`.
4. **Predictive t-test (`t`, `p`):** Compare `v` against the company's `m` reference models (`m = 19` for Anthropic and `m = 17` for OpenAI) via `t = (v - mean) / (sd * sqrt(1 + 1/m))`, yielding a one-sided p-value with `m - 1` degrees of freedom.

A model is called Claude-like or GPT-like when `p <= 0.0125`. Whenever a reference model itself is evaluated, it is left out of its own reference set.

## Repository Layout

| Path | Description |
|---|---|
| `toolmarks/runs.py`, `toolmarks/training_sets.py`, `toolmarks/rows.py` | Public run downloader, task split and training-set selection, and model-specific chat-template tokenization |
| `toolmarks/train.py`, `toolmarks/read.py`, `toolmarks/align.py` | Student fine-tuning, PyTorch and vLLM log-probability reading, and character-level bit alignment |
| `toolmarks/score.py`, `toolmarks/significance.py`, `toolmarks/identify.py`, `toolmarks/stored.py` | Character weighting, teacher scoring, predictive t-tests, CLI identification, and stored-data loaders |
| `toolmarks/detectors/` | Baseline detectors compared in the paper (`rawat.py`, `atlas.py`, `scout.py`, `classifier.py`, `tfidf.py`) |
| `analysis/` | Scripts that recompute every paper table, count, control check, and figure from stored losses |
| `tests/` | Unit tests and paper-number verification (`tests/test_paper_numbers.py`) |
| `data/teachers.csv`, `data/students.csv` | Ten teachers across 13 run sets, plus metadata for the 171 evaluated students |
| `data/reference_models.csv`, `data/public_models.csv` | Reference-set memberships and metadata (lab, release date, base model) for all 171 public models |
| `data/scores/losses.csv`, `data/scores/baselines.csv` | Stored weighted losses `L_T` for every student, reference model, and public model, along with `B_T` |
| `data/scores/repeats.csv`, `data/scores/repeats_by_weight_seed.csv` | Repeat-seed p-values and summary counts across weight-setting seeds |
| `data/character_weights.npz` | Precomputed per-character teacher weights from the 13 seed-1 students |
| `data/reading_settings.csv` | Exact Hub revisions, context limits, and vLLM reading options for every public model |
| `data/detectors/`, `data/trend/`, `data/what_the_test_reads/` | Stored outputs backing the detector comparisons, release-date trends, and character-attribution analyses |

## What Is Not Included

- **Public agent runs:** The raw tau3-bench transcripts carry no explicit license, so `toolmarks.runs` downloads them directly from their source.
- **Trained student checkpoints:** All students can be retrained from the public runs using `toolmarks.train` and the exact base-model revisions documented in [REPRODUCE.md](REPRODUCE.md).
- **Multi-GPU training script for Qwen3.5-27B:** The two `Qwen3.5-27B` students were trained across four GPUs with a separate sharded script outside `toolmarks.train`.

## License

Released under the MIT License; see [LICENSE](LICENSE). Third-party code and dataset notices are documented in [THIRD_PARTY.md](THIRD_PARTY.md).
