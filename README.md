# Tool Marks

Code for the paper *Tool Marks: Tracing Distilled Models Through Their Tool Calls*.

The test asks which company's model taught a suspect model. It works on public agent runs, which are transcripts of a company's model solving tasks with tools. The suspect reads the tool calls in them, and its released weights give the number of bits that it needs for each character. A model that learned from Claude needs fewer bits where Claude writes in its own way, for example `grep -ril`.

Two groups of models give the comparison. *Students* are models that we trained on the runs of a known teacher, and they show which characters tell the teachers apart. *Reference models* are public models with no known training link to that company, and they show how high an unrelated model scores. A suspect is called Claude-like or GPT-like when its score for that company is significantly higher than the scores of the reference models.

A positive result means that the suspect's tool calls resemble those of a company's models. It does not prove distillation, and a negative result does not rule it out.

## The score

The test covers ten teachers, six Claude models and four GPT models. For a model M and a teacher T:

1. `L_T(M)` is the mean number of bits per character that M needs on the held-out tool calls. Characters that students of T predict better than students of the other teachers weigh more. `B_T` is the same mean for the 13 students that set the weights.
2. `r_T = ln(B_T / L_T)`, and `s_T` is `r_T` minus its mean over the ten teachers.
3. `z_T` is `s_T` in standard deviations of the company's reference models from their mean. `v` is the mean of `z_T` over the company's teachers.
4. `t = (v - mean) / (sd * sqrt(1 + 1/m))` compares `v` with the m reference models of the company, 19 for Anthropic and 17 for OpenAI. The p-value is one-sided with m - 1 degrees of freedom.

A model is called Claude-like or GPT-like when p is at most 0.0125. A reference model under test is left out of its own comparison.

## Install

Python 3.11 or newer. [REPRODUCE.md](REPRODUCE.md) goes from these commands to every table and figure of the paper.

```
pip install -e .              # the analysis from stored losses
pip install -e ".[models]"    # training and reading with PyTorch
pip install -e ".[vllm]"      # reading large models with vLLM
pip install -e ".[detectors]" # the detectors that we compare against
pip install -e ".[figures]"   # plain versions of the figures
```

## Recompute the numbers of the paper

The repository holds the loss `L_T` of every model in the paper, so this needs no GPU and no download, and takes under a minute.

```
python -m analysis
python -m analysis.figures --out figures   # needs pip install -e ".[figures]"
```

`python -m analysis.public_models` prints one part alone, here the map of public models. [REPRODUCE.md](REPRODUCE.md) lists which part prints which result.

## Test a model

You need the released weights of the model and one GPU that holds it. The character weights and the losses of the reference models come with this repository.

```
pip install -e ".[models,vllm]"
python -m toolmarks.runs runs                          # public runs, 2.2 GB
python -m toolmarks.training_sets --runs runs --model Qwen/Qwen3.5-9B --tokens 110000 --seeds 1 --out sets
python -m toolmarks.rows held-out --split sets/split.json --runs runs --model ORG/MODEL --out rows/my-model.jsonl
python -m toolmarks.read --backend vllm --model ORG/MODEL --rows rows/my-model.jsonl \
    --runs runs --split sets/split.json --out bits/my-model.npz
python -m toolmarks.identify bits/my-model.npz
```

For GLM-5.3 the last command prints

```
GLM-5.3: Anthropic
  Anthropic  v +2.37  t   4.73  p 8.30e-05  (19 reference models)
  OpenAI     v -2.16  t  -3.05  p 9.96e-01  (17 reference models)
  score by teacher: Opus 4.7 +0.090, Fable 5 +0.068, Opus 5 +0.068, Opus 4.8 +0.039, Opus 4.5 +0.001, Opus 4.6 -0.001, GPT-5.2 -0.038, GPT-5.4 -0.057, GPT-5.6 Sol -0.067, GPT-5.5 -0.103
```

A chat template without tool calls also works, because the call is then written as text.

## Layout

| Path | What it holds |
|---|---|
| `toolmarks/runs.py`, `training_sets.py`, `rows.py` | public runs, the choice of training runs, tokens in each model's chat format |
| `toolmarks/train.py`, `read.py`, `align.py` | training a student, reading a model, bits per character |
| `toolmarks/score.py`, `significance.py`, `identify.py` | character weights and scores, p-values, the test |
| `toolmarks/detectors/` | the detectors that we compare against |
| `analysis/` | the tables, counts and figures of the paper, from the stored losses |
| `data/teachers.csv`, `students.csv` | the ten teachers with their 13 sets of runs, and the 171 students of the main counts |
| `data/reference_models.csv`, `public_models.csv` | the reference models, and each public model with its lab, release date and base model |
| `data/scores/losses.csv`, `baselines.csv` | `L_T` of every student, reference model and public model, and `B_T` |
| `data/scores/repeats.csv`, `repeats_by_weight_seed.csv` | p-values and counts for the other training seeds of the character weights |
| `data/character_weights.npz` | how much each character of the runs counts for each teacher, from the 13 students of seed 1 |
| `data/reading_settings.csv` | revision and settings with which each model was read |
| `data/detectors/`, `data/trend/`, `data/what_the_test_reads/` | stored results behind the other tables |

## What is not here

- The public runs. We found no license for them, so `toolmarks.runs` downloads them from their source.
- The students that we trained. They can be trained again from the public runs.
- The code that split Qwen3.5-27B over four GPUs.

## License

MIT, see [LICENSE](LICENSE). [THIRD_PARTY.md](THIRD_PARTY.md) covers the code and data of others.
