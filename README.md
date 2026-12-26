# Tool Marks

Code for the paper *Tool Marks: Tracing Distilled Models Through Their Tool Calls*.

The test asks which company's model taught a suspect model. It works on public agent runs, which are transcripts of a company's model solving tasks with tools. The suspect reads the tool calls in them, and its released weights give the number of bits that it needs for each character. A model that learned from Claude needs fewer bits where Claude writes in its own way, for example `grep -ril`.

Two groups of models give the comparison. *Students* are models that we trained on the runs of a known teacher, and they show which characters tell the teachers apart. *Reference models* are public models with no known training link to that company, and they show how high an unrelated model scores. A suspect is called Claude-like or GPT-like when its score for that company is significantly higher than the scores of the reference models.

A positive result means that the suspect's tool calls resemble those of a company's models. It does not prove distillation, and a negative result does not rule it out.

## Install

Python 3.11 or newer. [REPRODUCE.md](REPRODUCE.md) goes from these commands to every table and figure of the paper.

```
pip install -e .              # the analysis from stored scores
pip install -e ".[models]"    # training and reading with PyTorch
pip install -e ".[vllm]"      # reading large models with vLLM
pip install -e ".[detectors]" # the detectors that we compare against
pip install -e ".[figures]"   # plain versions of the figures
```

## Recompute the numbers of the paper

The repository holds the score of every model in the paper, so this needs no GPU and no download, and takes under a minute.

```
python -m analysis
python -m analysis.figures --out figures   # needs pip install -e ".[figures]"
```

`python -m analysis.public_models` prints one part alone, here the map of public models. [REPRODUCE.md](REPRODUCE.md) lists which part prints which result.

## Test a model

You need the released weights of the model and one GPU that holds it. The character weights and the scores of the reference models come with this repository.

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
  Anthropic  score +0.100  t   3.66  p 8.97e-04  (19 reference models)
  OpenAI     score -0.080  t  -1.12  p 8.61e-01  (17 reference models)
```

A model is called Claude-like or GPT-like when p is at most 0.0125. A chat template without tool calls also works, because the call is then written as text.

## Layout

| Path | What it holds |
|---|---|
| `toolmarks/runs.py`, `training_sets.py`, `rows.py` | public runs, the choice of training runs, tokens in each model's chat format |
| `toolmarks/train.py`, `read.py`, `align.py` | training a student, reading a model, bits per character |
| `toolmarks/score.py`, `significance.py`, `identify.py` | character weights and scores, p-values, the test |
| `toolmarks/detectors/` | the detectors that we compare against |
| `analysis/` | the tables, counts and figures of the paper, from the stored scores |
| `data/teachers.csv`, `reference_models.csv`, `public_models.csv` | the teachers, the reference models, and each public model with its release date and scores |
| `data/scores/` | the scores of all students and reference models, for each version of the read and each training seed of the weights |
| `data/character_weights.npz` | how much each character of the runs counts for each teacher, from the 13 students of seed 1 |
| `data/reading_settings.csv` | revision and settings with which each model was read |
| `data/detectors/`, `data/trend/`, `data/what_the_test_reads/` | stored results behind the other tables |

## What is not here

- The public runs. We found no license for them, so `toolmarks.runs` downloads them from their source.
- The students that we trained. They can be trained again from the public runs.
- The code that split Qwen3.5-27B over four GPUs.

## License

MIT, see [LICENSE](LICENSE). [THIRD_PARTY.md](THIRD_PARTY.md) covers the code and data of others.
