# Reproducing the paper

There are three ways in, from the cheapest to the most expensive.

| | What you do | What you need |
|---|---|---|
| 1 | Recompute the tables, counts and p-values from the stored losses | a laptop, no download |
| 2 | Train the 13 students of one seed, read the reference models, and test a model | one GPU with 96 GB (more for the largest reference model), the public runs |
| 3 | Train all 184 students and read all 171 public models | several GPUs, the public runs, the released weights of each model |

## 1. From the stored losses

```
pip install -e ".[detectors,figures,test]"
python -m analysis                        # every number below, in under a minute
python -m analysis.figures --out figures  # a plain version of each data figure
pytest                                    # checks the main numbers against the paper
```

| Result in the paper | Command |
|---|---|
| Students with a known teacher (158 of 158 identified, 0 wrong), with confidence intervals | `python -m analysis.known_answers` |
| Unrelated models (1 of 36 reference tests, 0 of 8 held-out public models), choice of teachers, repeat training runs | `python -m analysis.known_answers` |
| Map of public models (18 of 30 from China-based labs against 2 of 15 unstarred from other labs), counts for 2026, base models, models before Opus 4.5 (0 of 53) | `python -m analysis.public_models` |
| Models released after Opus 5 above all 126 earlier models (15 of 20 on Opus 4.8 and 5 of 20 on Opus 5, against 0 of 20) | `python -m analysis.public_models` |
| Choice of reference models, other choices in the test, a null distribution with heavier tails (17 of 30 against 0 of 29) | `python -m analysis.controls` |
| Comparison with Rawat et al., ATLAS, SCOUT and the classifiers, AUROC | `python -m analysis.detectors` |
| Which characters carry the weight, style markers | `python -m analysis.what_the_test_reads` |
| Trend over release dates, results weaker than the main ones | `python -m analysis.trend` |

Two results are stored as they came out of the full run, because their inputs are too large for the repository:

- `data/scores/repeats.csv` and `repeats_by_weight_seed.csv` for character weights from the students of seeds 2 to 5. For seed 1 the tests recompute the p-values from the losses.
- `data/what_the_test_reads/`, which `analysis.tool_call_parts` makes from the bits of every character.

## 2 and 3. From the public runs

Install the parts that need a GPU with `pip install -e ".[models,vllm]"`. Qwen3.5 students also need `flash-linear-attention` and Nemotron students need `mamba-ssm`; without them the training is slow or runs out of memory.

The paper trained 184 students: 65 on Qwen3.5-9B, 65 with half the tokens, and 54 on three other base models. It read these and 171 public models, 19 of which serve as reference models. One Qwen3.5-9B student took a median of 3.5 minutes on one GH200. The large public models need several GPUs each.

**Download the runs.** This fetches 13 public sets of agent runs (2.2 GB) from the tau3-bench leaderboard and writes them as chat messages. We found no license for these files, so this repository does not hold them, and you should not publish them or the converted copies.

```
python -m toolmarks.runs runs
```

**Choose the training runs.** One call splits the tasks into training and held-out tasks and chooses the training runs for five training seeds. The students of seed 1 set the character weights, which say how much each character of a tool call counts for each teacher. The students of seed 2 are the calibration students, which check that each teacher can be used, and seeds 3 to 5 are the held-out students.

```
BASE=Qwen/Qwen3.5-9B
python -m toolmarks.training_sets --runs runs --model $BASE --tokens 110000 --seeds 1 2 3 4 5 --out sets
```

**Train and read the students of one seed.** The held-out rows are the runs that every model reads, in the format of its own tokenizer and chat template. The output of `toolmarks.read` is the number of bits that the model needs for each character of the tool calls.

```
SEED=1
python -m toolmarks.rows training --sets sets/seed$SEED.json --runs runs --model $BASE --out rows/seed$SEED
python -m toolmarks.rows held-out --split sets/split.json --runs runs --model $BASE --out rows/held-out/Qwen3.5-9B.jsonl
for ROWS in rows/seed$SEED/*.jsonl; do
    NAME=$(basename $ROWS .jsonl)-s$SEED        # for example claude-opus-5-s1
    python -m toolmarks.train --model $BASE --rows $ROWS --seed $SEED --out students/$NAME
    python -m toolmarks.read --model students/$NAME --rows rows/held-out/Qwen3.5-9B.jsonl \
        --runs runs --split sets/split.json --out bits/students/$NAME.npz
done
```

**Read a reference model or a public model.** Name the output after the `model` column of `data/reading_settings.csv`, because the test finds the reference models by name. That file also holds the revision, the longest prompt and the vLLM options of each model, and `toolmarks.read` uses them when `--model` is the Hub id. Some models run code from their own repository, which `toolmarks.rows` allows only with `--trust-remote-code`. For a model that is not in that file, `toolmarks.read` allows it with `--vllm-options '{"trust_remote_code": true}'`.

```
python -m toolmarks.rows held-out --split sets/split.json --runs runs --model LiquidAI/LFM2-700M --out rows/held-out/LFM2-700M.jsonl
python -m toolmarks.read --backend vllm --model LiquidAI/LFM2-700M --rows rows/held-out/LFM2-700M.jsonl \
    --runs runs --split sets/split.json --out bits/references/LFM2-700M.npz
```

The vLLM settings are for GPUs with 96 GB. On one with 24 GB, add `--vllm-options '{"gpu_memory_utilization": 0.5, "max_num_batched_tokens": 2048}'`. LFM2-700M then takes 2 minutes and 16 GB.

**Run the test.** With the character weights and reference losses of this repository it needs only the suspect:

```
python -m toolmarks.identify bits/suspects/my-model.npz
```

With the 13 students of seed 1 and the reference models that you read yourself:

```
python -m toolmarks.identify --students bits/students --references bits/references --runs runs --split sets/split.json \
    bits/suspects/my-model.npz
```

It prints v, t and p for each company, the company if one is identified, and the score for each teacher. For a model of the paper, compare the scores by teacher with the stored ones:

```
python -c "from toolmarks import stored; print(stored.scores('GLM-5.3'))"
```

**Which characters carry the weight.** This needs the students of all seeds.

```
python -m analysis.tool_call_parts --runs runs --split sets/split.json --students bits/students \
    --references bits/references --public bits/public --out what_the_test_reads
```

## Exact versions of the models

A Hub id loads the newest version of a model. For the version of the paper, download it with the revision and give the folder as `--model`:

```
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir models/Qwen3.5-9B
```

The revisions of the models that we read are in `data/reading_settings.csv`. The students started from these:

| Base model | Revision |
|---|---|
| Qwen/Qwen3.5-9B | c202236235762e1c871ad0ccb60c8ee5ba337b9a |
| ibm-granite/granite-4.2-8b | f8de16cdcdbc6c779ca517604e050d82cc119e44 |
| nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 | dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f |
| Qwen/Qwen3.5-27B | fc05daec18b0a78c049392ed2e771dde82bdf654 |

## The variants in the paper

- Students with half the tokens: `--tokens 55000 --out sets-half`, in a folder of its own.
- Other base models: train on the runs that were chosen with Qwen3.5-9B, so keep `sets` as it is and change the model for `toolmarks.rows`, `toolmarks.train` and `toolmarks.read` only. The two Qwen3.5-27B students were trained on four GPUs, which `toolmarks.train` does not do.

## The other detectors

Two of them work on bits per character. Rawat et al. also needs the bits of the base model before training.

```
python -m toolmarks.detectors.rawat --runs runs --split sets/split.json --base bits/Qwen3.5-9B.npz bits/suspects/my-model.npz
python -m toolmarks.detectors.classifier --runs runs --split sets/split.json --students bits/students bits/suspects/my-model.npz
```

The others read commands that the suspect writes itself, which `toolmarks.detectors.write_commands` collects first. `scout`, `atlas` and `tfidf` in the same folder begin with their commands. SCOUT needs two NLTK files, `python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng`. ATLAS needs the authors' repository, Qwen2.5-7B and the public runs of two Gemini models.

## What to expect

To try the whole path on one GPU with 24 GB, set `BASE=LiquidAI/LFM2-700M` for `toolmarks.rows`, `toolmarks.train` and `toolmarks.read`. One student trains in about a minute and is read in two. We trained students of Opus 5 and GPT-5.4 this way, and each saved more bits than the other on all 39 held-out tasks of its own teacher.

On the public runs of December 2026, `toolmarks.training_sets` prints 38 training and 39 held-out tasks, and the five seeds use task orders 11, 1019, 2017, 3012 and 4007 with 23, 27, 25, 26 and 29 steps. Other numbers mean that the public files have changed.

Rounding in the optimizer is random, so a student that you train again is a different student. The paper repeats the test over all 20 pairs of training seeds and identifies 13 of 13 students each time.
