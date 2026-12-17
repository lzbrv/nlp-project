# Do In-File Negatives Improve Generalization in Lean 4 Premise Retrieval?

COMS 4705 project — Leo Zubarev, Joel Lazcano.

We reimplement the retrieval component of ReProver (a ByT5-small DPR-style dual
encoder) and run a controlled ablation of its negative sampling — **in-file**
negatives vs. **uniformly random** accessible negatives — on LeanDojo Benchmark 4
(v7), evaluating on both the `random` and `novel_premises` splits.

## Who owns what (from the proposal)

| Area | Lead | Where |
|---|---|---|
| LeanDojo preprocessing, accessible-premise sets, BM25 | Leo | `build_data.py` → `processed/`, see [`DATA.md`](DATA.md) |
| DPR training loop, experiment management, error analysis | Joel | `retrieval/`, `configs/`, `scripts/` |

`retrieval/` reads `build_data.py`'s `processed/` files directly. What it relies
on, how accessible-premise pools are computed, and how BM25 runs through the
shared evaluator are in
**[`docs/data_contract.md`](docs/data_contract.md)**.

## Layout

```
retrieval/
  data.py        load the contract files; resolve accessible-premise pools
  negatives.py   in-file vs random negative sampling  (the ablation variable)
  model.py       shared ByT5 encoder, mean pooling, cosine similarity
  losses.py      ReProver MSE loss (default) and multi-positive InfoNCE
  train.py       training loop: in-batch + 3 explicit negatives, warmup, bf16,
                 val-based checkpoint selection, resumable checkpoints
  evaluate.py    rank accessible (or all) premises: R@1, R@10, MRR + bootstrap CIs,
                 seen/unseen-premise breakdown, same-file error rate
  analysis.py    paired comparison, diff-in-diff across splits,
                 model disagreements, results table across seeds
configs/base.yaml   ReProver-style defaults      configs/smoke.yaml  tiny run
scripts/run_grid.sh full {split} x {negatives} x {seed} grid + evaluation
tests/              offline tests on synthetic data with a tiny random encoder
bm25_eval.py        BM25 baseline through the shared evaluator -> results/bm25.json
build_data.py       LeanDojo Benchmark 4 -> processed/ (see DATA.md)
peek.py             print the structure of the raw LeanDojo files (exploration only)
notebooks/          Colab version of the training grid
results/bm25.json   BM25 test-set numbers with bootstrap CIs
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q          # ~15 s on CPU, no downloads
```

Then build the data as described in [`DATA.md`](DATA.md) (download the
LeanDojo tarball, `python build_data.py` → `processed/`). Check that
`processed/imports.json` exists: without it, validation and evaluation silently
rank all premises instead of accessible ones (`log.jsonl` records which setting
was used as `val_candidates` in the `data` event).

`requirements.txt` pins `transformers<5`; the tests also pass with 5.x. Use the
same version on every machine that trains or evaluates.

## Reproducing the report

The report's results come from the 4-run grid {`random`, `novel_premises`} ×
{`in_file`, `random`} negatives, seed 0, trained with **InfoNCE** (temperature
0.05) instead of ReProver's MSE loss, which stalled at the constant-score
solution in our early runs. The loss is the only departure in the objective;
both negative strategies use the same loss and the same settings.

```bash
# 0. data and tests (see Setup)
python build_data.py && pytest -q

# 1. learning check (~30 min): train on 500 examples and evaluate on the same
#    examples. Training-set R@10 should be far above BM25 (~13%).
python -m retrieval.train --config configs/smoke.yaml \
  --set train.loss=infonce data.max_train_examples=500 train.max_steps=400 run_name=check_infonce
python -m retrieval.evaluate --run-dir runs_smoke/check_infonce --part train --limit 500 --no-seen-unseen

# 2. the grid. Pick N from sec_per_step in log.jsonl so a run takes <= 2 h;
#    warmup ~5% of steps, validate/checkpoint 3 times per run.
#    Values used for the report: N=TODO, train.batch_size=TODO, GPU=TODO.
SEEDS="0" scripts/run_grid.sh train.loss=infonce model.max_len=1024 \
  train.max_steps=N train.warmup_steps=N/20 train.eval_every=N/3 train.ckpt_every=N/3

# 3. extra seeds, same overrides (optional)
SEEDS="1 2" scripts/run_grid.sh train.loss=infonce model.max_len=1024 ...
```

`run_grid.sh` takes bare `KEY=VALUE` overrides, resumes interrupted runs, skips
finished ones, and evaluates every run's best checkpoint on the test set in both
candidate settings (accessible premises and all premises).

Single runs, for debugging:

```bash
python -m retrieval.train --config configs/base.yaml \
  --set train.loss=infonce data.split=novel_premises negatives.strategy=random seed=0
python -m retrieval.evaluate --run-dir runs/novel_premises__random__seed0 --part test --candidates both
```

Overrides use `--set key.sub=value`; unknown keys are an error.

### On Colab

[`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) does all of the above on a
Colab GPU with checkpoints on Google Drive: setup, a learning check, step-time
calibration, the grid (resumable after disconnects) and the analysis.
[Open in Colab](https://colab.research.google.com/github/lzbrv/nlp-project/blob/main/notebooks/colab_train.ipynb).
The free T4 takes about 4 s per update, too slow for the full grid; the
report's runs used a dedicated GPU.

Each run directory stores `config.yaml`, `env.json` (git commit, versions,
GPU), `log.jsonl` (loss, lr, in-file fill rate, sec/step, validation metrics),
`best/` and `last/` checkpoints, and `eval_<split>_<part>/` (accessible premises)
and `eval_<split>_<part>_allprem/` (all premises) with `metrics.json` and
`per_example.jsonl`.

BM25: `python bm25_eval.py` writes `results/bm25.json` and per-example results in
`runs_bm25/`, which `analysis compare` accepts like any dense eval dir. Keep
anything that is not a dense run (like BM25) outside `runs/`: `analysis table`
globs `runs/*/eval_*/metrics.json` and reads each run's `config.yaml`.

## Analysis

```bash
# in-file (a) minus random (b) on the same test steps, with paired bootstrap CIs,
# plus a dump of steps where exactly one model gets a positive into its top 10
python -m retrieval.analysis compare \
  runs/novel_premises__in_file__seed0/eval_novel_premises_test \
  runs/novel_premises__random__seed0/eval_novel_premises_test \
  --data-root processed --split novel_premises

# main hypothesis: is the in-file gap larger on novel_premises than on random?
python -m retrieval.analysis did \
  --random-a runs/random__in_file__seed0/eval_random_test \
  --random-b runs/random__random__seed0/eval_random_test \
  --novel-a  runs/novel_premises__in_file__seed0/eval_novel_premises_test \
  --novel-b  runs/novel_premises__random__seed0/eval_novel_premises_test

python -m retrieval.analysis table runs      # markdown table, mean ± sd over seeds
```

`metrics.json` also reports `top1_wrong_same_file_rate` (how often the
highest-ranked wrong premise comes from the same file as a target — the failure
mode in-file negatives target) and `unseen_recall@10` / `seen_recall@10`
(recall restricted to premises that never appear as positives in training).

## Implementation notes

- One training item per (proof step, used premise) pair, as in ReProver; a
  batch column counts as positive for a row if it is *any* premise that step uses.
- Negatives are re-drawn each epoch from an RNG seeded by (seed, epoch, index):
  for a given seed both strategies see identical pairs in identical order, so
  the negative source is the only thing that differs.
- If a file has no eligible in-file negative, the slot is filled uniformly and
  this is logged as `in_file_fill_rate` (report it in the paper).
- Validation and test rank each theorem's accessible premises (from
  `processed/imports.json`, as ReProver does); `--candidates all` ranks all
  158K premises instead. Training negatives are drawn from all premises unless
  `data.accessible_negatives=true`.
- Ties with wrong premises count against the positive (a constant scorer gets
  recall 0, not 1).
- Don't change the tie rule (`retrieval/evaluate.py::rank_one`) or the candidate
  settings without rerunning `bm25_eval.py`: the baseline numbers depend on them.
- Premise ids are Lean full names in every output file; internally a premise is
  its line number in `premises.jsonl`. Example ids are `<part>:<line>`, and
  paired analyses align on them.
- At `model.max_len=1024` about 8% of test proof states are truncated (26–33% at
  512); premises are short (median 116 bytes).
- Run `pytest -q` before every commit.
