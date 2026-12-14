# Data contract: `build_data.py` → `retrieval/`

The file formats are defined by **[`DATA.md`](../DATA.md)** (Leo's
`build_data.py`). `retrieval/` reads them as-is from `processed/` — nothing to
convert. This page records exactly what the retriever relies on, and proposes
how accessible-premise pools are computed.

## What `retrieval/` reads

| file | fields used |
|---|---|
| `processed/premises.jsonl` | `id` (must be unique), `full_name`, `statement` (encoder input; prefixed with `full_name :` if the name is not in it), `file_path` (in-file negatives), `end` (accessible pools) |
| `processed/{random,novel_premises}/{train,val,test}.jsonl` | `state`, `positive_premise_ids`, `file_path`, `theorem`, `theorem_start` (accessible pools) |
| `processed/imports.json` | file → directly imported files (accessible pools) |

- **Premise ids are the Lean full names** (`id` from `premises.jsonl`;
  for the 46 duplicated names that is `name@file:line:col`). All outputs
  (`per_example.jsonl`: `positive_ids`, `top_ids`, `top_wrong_id`; disagreement
  dumps) use these ids. Only inside the code is a premise also addressed by its
  line number, so embeddings and candidate pools can be integer arrays.
- Each example gets the id `"<part>:<line number>"` (e.g. `test:17`), which
  `per_example.jsonl` and the paired analyses use to align models. This relies
  on `build_data.py` writing lines in a deterministic order (it does). If an
  example line ever carries an `id` field, that is used instead.
- An unknown premise id in a split file is a hard error (it means the files
  came from different builds).

## Accessible-premise pools

`build_data.py` writes `processed/imports.json` (file → files it imports
directly). When it exists, `AccessibleIndex.load` builds an `ImportGraph` and
`get(example)` returns that theorem's pool: premises of all transitively
imported files plus premises of its own file ending at or before
`theorem_start` (ReProver's `get_accessible_premises`). Nothing is stored per
theorem; pools are computed on demand and cached per file.

Where pools are used:

| place | default | switch |
|---|---|---|
| validation during training | accessible | (delete `imports.json` for all premises) |
| `retrieval.evaluate` | accessible → `eval_<split>_<part>/` | `--candidates all` → `eval_<split>_<part>_allprem/`, `--candidates both` for both with one premise encoding |
| training negatives | all premises | `data.accessible_negatives=true` |

`metrics.json` records `"candidates": "accessible" | "all"`, and
`analysis table` keeps the two settings in separate rows.

Explicit pools still work and take precedence over `imports.json`: an
`accessible_ids` list on a split line, or an `accessible_key` into
`processed/accessible.jsonl` (`{"key": ..., "ids": [...]}` lines).

**Ties.** A positive's rank is 1 + (candidates scored strictly higher) +
(wrong candidates scored *equal*). A flat scorer therefore ranks every positive
last, not first; ties between two positives do not penalize either.

## Plugging in BM25 (or any other scorer)

`retrieval.evaluate.evaluate_with_scorer(examples, scorer, corpus, accessible)`
takes any callable `scorer(batch_of_examples) -> array[B, len(corpus)]` of
scores over all premises in `premises.jsonl` line order (higher = better;
non-accessible entries are masked for you). It returns the same per-example
records as the dense model; save them with `retrieval.evaluate.write_results`
and `summarize`, and `python -m retrieval.analysis compare` then works across
BM25 and DPR runs. `bm25_eval.py` is the worked example: it does exactly this for both
candidate settings (`candidate_index("accessible" | "all", ...)`).
