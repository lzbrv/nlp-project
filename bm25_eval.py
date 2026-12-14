"""
BM25 baseline (our own vectorized implementation, Okapi BM25).

Scores premises for every test proof state and evaluates them with the SAME
code as the dense retriever (retrieval.evaluate), in both candidate settings:

  accessible   rank only premises the theorem's file can use (processed/imports.json)
  all          rank all 158K premises (the setting in the milestone)

Per-example outputs land where `python -m retrieval.analysis compare` can use
them against the dense runs:
  runs_bm25/eval_<split>_test/            accessible premises
  runs_bm25/eval_<split>_test_allprem/    all premises
and a summary (means with bootstrap 95% CIs) goes to results/bm25.json.

Requires: numpy scipy scikit-learn torch (pip install -r requirements.txt)
Run from the repo root after build_data.py:  python bm25_eval.py
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from retrieval.data import Corpus, load_examples, split_path
from retrieval.evaluate import (CANDIDATE_SETTINGS, candidate_index, candidates_label,
                                evaluate_with_scorer, summarize, train_positive_set,
                                write_results)

SPLITS = ["random", "novel_premises"]
K1, B = 1.5, 0.75          # standard BM25 parameters (same defaults as rank_bm25)
BATCH = 64                 # queries scored at once


def tokenize(text):
    # Words/identifiers incl. Unicode letters; dotted names split into parts
    # (Nat.add_comm -> Nat, add_comm). Case is kept.
    return re.findall(r"\w+", text)


class BM25:
    def __init__(self, documents):
        self.vectorizer = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        tf = self.vectorizer.fit_transform(documents).tocsr().astype(np.float32)
        n_docs = tf.shape[0]
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
        # Per (doc, term) weight: idf * tf*(k1+1) / (tf + k1*(1 - b + b*dl/avgdl))
        row_of_entry = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        norm = K1 * (1 - B + B * doc_len[row_of_entry] / doc_len.mean())
        self.weights = tf.copy()
        self.weights.data = idf[tf.indices] * tf.data * (K1 + 1) / (tf.data + norm)
        self.vocab_size = tf.shape[1]

    def __call__(self, batch):
        """[len(batch), n_docs] scores; query terms not in the premise vocabulary are ignored."""
        q = self.vectorizer.transform(ex.state for ex in batch).astype(np.float32)
        return (self.weights @ q.T).toarray().T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="processed")
    ap.add_argument("--out", default="runs_bm25")
    ap.add_argument("--summary", default="results/bm25.json")
    ap.add_argument("--part", default="test", choices=["val", "test"])
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.time()
    corpus = Corpus.load(args.data_root)
    # Same text as before (the raw declaration), not the encoder's "name : code" input.
    bm25 = BM25([p.code for p in corpus.premises])
    print(f"Indexed {len(corpus)} premises, vocab {bm25.vocab_size} ({time.time() - t0:.0f}s)")

    summary = {}
    for split in SPLITS:
        examples, stats = load_examples(split_path(args.data_root, split, args.part), corpus)
        train_pos = train_positive_set(args.data_root, split, corpus)
        for setting, suffix in CANDIDATE_SETTINGS.items():
            t0 = time.time()
            accessible = candidate_index(setting, args.data_root, corpus)
            per_ex = evaluate_with_scorer(examples, bm25, corpus, accessible, batch_size=BATCH,
                                          train_positive_ids=train_pos)
            metrics = summarize(per_ex, n_boot=args.n_boot)
            metrics.update({"method": "bm25", "split": split, "part": args.part,
                            "candidates": candidates_label(accessible), "data_stats": stats})
            write_results(Path(args.out) / f"eval_{split}_{args.part}{suffix}", per_ex, metrics)
            summary.setdefault(setting, {})[split] = metrics
            m = {k: metrics[k]["mean"] for k in ("recall@1", "recall@10", "mrr")}
            print(f"{setting:10s} {split:15s} R@1 {100 * m['recall@1']:.1f}  "
                  f"R@10 {100 * m['recall@10']:.1f}  MRR {m['mrr']:.3f}  "
                  f"(n={len(per_ex)}, {time.time() - t0:.0f}s)")

    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text(json.dumps(summary, indent=2))
    print(f"Saved {args.summary}; per-example results in {args.out}/")


if __name__ == "__main__":
    main()
