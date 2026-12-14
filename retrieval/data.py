"""Load the files written by build_data.py (see DATA.md).

    processed/premises.jsonl                     id, full_name, statement, file_path, start, end
    processed/{random,novel_premises}/{train,val,test}.jsonl
                                                 state, positive_premise_ids, file_path,
                                                 theorem, theorem_start
    processed/imports.json                       file -> files it imports directly; gives
                                                 accessible-premise pools (docs/data_contract.md)
    processed/accessible.jsonl                   OPTIONAL explicit candidate pools

Premise ids in the files are strings (Lean full names). Internally each premise
is addressed by its 0-based line number in premises.jsonl, so embeddings and
candidate pools can be plain integer arrays.
"""

from __future__ import annotations

import json
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

PREMISES_FILE = "premises.jsonl"
ACCESSIBLE_FILE = "accessible.jsonl"
IMPORTS_FILE = "imports.json"


def read_jsonl(path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({e})") from e


def write_jsonl(path, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


@dataclass
class Premise:
    idx: int          # line number in premises.jsonl
    id: str           # build_data.py id (full name, suffixed if duplicated)
    full_name: str
    path: str         # file_path: used for in-file negatives
    code: str         # statement
    start: Optional[Tuple[int, int]] = None   # [line, col] span in its file
    end: Optional[Tuple[int, int]] = None

    def text(self) -> str:
        """Encoder input for this premise."""
        if self.full_name and self.full_name not in self.code:
            return f"{self.full_name} : {self.code}"
        return self.code


class Corpus:
    """All premises; integer index = line in premises.jsonl."""

    def __init__(self, premises: List[Premise]):
        self.premises = premises
        self.id_to_idx: Dict[str, int] = {}
        for p in premises:
            if p.id in self.id_to_idx:
                raise ValueError(f"duplicate premise id {p.id!r}")
            self.id_to_idx[p.id] = p.idx
        self.paths: List[str] = [p.path for p in premises]
        by_path: Dict[str, List[int]] = defaultdict(list)
        for p in premises:
            by_path[p.path].append(p.idx)
        self.path_to_ids: Dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=np.int64) for k, v in by_path.items()
        }

    @classmethod
    def load(cls, path) -> "Corpus":
        path = Path(path)
        if path.is_dir():
            path = path / PREMISES_FILE
        def pos(x):
            return None if x is None else (int(x[0]), int(x[1]))

        return cls([
            Premise(i, r["id"], r.get("full_name", r["id"]), r["file_path"], r["statement"],
                    pos(r.get("start")), pos(r.get("end")))
            for i, r in enumerate(read_jsonl(path))
        ])

    def __len__(self) -> int:
        return len(self.premises)

    def text(self, idx: int) -> str:
        return self.premises[idx].text()

    def name(self, idx: int) -> str:
        return self.premises[idx].id

    def to_indices(self, ids, where: str = "") -> List[int]:
        try:
            return [self.id_to_idx[i] for i in ids]
        except KeyError as e:
            raise KeyError(f"{where}: premise id {e.args[0]!r} not in premises.jsonl "
                           "(were the files built by the same build_data.py run?)") from None


@dataclass
class Example:
    id: str
    state: str
    positive_ids: List[int]          # corpus indices
    file: str = ""
    theorem: str = ""
    theorem_start: Optional[List[int]] = None
    accessible_ids: Optional[np.ndarray] = None
    accessible_key: Optional[str] = None


def load_examples(path, corpus: Corpus, limit: Optional[int] = None) -> Tuple[List[Example], dict]:
    """Load one split file. Returns (examples, stats).

    Example ids are "<part>:<line number>" unless the line has an "id" field;
    build_data.py is deterministic, so these are stable across rebuilds.
    """
    path = Path(path)
    examples: List[Example] = []
    stats = {"lines": 0, "dropped_no_positive": 0}
    for line_no, r in enumerate(read_jsonl(path)):
        stats["lines"] += 1
        where = f"{path}:{line_no + 1}"
        pos = sorted(set(corpus.to_indices(r.get("positive_premise_ids", []), where)))
        if not pos:
            stats["dropped_no_positive"] += 1
            continue
        acc = r.get("accessible_ids")
        examples.append(Example(
            id=str(r.get("id", f"{path.stem}:{line_no}")),
            state=r["state"],
            positive_ids=pos,
            file=r.get("file_path", ""),
            theorem=r.get("theorem", ""),
            theorem_start=r.get("theorem_start"),
            accessible_ids=None if acc is None else np.asarray(
                sorted(set(corpus.to_indices(acc, where))), dtype=np.int64),
            accessible_key=r.get("accessible_key"),
        ))
        if limit is not None and len(examples) >= limit:
            break
    stats["examples"] = len(examples)
    return examples, stats


def _pos_key(p: Sequence[int]) -> int:
    """[line, col] -> one integer that sorts the same way."""
    return int(p[0]) * 1_000_000 + int(p[1])


class ImportGraph:
    """Accessible premises from Lean's import graph, as in ReProver
    (`Corpus.get_accessible_premises`): every premise of every file that
    `file` imports, directly or transitively, plus the premises of `file`
    itself that end at or before the theorem's start.

    Pools are computed on demand: storing them would take gigabytes (a
    median test theorem can see ~53K of the 158K premises).
    """

    def __init__(self, imports: Dict[str, List[str]], corpus: Corpus, cache_size: int = 64):
        self.imports = imports
        self.path_to_ids = corpus.path_to_ids
        # Example file paths of dependency packages are relative to the package
        # ("Std/Logic.lean"); the corpus stores them under ".lake/packages/<pkg>/".
        alias: Dict[str, List[str]] = defaultdict(list)
        for p in imports:
            if p.startswith(".lake/packages/"):
                alias[p.split("/", 3)[3]].append(p)
        self.alias = {k: v[0] for k, v in alias.items() if len(v) == 1 and k not in imports}
        # Ends of each file's premises, for the "defined earlier in this file" part.
        self.file_ends: Dict[str, np.ndarray] = {}
        for path, ids in corpus.path_to_ids.items():
            ends = [corpus.premises[i].end for i in ids]
            if all(e is not None for e in ends):
                self.file_ends[path] = np.asarray([_pos_key(e) for e in ends], dtype=np.int64)
        self.cache_size = cache_size
        self._closure: Dict[str, Tuple[str, ...]] = {}
        self._imported: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._last: Tuple[Optional[tuple], Optional[np.ndarray]] = (None, None)

    @classmethod
    def load(cls, data_root, corpus: Corpus) -> Optional["ImportGraph"]:
        path = Path(data_root) / IMPORTS_FILE
        if not path.exists():
            return None
        return cls(json.loads(path.read_text(encoding="utf-8")), corpus)

    def resolve(self, file: str) -> str:
        if file in self.imports:
            return file
        if file in self.alias:
            return self.alias[file]
        raise KeyError(f"theorem file {file!r} is not in {IMPORTS_FILE} "
                       "(were the files built by the same build_data.py run?)")

    def closure(self, file: str) -> Tuple[str, ...]:
        """All files `file` imports, directly or transitively (not itself)."""
        if file not in self._closure:
            seen, stack = set(), list(self.imports.get(file, []))
            while stack:
                f = stack.pop()
                if f not in seen:
                    seen.add(f)
                    stack.extend(self.imports.get(f, []))
            seen.discard(file)
            self._closure[file] = tuple(sorted(seen))
        return self._closure[file]

    def imported_ids(self, file: str) -> np.ndarray:
        arr = self._imported.get(file)
        if arr is None:
            parts = [self.path_to_ids[f] for f in self.closure(file) if f in self.path_to_ids]
            arr = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
            self._imported[file] = arr
            if len(self._imported) > self.cache_size:
                self._imported.popitem(last=False)
        else:
            self._imported.move_to_end(file)
        return arr

    def pool(self, file: str, theorem_start: Sequence[int]) -> np.ndarray:
        """Sorted premise indices accessible at `theorem_start` in `file`."""
        file = self.resolve(file)
        key = (file, _pos_key(theorem_start))
        if self._last[0] == key:
            return self._last[1]
        parts = [self.imported_ids(file)]
        if file in self.file_ends:
            before = self.file_ends[file] <= key[1]
            parts.append(self.path_to_ids[file][before])
        pool = np.sort(np.concatenate(parts))
        self._last = (key, pool)
        return pool

    def __getstate__(self):
        # DataLoader workers get a copy: send it without the caches.
        state = self.__dict__.copy()
        state["_imported"], state["_last"] = OrderedDict(), (None, None)
        return state


class AccessibleIndex:
    """Resolves the candidate pool of an example.

    `get` returns a sorted index array, or None meaning "every premise".
    In order of precedence: an example's own `accessible_ids`, its
    `accessible_key` into accessible.jsonl, the import-graph pool computed
    from its `file_path` + `theorem_start` (when imports.json exists), else None.
    `AccessibleIndex.everything()` ignores all pools and ranks every premise.
    """

    def __init__(self, keyed: Optional[Dict[str, np.ndarray]] = None,
                 graph: Optional[ImportGraph] = None, all_premises: bool = False):
        self.keyed = keyed or {}
        self.graph = graph
        self.all_premises = all_premises

    @classmethod
    def everything(cls) -> "AccessibleIndex":
        return cls(all_premises=True)

    @classmethod
    def load(cls, data_root, corpus: Corpus, use_imports: bool = True) -> "AccessibleIndex":
        path = Path(data_root) / ACCESSIBLE_FILE
        keyed = {}
        if path.exists():
            keyed = {
                r["key"]: np.asarray(sorted(set(corpus.to_indices(r["ids"], str(path)))),
                                     dtype=np.int64)
                for r in read_jsonl(path)
            }
        graph = ImportGraph.load(data_root, corpus) if use_imports else None
        return cls(keyed, graph)

    @property
    def is_all_premises(self) -> bool:
        """True if every example is ranked against the whole corpus."""
        return self.all_premises or (not self.keyed and self.graph is None)

    def get(self, ex: Example) -> Optional[np.ndarray]:
        if self.all_premises:
            return None
        if ex.accessible_ids is not None:
            return ex.accessible_ids
        if ex.accessible_key is not None:
            try:
                return self.keyed[ex.accessible_key]
            except KeyError:
                raise KeyError(
                    f"example {ex.id} has accessible_key {ex.accessible_key!r} "
                    f"which is not in {ACCESSIBLE_FILE}"
                ) from None
        if self.graph is not None and ex.file and ex.theorem_start is not None:
            return self.graph.pool(ex.file, ex.theorem_start)
        return None


def split_path(data_root, split: str, part: str) -> Path:
    return Path(data_root) / split / f"{part}.jsonl"
