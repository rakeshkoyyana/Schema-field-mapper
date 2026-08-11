"""
Stage 2/3: Independent enrichment + cross-schema candidate retrieval.

This module never sends both schemas to an LLM. It builds a lightweight
TF-IDF vector space over ALL field descriptions (source + destination
combined is fine here -- this is pure linear algebra, not a prompt), then
uses cosine similarity to:

  1. Pair each source table with its most likely destination collection.
  2. For every source field, shortlist the top-k destination fields
     *within that paired collection* as candidates.

The shortlist is what gets handed to the LLM in stage 4 -- a handful of
plausible fields, not the full destination schema.
"""

from __future__ import annotations
import re
import numpy as np
from collections import Counter
from .schemas import TableDef, FieldDef

_ABBREV = {
    "emp": "employee", "dept": "department", "cd": "code", "nm": "name",
    "dt": "date", "ts": "timestamp", "sal": "salary", "lvl": "level",
    "stat": "status", "ctr": "center", "prov": "province", "tz": "timezone",
    "loc": "location", "mgr": "manager", "id": "id", "fk": "reference",
    "pk": "primary key", "f": "first", "l": "last", "hire": "hire",
    "term": "termination", "postal": "postal",
}


def _tokenize(text: str) -> list[str]:
    raw = re.split(r"[^a-zA-Z0-9]+", text)
    tokens = []
    for tok in raw:
        if not tok:
            continue
        tok = tok.lower()
        # split camelCase (fullName -> full, Name)
        parts = re.findall(r"[a-z0-9]+", re.sub(r"(?<!^)(?=[A-Z])", " ", tok).lower())
        for p in parts:
            tokens.append(_ABBREV.get(p, p))
    return tokens


def _vectorize_corpus(texts: list[str]) -> tuple[np.ndarray, list[str]]:
    tokenized = [_tokenize(t) for t in texts]
    vocab = sorted({tok for toks in tokenized for tok in toks})
    vocab_index = {w: i for i, w in enumerate(vocab)}

    df = Counter()
    for toks in tokenized:
        for tok in set(toks):
            df[tok] += 1

    n_docs = len(texts)
    idf = np.array([np.log((1 + n_docs) / (1 + df[w])) + 1 for w in vocab])

    matrix = np.zeros((n_docs, len(vocab)))
    for i, toks in enumerate(tokenized):
        tf = Counter(toks)
        length = max(len(toks), 1)
        for tok, count in tf.items():
            matrix[i, vocab_index[tok]] = (count / length) * idf[vocab_index[tok]]

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    matrix = matrix / norms
    return matrix, vocab


def cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b.T


def pair_tables_to_collections(
    source_tables: dict[str, TableDef], dest_tables: dict[str, TableDef]
) -> dict[str, str]:
    """Table-level pairing using entity-name similarity (no LLM).

    Only the table/collection *name* is compared (e.g. "emp_master" vs
    "employees", "dept_info" vs "departments") rather than the full bag of
    field text -- a large collection like `employees` embeds nested
    sub-documents (department.*, location.*) whose vocabulary would
    otherwise leak into every other table's similarity score and produce
    false positives. Assignment is one-to-one (greedy, highest score
    first) so two source tables can never collapse onto the same
    destination collection.
    """
    src_names = list(source_tables.keys())
    dst_names = list(dest_tables.keys())
    src_docs = [name for name in src_names]
    dst_docs = [name for name in dst_names]
    all_docs = src_docs + dst_docs
    matrix, _ = _vectorize_corpus(all_docs)
    src_mat, dst_mat = matrix[: len(src_docs)], matrix[len(src_docs):]
    sims = cosine_sim_matrix(src_mat, dst_mat)

    # Greedy one-to-one assignment over all (src, dst) pairs sorted by score.
    pairs = [
        (sims[i, j], i, j)
        for i in range(len(src_names))
        for j in range(len(dst_names))
    ]
    pairs.sort(key=lambda x: -x[0])

    pairing: dict[str, str] = {}
    used_dst: set[int] = set()
    used_src: set[int] = set()
    for score, i, j in pairs:
        if i in used_src or j in used_dst:
            continue
        pairing[src_names[i]] = dst_names[j]
        used_src.add(i)
        used_dst.add(j)
        if len(pairing) == len(src_names):
            break
    return pairing


def shortlist_candidates(
    source_table: TableDef, dest_table: TableDef, top_k: int = 5
) -> dict[str, list[tuple[str, float]]]:
    """For every source field, return the top-k (dest_field, score) pairs
    within the single, already-paired destination collection."""
    src_texts = [f.as_text() for f in source_table.fields]
    dst_texts = [f.as_text() for f in dest_table.fields]
    all_docs = src_texts + dst_texts
    matrix, _ = _vectorize_corpus(all_docs)
    src_mat, dst_mat = matrix[: len(src_texts)], matrix[len(src_texts):]
    sims = cosine_sim_matrix(src_mat, dst_mat)

    result = {}
    dst_names = dest_table.field_names()
    for i, f in enumerate(source_table.fields):
        order = np.argsort(-sims[i])[:top_k]
        result[f.name] = [(dst_names[j], float(sims[i, j])) for j in order]
    return result
