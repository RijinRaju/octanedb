"""
Keyword (BM25) index and rank-fusion helpers for hybrid search.

The BM25 index is maintained incrementally as documents are added, updated or
deleted, so keyword and hybrid search never need a rebuild.
"""

import math
import re
from collections import Counter, defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

_TOKEN_RE = re.compile(r"[\w][\w'-]*", re.UNICODE)

ENGLISH_STOPWORDS = frozenset(
    """a an and are as at be but by for from has have he her his i if in into is it its
    me my of on or our she so that the their them then there these they this to was we
    were what when where which who will with you your""".split()
)


def tokenize(text: str, stopwords: Optional[Iterable[str]] = ENGLISH_STOPWORDS) -> List[str]:
    """Lower-case word tokenizer that drops stopwords."""
    if not text:
        return []
    tokens = [t.strip("'-") for t in _TOKEN_RE.findall(text.lower())]
    stop = stopwords or ()
    return [t for t in tokens if t and t not in stop]


class BM25Index:
    """
    Incremental Okapi BM25 index over integer labels.

    Args:
        k1: Term-frequency saturation (default 1.5).
        b: Length normalisation (default 0.75).
        tokenizer: Callable turning text into tokens.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75,
                 tokenizer: Optional[Callable[[str], List[str]]] = None):
        self.k1 = float(k1)
        self.b = float(b)
        self.tokenizer = tokenizer or tokenize
        self._postings: Dict[str, Dict[int, int]] = defaultdict(dict)
        self._doc_len: Dict[int, int] = {}
        self._doc_terms: Dict[int, List[str]] = {}
        self._total_len = 0

    def __len__(self) -> int:
        return len(self._doc_len)

    def __contains__(self, label: int) -> bool:
        return label in self._doc_len

    def add(self, label: int, text: Optional[str]) -> None:
        """Index (or re-index) ``text`` under ``label``."""
        if label in self._doc_len:
            self.remove(label)
        if not text:
            return
        counts = Counter(self.tokenizer(text))
        length = sum(counts.values())
        self._doc_len[label] = length
        self._doc_terms[label] = list(counts)
        self._total_len += length
        for term, tf in counts.items():
            self._postings[term][label] = tf

    def remove(self, label: int) -> None:
        length = self._doc_len.pop(label, None)
        if length is None:
            return
        self._total_len -= length
        for term in self._doc_terms.pop(label, ()):
            posting = self._postings.get(term)
            if posting is not None:
                posting.pop(label, None)
                if not posting:
                    del self._postings[term]

    def remap(self, mapping: Dict[int, int]) -> None:
        """Renumber labels after compaction (labels missing from mapping are dropped)."""
        new_postings: Dict[str, Dict[int, int]] = defaultdict(dict)
        for term, posting in self._postings.items():
            for label, tf in posting.items():
                if label in mapping:
                    new_postings[term][mapping[label]] = tf
        self._postings = new_postings
        self._doc_len = {mapping[label]: n for label, n in self._doc_len.items() if label in mapping}
        self._doc_terms = {mapping[label]: t for label, t in self._doc_terms.items() if label in mapping}
        self._total_len = sum(self._doc_len.values())

    def scores(self, query: str, eligible: Optional[np.ndarray] = None) -> Dict[int, float]:
        """BM25 score for every document matching at least one query term."""
        terms = self.tokenizer(query)
        n_docs = len(self._doc_len)
        if not terms or n_docs == 0:
            return {}
        avg_len = self._total_len / n_docs if n_docs else 0.0
        scores: Dict[int, float] = defaultdict(float)
        for term, qtf in Counter(terms).items():
            posting = self._postings.get(term)
            if not posting:
                continue
            df = len(posting)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for label, tf in posting.items():
                if eligible is not None and (label >= len(eligible) or not eligible[label]):
                    continue
                norm = self.k1 * (1.0 - self.b + self.b * self._doc_len[label] / (avg_len or 1.0))
                scores[label] += qtf * idf * (tf * (self.k1 + 1.0)) / (tf + norm)
        return scores

    def search(self, query: str, k: int,
               eligible: Optional[np.ndarray] = None) -> List[Tuple[int, float]]:
        """Top-``k`` (label, score) pairs, highest score first."""
        scores = self.scores(query, eligible)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:k]


def reciprocal_rank_fusion(ranked_lists: Sequence[Sequence[int]],
                           weights: Optional[Sequence[float]] = None,
                           k: int = 60) -> List[Tuple[int, float]]:
    """
    Fuse several ranked label lists with weighted Reciprocal Rank Fusion.

    ``score(d) = sum_i weight_i / (k + rank_i(d))`` with 1-based ranks.
    Returns (label, score) pairs, best first.
    """
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    fused: Dict[int, float] = defaultdict(float)
    for ranking, weight in zip(ranked_lists, weights):
        for rank, label in enumerate(ranking, start=1):
            fused[label] += weight / (k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))
