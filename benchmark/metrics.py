"""
NDCG, MRR, RBP and the evaluation of one split, with the same conventions as the ILMART benchmark.

`ranking_gam.evaluate` is not used here: it scores a query without relevant documents 0 and breaks ties at random,
while ILMART scores it 1. `ndcg` is a copy of `ilmart.metrics.NDCG` (gain 2^label - 1).
"""
from __future__ import annotations

import numpy as np

from ranking_gam import RankingDataset


def _queries(data: RankingDataset, y_pred: np.ndarray):
    """(labels, scores) of each query, rows in file order."""
    for start, end in zip(data.bounds[:-1], data.bounds[1:]):
        rows = data.order[start:end]
        yield data.y[rows], y_pred[rows]


def _dcg(y: np.ndarray, y_pred: np.ndarray, cutoff: int | None) -> float:
    order = np.argsort(y_pred)[::-1][:cutoff]
    gain = np.exp2(y[order]) - 1.0
    return (gain / np.log2(np.arange(2, order.size + 2))).sum()


def ndcg(data: RankingDataset, y_pred: np.ndarray, cutoff: int | None = None) -> float:
    """Mean NDCG@cutoff; a query without relevant documents counts as 1."""
    values = []
    for y, scores in _queries(data, y_pred):
        ideal = np.float32(_dcg(y, y, cutoff))  # single precision, as in ILMART
        values.append(1.0 if ideal == 0 else _dcg(y, scores, cutoff) / ideal)
    return float(np.nanmean(np.array(values, dtype=np.float32)))


def _ranked_labels(data: RankingDataset, y_pred: np.ndarray):
    for y, scores in _queries(data, y_pred):
        yield y[np.argsort(scores)[::-1]]


def mrr(data: RankingDataset, y_pred: np.ndarray) -> float:
    """Mean reciprocal rank of the first document with label > 0 (0 for a query without relevant documents)."""
    values = []
    for labels in _ranked_labels(data, y_pred):
        hits = np.flatnonzero(labels > 0)
        values.append(1.0 / (hits[0] + 1) if hits.size else 0.0)
    return float(np.mean(values))


def rbp(data: RankingDataset, y_pred: np.ndarray, p: float = 0.8, k: int = 10, max_label: float = 1.0) -> float:
    """Rank-biased precision at k, (1-p) * sum_j p^(j-1) * label_j / max_label, averaged over the queries."""
    weights = (1 - p) * p ** np.arange(k)
    values = []
    for labels in _ranked_labels(data, y_pred):
        top = labels[:k] / max_label
        values.append(float(top @ weights[:top.size]))
    return float(np.mean(values))


def evaluate_split(data: RankingDataset, y_pred: np.ndarray, max_label: float) -> dict[str, float]:
    """NDCG@5/10/15, MRR and RBP@10 (p=0.8) of the predictions on a split."""
    out = {f"ndcg{c}": ndcg(data, y_pred, c) for c in (5, 10, 15)}
    out["mrr"] = mrr(data, y_pred)
    out["rbp10"] = rbp(data, y_pred, p=0.8, k=10, max_label=max_label)
    return out
