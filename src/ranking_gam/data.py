"""Query-grouped ranking datasets, loaders and the collate function."""
from collections.abc import Sequence

import numpy as np
import torch
from sklearn.datasets import load_svmlight_file


def _to_float32(values, name: str) -> np.ndarray:
    # float64 values beyond the float32 range overflow to inf; that is caught below, so the warning is silenced
    with np.errstate(over="ignore"):
        values = np.asarray(values, dtype=np.float32)
    bad = ~np.isfinite(values)
    if bad.any():
        column = int(np.argmax(bad.any(axis=0)))
        raise ValueError(f"{name} contain NaN or infinity in column {column} (0-based)")
    return values


class RankingDataset(torch.utils.data.Dataset):
    """One item per query, in order of first appearance; rows of a query keep their input order.

    X: [n_rows, D] features, y: [n_rows] labels, qid: [n_rows] query ids (ints or strings),
    context: optional [n_rows, K] context features.
    """

    def __init__(self, X, y, qid, context=None):
        X = _to_float32(X, "features")
        y = np.asarray(y, dtype=np.float32)
        qid = np.asarray(qid)
        if context is not None:
            context = _to_float32(context, "context features")
        if len(X) != len(y) or len(X) != len(qid) or (context is not None and len(context) != len(X)):
            raise ValueError("X, y, qid and context must have the same number of rows")

        # rank each query by its first row, then a stable sort groups the rows in that order
        _, first, inverse = np.unique(qid, return_index=True, return_inverse=True)
        by_appearance = np.argsort(first)
        rank = np.empty_like(by_appearance)
        rank[by_appearance] = np.arange(len(by_appearance))
        codes = rank[inverse.ravel()]
        counts = np.bincount(codes)

        self.X = X
        self.y = y
        self.context = context
        self.order = np.argsort(codes, kind="stable")  # row positions grouped by query
        self.bounds = np.concatenate(([0], np.cumsum(counts)))
        self.num_features = X.shape[1]
        self.num_context_features = 0 if context is None else context.shape[1]
        self.num_rows = len(y)

    def __len__(self) -> int:
        return len(self.bounds) - 1

    def __getitem__(self, index: int) -> dict:
        rows = self.order[self.bounds[index] : self.bounds[index + 1]]
        return {
            "x": torch.from_numpy(self.X[rows]),
            "labels": torch.from_numpy(self.y[rows]),
            "rows": torch.from_numpy(rows),
            "context": None if self.context is None else torch.from_numpy(self.context[rows]),
        }


def from_libsvm(path, n_features: int | None = None, zero_based: bool = False) -> RankingDataset:
    """Load a LibSVM file with qid fields as a dense float32 dataset; absent features are 0."""
    X, y, qid = load_svmlight_file(path, n_features=n_features, dtype=np.float32, zero_based=zero_based, query_id=True)
    return RankingDataset(X.toarray(), y, qid)


def from_pandas(df, label: str, qid: str, features: Sequence[str], context: Sequence[str] = ()) -> RankingDataset:
    """Build a dataset from DataFrame columns."""
    with np.errstate(over="ignore"):  # same float32 overflow handling as RankingDataset
        X = df[list(features)].to_numpy(dtype=np.float32)
    ctx = df[list(context)].to_numpy(dtype=np.float32) if context else None
    return RankingDataset(X, df[label].to_numpy(), df[qid].to_numpy(), ctx)


def collate(batch: list[dict], list_size: int | None = None, rng: np.random.Generator | None = None) -> dict:
    """Pad queries to a common length; lists longer than list_size keep a random sample of list_size rows.

    Padding: features 0, labels -1, rows -1, mask False. rng is needed only when a list is longer than list_size.
    """
    B = len(batch)
    L = max(len(item["labels"]) for item in batch) if list_size is None else list_size
    x = torch.zeros(B, L, batch[0]["x"].shape[1])
    labels = torch.full((B, L), -1.0)
    rows = torch.full((B, L), -1, dtype=torch.int64)
    mask = torch.zeros(B, L, dtype=torch.bool)
    context = None
    if batch[0]["context"] is not None:
        context = torch.zeros(B, L, batch[0]["context"].shape[1])

    for b, item in enumerate(batch):
        n = len(item["labels"])
        if n > L:
            if rng is None:
                raise ValueError("rng is required to subsample lists longer than list_size")
            keep = torch.from_numpy(np.sort(rng.choice(n, size=L, replace=False)))
        else:
            keep = torch.arange(n)
        m = len(keep)
        x[b, :m] = item["x"][keep]
        labels[b, :m] = item["labels"][keep]
        rows[b, :m] = item["rows"][keep]
        mask[b, :m] = True
        if context is not None:
            context[b, :m] = item["context"][keep]

    return {"x": x, "labels": labels, "mask": mask, "rows": rows, "context": context}
