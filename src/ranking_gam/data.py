"""Query-grouped ranking datasets, loaders and the collate function."""
from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_svmlight_file


def _float32(values) -> np.ndarray:
    """The only float32 conversion. Values beyond the float32 range become inf, which the checks reject."""
    with np.errstate(over="ignore"):
        return np.asarray(values, dtype=np.float32)


def _require_ndim(array: np.ndarray, name: str, ndim: int) -> None:
    if array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {array.shape}")


def _columns_float32(df: pd.DataFrame, names: Sequence[str]) -> np.ndarray:
    """Columns as one float32 matrix, converted one column at a time to limit temporary memory."""
    out = np.empty((len(df), len(names)), dtype=np.float32)
    for j, name in enumerate(names):
        out[:, j] = _float32(df[name].to_numpy())
    return out


class RankingDataset(torch.utils.data.Dataset):
    """One item per query, in order of first appearance; rows of a query keep their input order.

    X: [n_rows, D] features, y: [n_rows] labels, qid: [n_rows] query ids (ints or strings),
    context: optional [n_rows, K] context features. A float32 X is used without copying, so later changes
    by the caller are visible in the dataset.
    """

    def __init__(self, X, y, qid, context=None):
        X, y, qid = np.asarray(X), np.asarray(y), np.asarray(qid)
        _require_ndim(X, "X", 2)
        _require_ndim(y, "y", 1)
        _require_ndim(qid, "qid", 1)
        if context is not None:
            context = np.asarray(context)
            _require_ndim(context, "context", 2)
        if len(X) == 0:
            raise ValueError("X must have at least one row, got 0 rows")
        if len(X) != len(y) or len(X) != len(qid) or (context is not None and len(context) != len(X)):
            raise ValueError("X, y, qid and context must have the same number of rows")

        X = _float32(X)
        bad = ~np.isfinite(X)
        if bad.any():
            raise ValueError(f"features contain NaN or infinity in column {np.argmax(bad.any(axis=0))} (0-based)")
        if context is not None:
            context = _float32(context)
            bad = ~np.isfinite(context)
            if bad.any():
                column = np.argmax(bad.any(axis=0))
                raise ValueError(f"context features contain NaN or infinity in column {column} (0-based)")
        y = _float32(y)
        bad = ~np.isfinite(y) | (y < 0)
        if bad.any():
            raise ValueError(f"labels must be finite and >= 0; first bad label is at row {np.argmax(bad)} (0-based)")
        missing = pd.isna(qid)
        if missing.any():
            raise ValueError(f"qid has missing values; first at row {np.argmax(missing)} (0-based)")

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
    if len(qid) != len(y):
        raise ValueError("LibSVM file has no qid field on every line; qid is required")
    return RankingDataset(X.toarray(), y, qid)


def from_pandas(df, label: str, qid: str, features: Sequence[str], context: Sequence[str] = ()) -> RankingDataset:
    """Build a dataset from DataFrame columns."""
    X = _columns_float32(df, features)
    ctx = _columns_float32(df, context) if len(context) else None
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
