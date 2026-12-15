"""Tests of the datasets, loaders and collate function."""
import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from ranking_gam.data import RankingDataset, collate, from_libsvm, from_pandas


def test_interleaved_queries():
    # qid [7, 3, 7]: two queries in order of first appearance, rows of query 7 are 0 and 2
    X = np.array([[0.0], [1.0], [2.0]])
    ds = RankingDataset(X, np.array([0, 1, 2]), np.array([7, 3, 7]))
    assert len(ds) == 2
    assert ds[0]["rows"].tolist() == [0, 2]
    assert ds[0]["x"].tolist() == [[0.0], [2.0]]
    assert ds[1]["rows"].tolist() == [1]


def test_collate_padding():
    X = np.arange(6, dtype=np.float64).reshape(3, 2)
    ds = RankingDataset(X, np.array([1, 0, 2]), np.array(["a", "a", "b"]))
    out = collate([ds[0], ds[1]], list_size=4)
    assert out["x"].shape == (2, 4, 2)
    assert out["labels"].tolist() == [[1.0, 0.0, -1.0, -1.0], [2.0, -1.0, -1.0, -1.0]]
    assert out["rows"].tolist() == [[0, 1, -1, -1], [2, -1, -1, -1]]
    assert out["mask"].tolist() == [[True, True, False, False], [True, False, False, False]]
    assert torch.equal(out["x"][0, 2:], torch.zeros(2, 2))
    assert torch.equal(out["x"][1, 1:], torch.zeros(3, 2))
    assert out["context"] is None


def test_collate_subsamples_long_lists():
    # 10 documents, list_size=4: 4 distinct rows; x, labels and context follow the same rows
    X = np.arange(20, dtype=np.float32).reshape(10, 2)
    context = X[:, :1] * 10
    ds = RankingDataset(X, np.arange(10), np.zeros(10, dtype=int), context=context)
    first = collate([ds[0]], list_size=4, rng=np.random.default_rng(3))
    again = collate([ds[0]], list_size=4, rng=np.random.default_rng(3))
    rows = first["rows"][0]
    assert len(set(rows.tolist())) == 4
    assert torch.equal(rows, again["rows"][0])
    assert torch.equal(first["x"][0], torch.from_numpy(X[rows.numpy()]))
    assert torch.equal(first["labels"][0], rows.float())
    assert torch.equal(first["context"][0], torch.from_numpy(context[rows.numpy()]))
    assert first["mask"].all()
    with pytest.raises(ValueError, match="rng"):
        collate([ds[0]], list_size=4)


def test_from_libsvm(tmp_path):
    path = tmp_path / "train.txt"
    path.write_text("2 qid:1 1:0.5 3:1.5\n0 qid:1 2:1.0\n")
    ds = from_libsvm(path, n_features=4)
    assert ds.num_features == 4
    assert ds[0]["x"].tolist() == [[0.5, 0.0, 1.5, 0.0], [0.0, 1.0, 0.0, 0.0]]
    assert ds[0]["labels"].tolist() == [2.0, 0.0]


def test_from_libsvm_rejects_index_zero_by_default(tmp_path):
    path = tmp_path / "zero.txt"
    path.write_text("1 qid:1 0:5\n")
    with pytest.raises(ValueError):
        from_libsvm(path)
    ds = from_libsvm(path, zero_based=True)
    assert ds.num_features == 1
    assert ds[0]["x"].tolist() == [[5.0]]


def test_from_pandas_matches_arrays():
    df = pd.DataFrame(
        {
            "qid": [7, 3, 7],
            "y": [0, 1, 2],
            "f1": [0.5, 1.5, 2.5],
            "f2": [1.0, 2.0, 3.0],
            "c1": [9.0, 8.0, 7.0],
        }
    )
    from_df = from_pandas(df, label="y", qid="qid", features=["f1", "f2"], context=["c1"])
    X = np.column_stack([df["f1"], df["f2"]])
    from_arrays = RankingDataset(X, df["y"].to_numpy(), df["qid"].to_numpy(), df[["c1"]].to_numpy())
    assert len(from_df) == len(from_arrays) == 2
    assert from_df.num_features == 2 and from_df.num_context_features == 1 and from_df.num_rows == 3
    for i in range(len(from_df)):
        for key in ("x", "labels", "rows", "context"):
            assert torch.equal(from_df[i][key], from_arrays[i][key])


def test_rejects_nonfinite_features():
    # 1.7976931348623157e308 is finite in float64 but overflows float32: no overflow warning, error at column 1
    X = np.array([[0.0, 1.7976931348623157e308, 0.0, 0.0], [0.0, 1.0, 0.0, np.nan]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="column 1"):
            RankingDataset(X, np.array([1, 0]), np.array([1, 1]))
    X = np.array([[0.0, 1.0, 0.0], [0.0, np.nan, 0.0]])
    with pytest.raises(ValueError, match="column 1"):
        RankingDataset(X, np.array([1, 0]), np.array([1, 1]))


def test_rejects_nonfinite_context():
    context = np.array([[1.0, np.inf], [0.0, 2.0]])
    with pytest.raises(ValueError, match="context.*column 1"):
        RankingDataset(np.zeros((2, 1)), np.array([1, 0]), np.array([1, 1]), context=context)


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        RankingDataset(np.zeros((3, 1)), np.array([1, 0]), np.array([1, 1, 1]))
