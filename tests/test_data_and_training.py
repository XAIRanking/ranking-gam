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
    # non-default index: rows are positions, not index labels
    df = pd.DataFrame(
        {
            "qid": [7, 3, 7],
            "y": [0, 1, 2],
            "f1": [0.5, 1.5, 2.5],
            "f2": [1.0, 2.0, 3.0],
            "c1": [9.0, 8.0, 7.0],
        },
        index=[10, 11, 12],
    )
    ds = from_pandas(df, label="y", qid="qid", features=["f1", "f2"], context=["c1"])
    assert len(ds) == 2
    assert ds.num_features == 2 and ds.num_context_features == 1 and ds.num_rows == 3
    first, second = ds[0], ds[1]  # query 7 first, then query 3
    assert first["rows"].tolist() == [0, 2]
    assert first["x"].tolist() == [[0.5, 1.0], [2.5, 3.0]]
    assert first["labels"].tolist() == [0.0, 2.0]
    assert first["context"].tolist() == [[9.0], [7.0]]
    assert second["rows"].tolist() == [1]
    assert second["x"].tolist() == [[1.5, 2.0]]
    assert second["labels"].tolist() == [1.0]
    assert second["context"].tolist() == [[8.0]]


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


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0, 1e40])  # 1e40 overflows float32 to inf
def test_rejects_invalid_labels(bad):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="labels.*row 1"):
            RankingDataset(np.zeros((3, 1)), np.array([0.0, bad, 1.0]), np.array([1, 1, 1]))


def test_rejects_missing_qid():
    with pytest.raises(ValueError, match="qid.*row 1"):
        RankingDataset(np.zeros((2, 1)), np.array([1, 0]), np.array([1.0, np.nan]))
    with pytest.raises(ValueError, match="qid.*row 1"):
        RankingDataset(np.zeros((2, 1)), np.array([1, 0]), np.array([1, None], dtype=object))


def test_rejects_wrong_dimensions():
    y, qid = np.array([1, 0]), np.array([1, 1])
    with pytest.raises(ValueError, match="X must be 2-D, got shape"):
        RankingDataset(np.zeros(2), y, qid)
    with pytest.raises(ValueError, match="context must be 2-D, got shape"):
        RankingDataset(np.zeros((2, 1)), y, qid, context=np.zeros(2))
    with pytest.raises(ValueError, match="y must be 1-D, got shape"):
        RankingDataset(np.zeros((2, 1)), np.zeros((2, 1)), qid)
    with pytest.raises(ValueError, match="qid must be 1-D, got shape"):
        RankingDataset(np.zeros((2, 1)), y, np.zeros((2, 1)))


@pytest.mark.parametrize("bad", ["f", "c"])  # overflow in a feature column, then in a context column
def test_from_pandas_overflow_has_no_warning(bad):
    df = pd.DataFrame({"qid": [1, 1], "y": [0, 1], "f": [0.0, 1.0], "c": [0.0, 1.0]})
    df.loc[1, bad] = 1e300
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError):
            from_pandas(df, label="y", qid="qid", features=["f"], context=["c"])


def test_from_libsvm_without_qid(tmp_path):
    path = tmp_path / "noqid.txt"
    path.write_text("1 1:0.5\n0 1:1.0\n")
    with pytest.raises(ValueError, match="qid"):
        from_libsvm(path)
