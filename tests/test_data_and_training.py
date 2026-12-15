"""Tests of the datasets, loaders and collate function."""
import inspect
import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from ranking_gam.data import RankingDataset, collate, from_libsvm, from_pandas
from ranking_gam.losses import LOSSES
from ranking_gam.metrics import average_precision, mrr, ndcg
from ranking_gam.models.gam import RankingGAM
import ranking_gam.train as train_module
from ranking_gam.train import evaluate, fit, make_optimizer, predict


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


# ---- training and prediction
def make_data(n_queries, seed, n_features=6):
    """Queries of 5 to 30 documents; label driven by x0 and x1 ** 2 with noise, binned to 0..4."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(5, 31, n_queries)
    X = rng.normal(size=(sizes.sum(), n_features))
    z = X[:, 0] + X[:, 1] ** 2 + 0.3 * rng.normal(size=len(X))
    y = np.digitize(z, np.quantile(z, [0.4, 0.65, 0.85, 0.95]))
    return RankingDataset(X, y, np.repeat(np.arange(n_queries), sizes))


def query_ids(ds):
    """Query index of every input row."""
    qid = np.empty(ds.num_rows, dtype=int)
    qid[ds.order] = np.repeat(np.arange(len(ds)), np.diff(ds.bounds))
    return qid


@pytest.fixture(scope="module")
def data():
    return make_data(200, 0), make_data(50, 1)


def gam(**kw):
    return RankingGAM(6, seed=0, **{"dropout": 0.0, **kw})


def valid_ndcg(model, ds):
    return evaluate(ds, predict(model, ds), k=5).mean()


def test_fit_default_arguments():
    defaults = {k: p.default for k, p in inspect.signature(fit).parameters.items()}
    expected = dict(loss="approx_ndcg", lr=0.05, batch_size=32, list_size=100, max_steps=15000, eval_every=500,
                    patience=10, eval_k=5)
    assert {k: defaults[k] for k in expected} == expected


@pytest.mark.parametrize("loss", LOSSES)
def test_fit_step_matches_manual_step(data, loss):
    # the pieces used here are checked against v0.3.1 in test_equivalence_tf.py; lists have 5 to 30 documents
    train, valid = data
    model, manual = gam(), gam().train()
    history = fit(model, train, valid, loss=loss, lr=0.03, batch_size=16, list_size=40, max_steps=1, seed=3,
                  device="cpu")
    ids = np.random.default_rng(3).permutation(len(train))[:16]
    batch = collate([train[i] for i in ids], list_size=40)
    optimizer = make_optimizer(manual, 0.03)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)  # list_mle shuffles tied labels
        value = LOSSES[loss](manual(batch["x"], None, batch["mask"]), batch["labels"], batch["mask"])
    value.backward()
    optimizer.step()
    assert history[0]["loss"] == value.item()
    for (name, a), b in zip(model.state_dict().items(), manual.state_dict().values()):
        assert torch.equal(a, b), name


def test_fit_learns(data):
    train, valid = data
    model = gam(batch_norm_momentum=0.9)
    before = valid_ndcg(model, valid)
    fit(model, train, valid, max_steps=300, eval_every=100)
    after = valid_ndcg(model, valid)
    print(f"valid NDCG@5 before {before:.4f} after {after:.4f}")
    assert after > before + 0.1


def test_fit_is_reproducible(data):
    train, valid = data
    out = []
    for _ in range(2):
        model = gam(dropout=0.5)
        fit(model, train, valid, max_steps=40, eval_every=20)
        out.append(predict(model, valid))
    assert np.array_equal(*out)


def test_fit_list_mle_is_reproducible(data):
    # the labels are tied, so the loss draws random numbers: they must come from the seed of fit alone
    train, valid = data
    out = []
    for global_seed in (1, 2):
        torch.manual_seed(global_seed)
        model = gam()
        history = fit(model, train, valid, loss="list_mle", max_steps=10, eval_every=5)
        out.append((history, model.state_dict()))
    (history_a, a), (history_b, b) = out
    assert history_a == history_b
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_fit_restores_best_weights(data):
    train, valid = data
    model = gam(batch_norm_momentum=0.9)
    history = fit(model, train, valid, max_steps=300, eval_every=50)
    assert set(history[0]) == {"step", "loss", "valid_ndcg"}
    assert abs(valid_ndcg(model, valid) - max(h["valid_ndcg"] for h in history)) < 1e-6
    assert not model.training


def test_fit_leaves_global_random_state(data):
    train, valid = data
    torch.manual_seed(5)
    np.random.seed(5)
    t, n = torch.get_rng_state(), np.random.get_state()[1].copy()
    fit(gam(dropout=0.5), train, valid, max_steps=20, eval_every=10)
    assert torch.equal(torch.get_rng_state(), t)
    assert np.array_equal(np.random.get_state()[1], n)


def test_fit_stops_early(data):
    train, valid = data
    history = fit(gam(use_batch_norm=False), train, valid, lr=0.0, patience=2, eval_every=10, max_steps=1000)
    assert history[-1]["step"] == 30


def test_fit_evaluates_short_runs(data):
    train, valid = data
    history = fit(gam(), train, valid, max_steps=7, eval_every=500)
    assert [h["step"] for h in history] == [7]


def test_fit_validates_arguments(data):
    train, valid = data
    with pytest.raises(ValueError, match="approx_ndcg"):
        fit(gam(), train, valid, loss="nope")
    with pytest.raises(ValueError, match="expected 6.*got 5"):
        fit(gam(), make_data(5, 0, n_features=5), valid)
    with pytest.raises(ValueError, match="expected 6.*got 5"):
        fit(gam(), train, make_data(5, 0, n_features=5))
    with pytest.raises(ValueError, match="context.*expected 1.*got 0"):
        fit(RankingGAM(6, 1, context_hidden_dims=(4,), seed=0), train, valid)


def test_fit_diverged_training_raises(data):
    train, valid = data
    with pytest.raises(ValueError, match="NaN or infinity"):
        fit(gam(), train, valid, loss="mean_squared", lr=1e30, max_steps=50, eval_every=10)


def test_evaluate_constant_scores():
    n = 2000
    # interleaved queries: row r belongs to query r % n and has label 4 - r // n
    ds = RankingDataset(np.zeros((5 * n, 1)), np.repeat([4, 3, 2, 1, 0], n), np.tile(np.arange(n), 5))
    values = evaluate(ds, np.zeros(5 * n), k=1)
    assert values.shape == (n,) and 0.3 < values.mean() < 0.4


def test_evaluate_matches_metric_per_query(data):
    _, valid = data
    scores = np.random.default_rng(0).normal(size=valid.num_rows)  # float64, untied
    values = evaluate(valid, scores, k=5)
    for q in (0, 7, len(valid) - 1):
        item = valid[q]
        expected = ndcg(item["x"][:, 0].new_tensor(scores[item["rows"].numpy()])[None], item["labels"][None], k=5)
        assert values[q] == pytest.approx(expected.item(), abs=1e-6)


def test_evaluate_keeps_float64_scores():
    # scores differing by 1e-12 are distinct in float64 (a perfect ranking) but tied after rounding to float32
    ds = RankingDataset(np.zeros((3, 1)), np.array([2, 1, 0]), np.zeros(3, dtype=int))
    assert evaluate(ds, [1 + 2e-12, 1 + 1e-12, 1.0], k=3)[0] == pytest.approx(1.0)
    assert evaluate(ds, np.array([1 + 2e-12, 1 + 1e-12, 1.0]), k=3)[0] == pytest.approx(1.0)


def test_evaluate_rejects_wrong_length(data):
    _, valid = data
    with pytest.raises(ValueError, match="scores"):
        evaluate(valid, np.zeros(valid.num_rows - 1))


def test_predict_row_order(data):
    _, valid = data
    perm = np.random.default_rng(0).permutation(valid.num_rows)
    shuffled = RankingDataset(valid.X[perm], valid.y[perm], query_ids(valid)[perm])
    model = gam(batch_norm_momentum=0.9).eval()
    assert np.allclose(predict(model, shuffled), predict(model, valid)[perm], atol=1e-5)
    assert np.allclose(predict(model, valid, batch_size=7), predict(model, valid, batch_size=1000), atol=1e-5)


def test_predict_scores_long_lists():
    ds = RankingDataset(np.random.default_rng(0).normal(size=(250, 6)), np.zeros(250), np.zeros(250, dtype=int))
    scores = predict(gam(), ds)
    assert scores.shape == (250,) and scores.dtype == np.float32
    assert np.isfinite(scores).all() and scores.std() > 0


def test_predict_leaves_model_untouched(data):
    _, valid = data
    model = gam(dropout=0.5).train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    assert np.array_equal(predict(model, valid), predict(model, valid))
    assert model.training
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())


def test_predict_wrong_width(data):
    with pytest.raises(ValueError, match="expected 6.*got 5"):
        predict(gam(), make_data(5, 0, n_features=5))


def test_constant_column_and_single_document_queries():
    ds = make_data(40, 3)
    X = ds.X.copy()
    X[:, 3] = 1.0
    n = 20
    X = np.vstack([X, np.random.default_rng(0).normal(size=(n, 6)).astype(np.float32)])
    y = np.concatenate([ds.y, np.ones(n)])
    qid = np.concatenate([query_ids(ds), 1000 + np.arange(n)])
    ds = RankingDataset(X, y, qid)
    model = gam()
    history = fit(model, ds, ds, max_steps=30, eval_every=10)
    assert all(np.isfinite(h["loss"]) for h in history)
    assert all(torch.isfinite(p).all() for p in model.parameters())


# ---- review round 1
def test_evaluate_does_not_pad_features(data, monkeypatch):
    # collate builds the padded feature tensor; evaluate must not need it
    import ranking_gam.train as train_module

    def forbidden(*args, **kwargs):
        raise AssertionError("evaluate must not call collate")

    monkeypatch.setattr(train_module, "collate", forbidden)
    _, valid = data
    assert evaluate(valid, np.arange(valid.num_rows, dtype=np.float32), k=5).shape == (len(valid),)


@pytest.mark.parametrize("name", ["batch_size", "list_size", "max_steps", "eval_every", "patience", "eval_k"])
@pytest.mark.parametrize("bad", [0, -1])
def test_fit_rejects_invalid_integers(data, name, bad):
    train, valid = data
    model = gam()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(ValueError, match=f"{name}.*{bad}"):
        fit(model, train, valid, **{name: bad})
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())


@pytest.mark.parametrize("bad", [0, -1])
def test_predict_rejects_invalid_batch_size(data, bad):
    with pytest.raises(ValueError, match=f"batch_size.*{bad}"):
        predict(gam(), data[1], batch_size=bad)


def test_fit_restores_batch_norm_buffers(data):
    # the best evaluation is not the last one, so the final model must equal a run stopped at the best step
    train, valid = data
    kw = dict(eval_every=10, lr=1.0, seed=3)
    model = gam(batch_norm_momentum=0.9)
    history = fit(model, train, valid, max_steps=60, **kw)
    best = max(history, key=lambda h: h["valid_ndcg"])["step"]
    assert best < 60
    reference = gam(batch_norm_momentum=0.9)
    fit(reference, train, valid, max_steps=best, **kw)
    for (name, a), b in zip(model.state_dict().items(), reference.state_dict().values()):
        assert torch.equal(a, b), name
    assert model.item_tower.norms[0].mean.abs().sum() > 0


def test_fit_subsamples_long_lists(data):
    train, valid = data
    assert np.diff(train.bounds).max() > 10
    seen = []
    model = gam()
    model.register_forward_pre_hook(lambda m, args: seen.append((args[0].shape[1], args[2].sum(1))) if m.training else None)
    fit(model, train, valid, list_size=10, max_steps=5, eval_every=5)
    assert len(seen) == 5 and all(L == 10 for L, _ in seen)
    assert any((n == 10).any() for _, n in seen)  # lists of more than 10 documents were cut to 10


def test_empty_dataset_is_rejected():
    with pytest.raises(ValueError, match="X.*0 rows"):
        RankingDataset(np.zeros((0, 3)), np.zeros(0), np.zeros(0))


@pytest.mark.parametrize("make", [np.asarray, pd.Index, list])
def test_from_pandas_context_as_index_or_array(make):
    df = pd.DataFrame({"a": [1.0, 2.0], "c": [3.0, 4.0], "y": [1, 0], "q": [1, 1]})
    assert from_pandas(df, "y", "q", ["a"], make(["c"])).num_context_features == 1


@pytest.mark.parametrize("bad", [0, -1])
@pytest.mark.parametrize("metric", [ndcg, mrr, average_precision])
def test_metric_rejects_invalid_k(metric, bad):
    with pytest.raises(ValueError, match=f"k.*{bad}"):
        metric(torch.zeros(1, 3), torch.ones(1, 3), k=bad)


def test_evaluate_accepts_reversed_and_series_scores(data):
    valid = data[1]
    scores = np.random.default_rng(0).random(valid.num_rows).astype(np.float32)
    expected = evaluate(valid, scores, k=5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.array_equal(evaluate(valid, scores[::-1][::-1], k=5), expected)
        assert np.array_equal(evaluate(valid, pd.Series(scores), k=5), expected)
        reversed_scores = scores[::-1].copy()
        assert np.array_equal(evaluate(valid, reversed_scores[::-1], k=5), expected)  # negative stride
        assert np.array_equal(evaluate(valid, pd.Series(reversed_scores)[::-1], k=5), expected)


@pytest.mark.parametrize("target", ["evaluate", "predict"])
def test_fit_interrupted_restores_best_weights_and_eval_mode(data, monkeypatch, target):
    train, valid = data
    real, calls = getattr(train_module, target), []

    def interrupting(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:  # after at least one improvement
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(train_module, target, interrupting)
    model = gam(batch_norm_momentum=0.9)
    with pytest.raises(KeyboardInterrupt):
        fit(model, train, valid, max_steps=300, eval_every=20, patience=100)
    monkeypatch.undo()
    assert not model.training
    # the first two evaluations ran; the restored model is the better of the two
    reference = gam(batch_norm_momentum=0.9)
    history = fit(reference, train, valid, max_steps=40, eval_every=20, patience=100)
    best = max(history, key=lambda h: h["valid_ndcg"])["step"]
    expected = gam(batch_norm_momentum=0.9)
    fit(expected, train, valid, max_steps=best, eval_every=20, patience=100)
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), expected.state_dict().values()))


def test_fit_accepts_eval_k_none(data):
    train, valid = data
    model = gam()
    history = fit(model, train, valid, max_steps=40, eval_every=20, eval_k=None, patience=100)
    best = max(h["valid_ndcg"] for h in history)
    assert abs(evaluate(valid, predict(model, valid), k=None).mean() - best) < 1e-6
    assert best != max(h["valid_ndcg"] for h in fit(gam(), train, valid, max_steps=40, eval_every=20, patience=100))
