"""Tests of the interpretability utilities."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from matplotlib.collections import QuadMesh

import ranking_gam.interpretability as interp
from ranking_gam.data import RankingDataset
from ranking_gam.interpretability import (effective_range, get_context_weights, get_feature_contributions, make_grid,
                                          pair_shape_function, permutation_importance, shape_function)
from ranking_gam.models.gam import RankingGAM
from ranking_gam.train import fit
from ranking_gam.visualization import plot_context_weights, plot_pair_heatmap, plot_shape_function

matplotlib.use("Agg")  # before any figure is created; the plot tests must not open windows


def model_with(**kw):
    kw = dict(num_features=4, hidden_dims=(8,), dropout=0.0, seed=0) | kw
    return RankingGAM(**kw).double().eval()


def random_x(B=3, L=5, D=4, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).normal(size=(B, L, D)))


def test_contributions_sum_to_logits():
    model = model_with(num_context_features=1, context_hidden_dims=(4,))
    x, context = random_x(), torch.rand(3, 5, 1, dtype=torch.float64)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 1, 0], [1, 0, 0, 0, 0]], dtype=torch.bool)
    contributions = get_feature_contributions(model, x, context, mask)
    assert contributions.shape == (3, 5, 4)
    assert (contributions[~mask] == 0).all()
    torch.testing.assert_close(contributions.sum(-1), model(x, context, mask), rtol=0, atol=1e-6)
    # NumPy float32 input, no context features: plain sub-scores
    plain = model_with()
    np.testing.assert_allclose(get_feature_contributions(plain, x.float().numpy()).sum(-1).numpy(),
                               plain(x).detach().numpy(), atol=1e-5)


def test_context_weights_sum_to_k():
    model = model_with(num_context_features=2, context_hidden_dims=(4,))
    weights = get_context_weights(model, np.random.default_rng(0).normal(size=(7, 2)).astype(np.float32))
    assert weights.shape == (7, 4) and weights.dtype == torch.float64
    torch.testing.assert_close(weights.sum(-1), torch.full((7,), 2.0, dtype=torch.float64), rtol=0, atol=1e-5)
    with pytest.raises(ValueError, match="no context"):
        get_context_weights(model_with(), np.zeros((1, 2)))


def test_pair_shape_matches_components():
    model = model_with(pairs=((0, 2), (1, 3)), pair_hidden_dims=(6,))
    gi, gj = np.array([-1.0, 0.0, 2.0]), np.array([0.5, 1.5])
    grid = pair_shape_function(model, (1, 3), gi, gj)
    assert grid.shape == (3, 2)
    x = random_x(1, 6, 4)
    x[0, :, 1] = torch.from_numpy(np.repeat(gi, 2))
    x[0, :, 3] = torch.from_numpy(np.tile(gj, 3))
    expected = model.forward_components(x).pair_scores[0, :, 1].reshape(3, 2)  # pairs[1] is (1, 3)
    np.testing.assert_allclose(grid, expected.detach().numpy(), rtol=0, atol=1e-6)
    assert not np.allclose(grid, pair_shape_function(model, (0, 2), gi, gj))


def test_unknown_pair():
    model = model_with(pairs=((0, 2),), pair_hidden_dims=(6,))
    with pytest.raises(ValueError, match="not in the model's pairs"):
        pair_shape_function(model, (0, 1), [0.0], [0.0])
    with pytest.raises(ValueError, match="not in the model's pairs"):
        pair_shape_function(model, (2, 0), [0.0], [0.0])


def test_make_grid():
    np.testing.assert_array_equal(make_grid(np.array([0.0, 10.0, 3.0]), 3, "uniform"), [0.0, 5.0, 10.0])
    np.testing.assert_array_equal(make_grid(np.full(50, 2.5), 10), [2.5])
    grid = make_grid(np.arange(1000.0), 5)
    assert np.all(np.diff(grid) > 0) and grid[0] == 0 and grid[-1] == 999
    with pytest.raises(ValueError, match="kind"):
        make_grid(np.arange(3.0), 3, "other")


def test_shape_function_inputs():
    model = model_with().train()
    grid = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    out = shape_function(model, 2, grid)
    assert out.shape == (3,) and isinstance(out, np.ndarray) and model.training  # mode restored
    model.eval()
    x = torch.zeros(1, 3, 4, dtype=torch.float64)
    x[0, :, 2] = torch.from_numpy(grid).double()
    np.testing.assert_allclose(out, model.forward_components(x).subscores[0, :, 2].detach().numpy(), atol=1e-6)
    np.testing.assert_array_equal(shape_function(model, 2, torch.tensor(grid)), out)
    for bad in (np.array([0.0, np.nan]), np.array([np.inf]), np.zeros((2, 2))):
        with pytest.raises(ValueError, match="finite"):
            shape_function(model, 0, bad)
    for feature in (-1, 4):
        with pytest.raises(ValueError, match="feature"):
            shape_function(model, feature, grid)


def test_effective_range_trims_x_not_scores(monkeypatch):
    X = np.random.default_rng(0).uniform(size=(2000, 2))
    ds = RankingDataset(X, np.zeros(2000), np.arange(2000) // 10)
    monkeypatch.setattr(interp, "shape_function", lambda model, j, grid: ((grid > 0.50) & (grid < 0.52)).astype(float))
    np.testing.assert_array_equal(effective_range(model_with(num_features=2), ds), [1.0, 1.0])
    # a bump outside the central 90% of x is ignored
    monkeypatch.setattr(interp, "shape_function", lambda model, j, grid: (grid > 0.99).astype(float))
    np.testing.assert_array_equal(effective_range(model_with(num_features=2), ds), [0.0, 0.0])


def test_effective_range_constant_feature():
    X = np.column_stack([np.ones(100), np.arange(100.0)])
    ds = RankingDataset(X, np.zeros(100), np.arange(100) // 10)
    out = effective_range(model_with(num_features=2), ds)
    assert out[0] == 0 and out[1] > 0
    with pytest.raises(ValueError, match="features"):
        effective_range(model_with(num_features=3), ds)


def signal_data(n_queries, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_queries * 10, 4))
    return RankingDataset(X, np.digitize(X[:, 0], [-0.5, 0.5, 1.2]), np.repeat(np.arange(n_queries), 10))


def test_permutation_importance_finds_the_signal():
    train, valid = signal_data(150, 0), signal_data(150, 1)
    model = RankingGAM(4, hidden_dims=(8,), dropout=0.0, seed=0)
    fit(model, train, valid, loss="softmax", lr=0.1, max_steps=300, eval_every=100, seed=0)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    state, X = np.random.get_state(), valid.X.copy()
    torch_state = torch.get_rng_state()
    drops = permutation_importance(model, valid, k=5, seed=3)
    assert drops.shape == (4,) and drops.argmax() == 0 and drops[0] > 0.2
    assert np.abs(drops[1:]).max() < 0.05
    np.testing.assert_array_equal(drops, permutation_importance(model, valid, k=5, seed=3))
    assert not np.array_equal(drops, permutation_importance(model, valid, k=5, seed=4))
    np.testing.assert_array_equal(valid.X, X)  # dataset unchanged
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert torch.equal(torch_state, torch.get_rng_state())
    assert all(np.array_equal(a, b) for a, b in zip(state, np.random.get_state()))


def test_permutation_importance_keeps_dataset_on_error(monkeypatch):
    ds = signal_data(20, 0)
    X, calls = ds.X.copy(), []

    def failing_predict(model, dataset):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("boom")
        return np.zeros(dataset.num_rows, dtype=np.float32)

    monkeypatch.setattr(interp, "predict", failing_predict)
    with pytest.raises(RuntimeError, match="boom"):
        permutation_importance(model_with(), ds)
    np.testing.assert_array_equal(ds.X, X)


def test_permutation_importance_shuffles_one_column_within_queries(monkeypatch):
    ds = signal_data(20, 0)
    seen = []
    monkeypatch.setattr(interp, "predict", lambda model, dataset: seen.append(dataset.X.copy()) or np.zeros(dataset.num_rows, np.float32))
    permutation_importance(model_with(), ds)
    assert len(seen) == 5  # baseline + one per feature
    for j, X in enumerate(seen[1:]):
        assert np.array_equal(np.delete(X, j, 1), np.delete(ds.X, j, 1))  # other columns intact
        assert not np.array_equal(X[:, j], ds.X[:, j])
        for q in range(len(ds)):
            rows = ds.order[ds.bounds[q] : ds.bounds[q + 1]]
            assert np.array_equal(np.sort(X[rows, j]), np.sort(ds.X[rows, j]))


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_plot_shape_function_centers():
    ax = plot_shape_function(np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [-1.0, 0.0, 1.0])
    ax = plot_shape_function(np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0, 3.0]), center=False)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [1.0, 2.0, 3.0])


def test_plot_pair_heatmap_orientation():
    values = np.arange(6.0).reshape(2, 3) - 2.0
    ax = plot_pair_heatmap(np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0]), values)
    meshes = [c for c in ax.collections if isinstance(c, QuadMesh)]
    assert len(meshes) == 1
    np.testing.assert_array_equal(np.asarray(meshes[0].get_array()).reshape(2, 3), values)
    assert ax.get_xlabel() == "feature j" and ax.get_ylabel() == "feature i"
    assert meshes[0].get_clim() == (-3.0, 3.0)  # symmetric around 0


def test_plot_pair_heatmap_all_zero():
    ax = plot_pair_heatmap(np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.zeros((2, 2)))  # -W error: no warning
    assert ax.collections[0].get_clim() == (-1.0, 1.0)


def test_plot_context_weights_labels():
    ax = plot_context_weights(np.random.default_rng(0).random((3, 2)), ["ctx a", "ctx b", "ctx c"], ["f1", "f2"])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["f1", "f2"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["ctx a", "ctx b", "ctx c"]
    with pytest.raises(ValueError):
        plot_context_weights(np.zeros((3, 2)), feature_names=["only one"])
    with pytest.raises(ValueError):
        plot_context_weights(np.zeros((3, 2)), context_labels=["too", "many", "labels", "here"])


def test_plots_use_given_axes():
    _, ax = plt.subplots()
    assert plot_shape_function(np.arange(3.0), np.arange(3.0), ax=ax) is ax
    assert plot_pair_heatmap(np.arange(2.0), np.arange(3.0), np.ones((2, 3)), ax=ax) is ax
    assert plot_context_weights(np.ones((2, 3)), ax=ax) is ax
