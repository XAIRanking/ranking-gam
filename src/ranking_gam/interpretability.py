"""Interpretability of a RankingGAM: contributions, context weights, shape functions, importance."""
import copy
import functools

import numpy as np
import torch
from torch import Tensor
from torch.func import functional_call

from .data import RankingDataset
from .metrics import ndcg
from .train import _check_dataset, evaluate, predict

_CHUNK = 1 << 17  # tower inputs per pass: memory stays bounded for millions of unique values


def _inference(fn):
    """Run in evaluation mode without gradient; the model's previous mode is restored."""
    @functools.wraps(fn)
    def wrapper(model, *args, **kwargs):
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                return fn(model, *args, **kwargs)
        finally:
            model.train(was_training)
    return wrapper


def _tensor(model, values) -> Tensor:
    """Array or tensor of any float dtype -> the model's dtype and device."""
    p = next(model.parameters())
    return torch.as_tensor(values).to(p.device, p.dtype)


def _grid(model, values, name: str) -> Tensor:
    t = _tensor(model, values)
    if t.ndim != 1 or not torch.isfinite(t).all():
        raise ValueError(f"{name} must be a 1-D array of finite values")
    return t


def _one_group(tower, group: int, x: Tensor) -> Tensor:
    """Output of a single group of a GroupedTower: x [N, in] -> [N, out]. The other groups are not computed."""
    state = {**dict(tower.named_parameters()), **dict(tower.named_buffers())}
    return functional_call(tower, {k: v[group : group + 1] for k, v in state.items()}, (x.unsqueeze(1),)).squeeze(1)


@_inference
def get_feature_contributions(model, x, context=None, mask=None) -> Tensor:
    """[B, L, D]: w_j * f_j(x_j), with w_j = 1 without context features. Padded positions are 0.

    Pair terms are not included, so the contributions add up to the logits only for a model without pairs.
    """
    c = model.forward_components(
        _tensor(model, x), None if context is None else _tensor(model, context),
        None if mask is None else torch.as_tensor(mask, dtype=torch.bool, device=next(model.parameters()).device))
    return c.subscores if c.context_weights is None else c.context_weights * c.subscores


@_inference
def get_context_weights(model, context) -> Tensor:
    """[N, K] -> [N, D]; each row adds up to K."""
    if model.context_tower is None:
        raise ValueError("the model has no context features")
    return model.context_weights(_tensor(model, context))


def make_grid(values: np.ndarray, n: int = 100, kind: str = "quantile") -> np.ndarray:
    """Sorted unique grid of at most n points: evenly spaced quantiles of `values`, or evenly spaced in value."""
    if kind not in ("quantile", "uniform"):
        raise ValueError(f"kind must be 'quantile' or 'uniform', got {kind!r}")
    values = np.asarray(values)
    points = np.quantile(values, np.linspace(0, 1, n)) if kind == "quantile" else np.linspace(values.min(), values.max(), n)
    return np.unique(points)


@_inference
def shape_function(model, feature: int, grid) -> np.ndarray:
    """f_j on a grid: [G]. The offset is not centered; a constant does not change a ranking."""
    if not 0 <= feature < model.num_features:
        raise ValueError(f"feature must be in [0, {model.num_features}), got {feature}")
    grid = _grid(model, grid, "grid")
    return torch.cat([_one_group(model.item_tower, feature, grid[i : i + _CHUNK, None]) for i in range(0, len(grid), _CHUNK)]
                     or [grid[:0, None]]).squeeze(-1).cpu().numpy()


# Pair terms are not purified: f_ij can absorb part of the main effects of x_i and x_j.
@_inference
def pair_shape_function(model, pair: tuple[int, int], grid_i, grid_j) -> np.ndarray:
    """f_ij on the grid_i x grid_j product: [Gi, Gj]."""
    pair = tuple(pair)
    if pair not in model.pairs:
        raise ValueError(f"pair {pair} is not in the model's pairs {model.pairs}")
    gi, gj = _grid(model, grid_i, "grid_i"), _grid(model, grid_j, "grid_j")
    points = torch.stack([gi.repeat_interleave(len(gj)), gj.repeat(len(gi))], -1)
    out = [_one_group(model.pair_tower, model.pairs.index(pair), points[i : i + _CHUNK])
           for i in range(0, len(points), _CHUNK)]
    return torch.cat(out).reshape(len(gi), len(gj)).cpu().numpy()


def effective_range(model, dataset: RankingDataset) -> np.ndarray:
    """[D]: max - min of f_j over the unique values of x_j between its 5th and 95th percentiles (paper, 6.4)."""
    _check_dataset(model, dataset, "dataset")
    out = np.zeros(dataset.num_features)
    for j in range(dataset.num_features):
        column = dataset.X[:, j]
        low, high = np.percentile(column, [5, 95])
        f = shape_function(model, j, np.unique(column[(column >= low) & (column <= high)]))
        out[j] = f.max() - f.min()
    return out


def permutation_importance(model, dataset: RankingDataset, k: int = 5, seed: int = 0) -> np.ndarray:
    """[D]: mean NDCG@k minus mean NDCG@k with the feature shuffled within each query. Larger means more important.

    Cost: one full `predict` per feature, about 15 s per pass at the size of the WEB30K validation split on the
    development CPU, so about half an hour for 136 features.

    The dataset is not changed (one shuffled copy of its features is made) and the global random state is untouched.
    """
    _check_dataset(model, dataset, "dataset")
    rng = np.random.default_rng(seed)
    shuffled = copy.copy(dataset)
    shuffled.X = dataset.X.copy()
    query = np.repeat(np.arange(len(dataset)), np.diff(dataset.bounds))
    base = evaluate(dataset, predict(model, dataset), ndcg, k).mean()
    drops = np.zeros(dataset.num_features)
    for j in range(dataset.num_features):
        # ponytail: one full pass per feature, reuse cached sub-scores if it gets slow
        perm = np.lexsort((rng.random(dataset.num_rows), query))  # shuffles inside each query block
        shuffled.X[dataset.order, j] = dataset.X[dataset.order, j][perm]
        drops[j] = base - evaluate(dataset, predict(model, shuffled), ndcg, k).mean()
        shuffled.X[:, j] = dataset.X[:, j]
    return drops
