"""Plots of the interpretability arrays. Each function takes NumPy arrays or CPU tensors and returns its Axes."""
import matplotlib.pyplot as plt
import numpy as np


def _axes(ax):
    return plt.subplots()[1] if ax is None else ax


def plot_shape_function(grid, values, center=True, label=None, ax=None):
    """Line plot of f_j on its grid; centered at 0 by default (a constant does not change a ranking)."""
    grid, values = np.asarray(grid), np.asarray(values)
    if center:
        values = values - values.mean()
    ax = _axes(ax)
    ax.plot(grid, values, label=label)
    ax.set_xlabel("feature value")
    ax.set_ylabel("contribution")
    if label is not None:
        ax.legend()
    return ax


def plot_pair_heatmap(grid_i, grid_j, values, ax=None):
    """Heatmap of f_ij [Gi, Gj]: x axis is feature j, y axis is feature i. Colors are symmetric around 0."""
    values = np.asarray(values)
    ax = _axes(ax)
    limit = float(np.abs(values).max()) or 1.0  # all-zero values: any positive limit
    mesh = ax.pcolormesh(np.asarray(grid_j), np.asarray(grid_i), values, shading="nearest",
                         cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.figure.colorbar(mesh, ax=ax)
    ax.set_xlabel("feature j")
    ax.set_ylabel("feature i")
    return ax


def plot_context_weights(weights, context_labels=None, feature_names=None, ax=None):
    """Heatmap of context weights [N, D]: rows are contexts, columns are features."""
    weights = np.asarray(weights)
    ax = _axes(ax)
    image = ax.imshow(weights, cmap="viridis", aspect="auto")
    ax.figure.colorbar(image, ax=ax)
    if feature_names is not None:
        ax.set_xticks(range(weights.shape[1]), feature_names)  # matplotlib raises ValueError on a length mismatch
    if context_labels is not None:
        ax.set_yticks(range(weights.shape[0]), context_labels)
    ax.set_xlabel("feature")
    ax.set_ylabel("context")
    return ax
