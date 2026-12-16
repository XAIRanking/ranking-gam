"""Interactive explanations of a RankingGAM in the style of the EBM of InterpretML, whose code draws them: use
interpret.show(explanation), or explanation.visualize(key) for a single plotly figure.
Requires interpret-core (pip install "ranking_gam[explain]").

A term is a feature f_j (times its context weight w_j, if any) or a pair f_ij. Each term is centered on its mean over
the background (e.g. the training set): 0 is the average document and the intercept is the mean score.
"""
import numpy as np
import torch
# internal names of InterpretML: the version is bounded in pyproject.toml
from interpret.glassbox._ebm._ebm import EBMExplanation
from interpret.utils._explanation import gen_global_selector, gen_local_selector, gen_perf_dicts

from .interpretability import _inference, _tensor, get_context_weights, pair_shape_function, shape_function

_GRID, _PAIR_GRID, _DENSITY_BINS = 101, 33, 30  # bin edges per curve, per heatmap axis, density histogram
_CHUNK = 1 << 17  # tower inputs per pass


def _rows(model, X, name: str) -> np.ndarray:
    X = np.atleast_2d(np.asarray(X, dtype=np.float32))
    if X.ndim != 2 or len(X) == 0 or X.shape[1] != model.num_features:
        raise ValueError(f"{name} must be [n_rows > 0, {model.num_features}], got shape {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return X


def _context_rows(model, context, n: int, name: str):
    if context is None:
        if model.num_context_features:
            raise ValueError(f"{name} is required: the model has context features")
        return None
    context = np.atleast_2d(np.asarray(context, dtype=np.float32))
    if context.shape != (n, model.num_context_features):
        raise ValueError(f"{name} must have shape ({n}, {model.num_context_features}), got {context.shape}")
    return context


@_inference
def _term_scores(model, X, context) -> np.ndarray:
    """[N, D + P]: uncentered contribution of each term; each row adds up to the score."""
    step = max(1, _CHUNK // (model.num_features + len(model.pairs)))
    out = []
    for i in range(0, len(X), step):
        c = model.forward_components(
            _tensor(model, X[i : i + step])[None],
            None if context is None else _tensor(model, context[i : i + step])[None])
        main = c.subscores if c.context_weights is None else c.context_weights * c.subscores
        terms = main[0] if c.pair_scores is None else torch.cat([main[0], c.pair_scores[0]], -1)
        out.append(terms.cpu().numpy().astype(np.float64))
    return np.concatenate(out)


def _terms(model, feature_names):
    """Names and types: the features, then the pairs."""
    if feature_names is None:
        feature_names = [f"feature {j}" for j in range(model.num_features)]
    elif len(feature_names) != model.num_features:
        raise ValueError(f"feature_names has {len(feature_names)} names, but the model has {model.num_features}")
    names = [str(n) for n in feature_names]
    names += [f"{names[i]} & {names[j]}" for i, j in model.pairs]
    return names, ["continuous"] * model.num_features + ["interaction"] * len(model.pairs)


def _bins(values: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(edges, points): the curve is evaluated at values of the data, and the edges lie halfway between them.

    At most n points: every distinct value if there are at most n, else quantiles of the data.
    """
    points = np.unique(values)
    if len(points) > n:
        points = np.unique(np.quantile(values, np.linspace(0, 1, n), method="nearest"))
    if len(points) == 1:  # constant feature
        return np.array([points[0] - 0.5, points[0] + 0.5]), points
    return np.concatenate([points[:1], (points[:-1] + points[1:]) / 2, points[-1:]]), points


def explain_global(model, background, feature_names=None, context_background=None, name=None) -> EBMExplanation:
    """Importance of each term (mean absolute contribution over the background), curve of each feature with its
    distribution, heatmap of each pair.

    With context features a curve depends on the query: it is drawn with the mean context weight of the background.
    """
    background = _rows(model, background, "background")
    context = _context_rows(model, context_background, len(background), "context_background")
    names, types = _terms(model, feature_names)
    scores = _term_scores(model, background, context)
    mean = scores.mean(0)
    weights = np.ones(model.num_features)
    if context is not None:
        weights = get_context_weights(model, context).cpu().numpy().mean(0)

    specific = []
    for j in range(model.num_features):
        edges, points = _bins(background[:, j], _GRID - 1)
        # centered so that its mean over the background is 0 (mean[j], without context features)
        curve = weights[j] * (shape_function(model, j, points) - shape_function(model, j, background[:, j]).mean())
        counts, count_edges = np.histogram(background[:, j].astype(np.float64), bins=_DENSITY_BINS)
        specific.append({"type": "univariate", "names": list(edges), "scores": curve, "upper_bounds": None,
                         "lower_bounds": None, "density": {"names": list(count_edges), "scores": list(counts)}})
    for p, (i, j) in enumerate(model.pairs):
        ei, pi = _bins(background[:, i], _PAIR_GRID - 1)
        ej, pj = _bins(background[:, j], _PAIR_GRID - 1)
        table = pair_shape_function(model, (i, j), pi, pj)
        specific.append({"type": "interaction", "left_names": list(ei), "right_names": list(ej),
                         "scores": table - mean[model.num_features + p]})

    low = min(float(s["scores"].min()) for s in specific)
    high = max(float(s["scores"].max()) for s in specific)
    for s in specific:
        s["scores_range"] = (low, high)

    unique_counts = [np.unique(background[:, j]).size for j in range(model.num_features)]
    return EBMExplanation("global",
                          {"overall": {"type": "univariate", "names": names,
                                       "scores": list(np.abs(scores - mean).mean(0))},
                           "specific": specific},
                          feature_names=names, feature_types=types, name=name or "RankingGAM global",
                          selector=gen_global_selector(model.num_features, names, types, unique_counts, None))


def explain_local(model, X, background, y=None, feature_names=None, context=None, context_background=None,
                  name=None) -> EBMExplanation:
    """Contribution of each term to the score of each row of X (2-D, or one row as 1-D). For each row the
    contributions and the intercept add up to the score.

    y, the relevance labels, is only displayed. Labels and scores of a ranker are not on the same scale, so the
    residuals that interpret.show lists next to them have no meaning.
    """
    X = _rows(model, X, "X")
    background = _rows(model, background, "background")
    context = _context_rows(model, context, len(X), "context")
    context_background = _context_rows(model, context_background, len(background), "context_background")
    names, types = _terms(model, feature_names)
    if y is not None:
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        if y.shape != (len(X),):
            raise ValueError(f"y has shape {y.shape}, but X has {len(X)} rows")

    mean = _term_scores(model, background, context_background).mean(0)
    raw = _term_scores(model, X, context)
    perf = gen_perf_dicts(raw.sum(1), y, False)
    specific = [{"type": "univariate", "names": list(names), "scores": list(raw[r] - mean),
                 "values": [float(v) for v in X[r]] + [""] * len(model.pairs),
                 "extra": {"names": ["Intercept"], "scores": [float(mean.sum())], "values": [1]},
                 "perf": perf[r]}
                for r in range(len(X))]
    return EBMExplanation("local", {"overall": None, "specific": specific}, feature_names=names,
                          feature_types=types, name=name or "RankingGAM local",
                          selector=gen_local_selector(specific, is_classification=False))
