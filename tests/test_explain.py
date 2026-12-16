import numpy as np
import pytest
import torch

from ranking_gam import RankingGAM
from ranking_gam.interpretability import shape_function

pytest.importorskip("interpret")


def _data(n=60, d=4, k=2):
    rng = np.random.default_rng(0)
    X = rng.random((n, d)).astype(np.float32)
    X[:, 3] = 1.0  # constant feature
    return X, rng.random((n, k)).astype(np.float32)


@pytest.mark.parametrize("k,pairs", [(0, ()), (0, ((0, 1),)), (2, ((0, 1), (1, 2)))])
def test_local_terms_add_up_to_the_score(k, pairs):
    X, C = _data()
    C = C if k else None
    model = RankingGAM(4, k, context_hidden_dims=(3,), pairs=pairs, seed=0).eval()
    ctx = None if C is None else C[:5]
    exp = model.explain_local(X[:5], X, y=np.arange(5), context=ctx, context_background=C)
    with torch.no_grad():
        logits = model(torch.from_numpy(X[:5])[None], None if ctx is None else torch.from_numpy(ctx)[None])[0]
    totals = [sum(r["scores"]) + r["extra"]["scores"][0] for r in exp.data(-1)["specific"]]
    np.testing.assert_allclose(totals, logits.numpy(), atol=1e-5)
    assert len(exp.data(0)["scores"]) == 4 + len(pairs)
    exp.visualize(0)


# plotly deprecation raised inside InterpretML's drawing code
@pytest.mark.filterwarnings("ignore:The append_trace method:DeprecationWarning")
def test_global_curves_and_heatmaps():
    X, C = _data()
    model = RankingGAM(4, 2, context_hidden_dims=(3,), pairs=((0, 1),), seed=0)
    exp = model.explain_global(X, feature_names=list("abcd"), context_background=C)
    assert exp.data()["names"] == ["a", "b", "c", "d", "a & b"]
    for i in range(5):
        exp.visualize(i)
    exp.visualize()
    assert model.training  # mode restored


def test_bad_inputs():
    X, C = _data()
    model = RankingGAM(4, seed=0)
    with pytest.raises(ValueError, match="background"):
        model.explain_local(X[:2], X[:, :3])
    with pytest.raises(ValueError, match="feature_names"):
        model.explain_global(X, feature_names=["a"])
    with pytest.raises(ValueError, match="context_background is required"):
        RankingGAM(4, 2, context_hidden_dims=(3,)).explain_global(X)


def test_global_curve_of_a_discrete_feature_is_evaluated_at_its_values():
    X = np.random.default_rng(0).integers(0, 2, (50, 2)).astype(np.float32)
    model = RankingGAM(2, seed=0).eval()
    data = model.explain_global(X).data(0)
    f = shape_function(model, 0, [0.0, 1.0])
    np.testing.assert_allclose(data["names"], [0, 0.5, 1])
    np.testing.assert_allclose(data["scores"], f - (f[0] + (f[1] - f[0]) * X[:, 0].mean()), atol=1e-6)
