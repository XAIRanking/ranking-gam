"""PyTorch-only tests of the towers and the model."""
import re
from pathlib import Path

import pytest
import torch

from ranking_gam.models.gam import RankingGAM, fill_indices
from ranking_gam.models.subnetworks import GroupedTower

SRC = Path(__file__).parent.parent / "src"


def make(**kwargs):
    kwargs = {"num_features": 4, "seed": 0, "dropout": 0.0, **kwargs}
    return RankingGAM(**kwargs).double()


def data(B=3, L=5, D=4, K=0, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, L, D, generator=g, dtype=torch.float64)
    return (x, torch.randn(B, K, generator=g, dtype=torch.float64)) if K else (x, None)


def test_fill_indices():
    m = torch.tensor([[1, 1, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 0, 0]]).bool()
    assert fill_indices(m).tolist() == [[0, 1, 2, 0, 1], [1, 1, 3, 3, 1], [0, 0, 0, 0, 0]]


def test_noncontiguous_mask_keeps_positions():
    model = make(num_context_features=1, context_hidden_dims=(4,), pairs=((0, 1),)).eval()
    x, c = data(B=2, K=1)
    mask = torch.tensor([[1, 0, 1, 1, 0], [0, 1, 0, 1, 1]]).bool()
    full, part = model(x, c), model(x, c, mask)
    assert torch.equal(part[~mask], torch.zeros_like(part[~mask]))
    assert torch.allclose(part[mask], full[mask], atol=1e-12)


def test_components_sum_to_logits():
    model = make(num_context_features=2, context_hidden_dims=(4,), pairs=((0, 1), (1, 3))).eval()
    x, c = data(K=2)
    mask = torch.tensor([[1, 1, 1, 0, 0]] * 3).bool()
    out = model.forward_components(x, c, mask)
    total = (out.context_weights * out.subscores).sum(-1) + out.pair_scores.sum(-1)
    assert torch.allclose(out.logits, total, atol=1e-6)
    assert torch.allclose(out.context_weights[mask].sum(-1), torch.full((9,), 2.0, dtype=torch.float64))
    assert out.pair_scores.shape == (3, 5, 2)


def test_pair_term_depends_only_on_its_features():
    model = make(pairs=((0, 1), (1, 3))).eval()
    x, _ = data()
    base = model.forward_components(x).pair_scores[..., 0]
    x2 = x.clone()
    x2[..., 2] += 1
    assert torch.equal(model.forward_components(x2).pair_scores[..., 0], base)
    x2 = x.clone()
    x2[..., 1] += 1
    assert not torch.allclose(model.forward_components(x2).pair_scores[..., 0], base)


def test_padded_values_do_not_matter():
    model = make(num_context_features=1, context_hidden_dims=(4,), pairs=((0, 1),)).train()
    x, c = data(K=1)
    mask = torch.tensor([[1, 1, 0, 0, 0], [1, 0, 1, 0, 0], [0, 0, 0, 0, 1]]).bool()
    x2 = torch.where(mask[..., None], x, torch.tensor(1e3, dtype=torch.float64))
    assert torch.allclose(model(x, c, mask), model(x2, c, mask), atol=1e-9)


def test_per_document_context_matches_per_list_context():
    model = make(num_context_features=2, context_hidden_dims=(4,)).train()
    x, c = data(K=2)
    assert torch.allclose(model(x, c), model(x, c[:, None, :].expand(-1, 5, -1)), atol=1e-12)


def test_gradcheck_with_pairs():
    model = make(num_features=3, hidden_dims=(4,), pairs=((0, 2),), pair_hidden_dims=(4,), activation=torch.tanh).train()
    x, _ = data(B=2, L=3, D=3)
    params = list(model.parameters())
    assert torch.autograd.gradcheck(lambda x, *_: model(x), (x.requires_grad_(), *params))


def test_dropout_is_independent_per_document():
    model = make(num_context_features=1, hidden_dims=(16,), context_hidden_dims=(16,),
                 use_batch_norm=False, dropout=0.5).train()
    x = torch.ones(1, 6, 4, dtype=torch.float64)
    w = model.forward_components(x, torch.ones(1, 1, dtype=torch.float64)).context_weights[0]
    assert not torch.allclose(w, w[:1].expand_as(w))


def test_dropout_position_and_rate():
    tower = GroupedTower(1, 1, (4,), 1, use_batch_norm=False, dropout=0.5)
    with torch.no_grad():
        tower.linears[0].weight.fill_(1.0)
        tower.linears[1].weight.fill_(1.0)
    out = tower.train()(torch.ones(2000, 1, 1))[:, 0, 0]
    # four hidden units, each 0 or 1 / (1 - 0.5) = 2; the last linear sums them without dropout
    assert set(out.tolist()) <= {0.0, 2.0, 4.0, 6.0, 8.0}
    assert {2.0, 6.0} <= set(out.tolist())
    assert abs(out.mean().item() - 4.0) < 0.2
    assert torch.equal(tower.eval()(torch.ones(3, 1, 1)), torch.full((3, 1, 1), 4.0))


def test_seed_makes_weights_reproducible():
    kw = dict(num_features=3, num_context_features=1, context_hidden_dims=(4,), pairs=((0, 1),))
    state = torch.get_rng_state()
    a, b, c = (RankingGAM(**kw, seed=s).state_dict() for s in (1, 1, 2))
    assert torch.equal(state, torch.get_rng_state())
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a)


def test_glorot_bounds():
    w = RankingGAM(200, seed=0).item_tower.linears[0].weight
    bound = (6 / 17) ** 0.5
    assert w.abs().max() <= bound and w.abs().max() > 0.9 * bound
    model = RankingGAM(5, 2, context_hidden_dims=(4,), pairs=((0, 1),))
    assert all(not p.any() for k, p in model.named_parameters() if k.endswith("linears.0.bias"))


@pytest.mark.parametrize("kwargs", [
    dict(hidden_dims=()), dict(num_context_features=1), dict(pairs=((1, 0),)),
    dict(pairs=((0, 0),)), dict(pairs=((0, 9),)), dict(pairs=((0, 1), (0, 1)))])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        RankingGAM(**{"num_features": 3, **kwargs})


def test_wrong_feature_count():
    model = RankingGAM(3, 2, context_hidden_dims=(4,))
    with pytest.raises(ValueError, match="expected 3.*got 4"):
        model(torch.zeros(2, 5, 4), torch.zeros(2, 2))
    with pytest.raises(ValueError, match="expected 2.*got 3"):
        model(torch.zeros(2, 5, 3), torch.zeros(2, 3))
    with pytest.raises(ValueError, match="context"):
        model(torch.zeros(2, 5, 3))


def test_source_does_not_import_tensorflow():
    pattern = re.compile(r"^\s*(import|from)\s+(tensorflow|keras)", re.M)
    files = list(SRC.rglob("*.py"))
    assert files and not [f for f in files if pattern.search(f.read_text())]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_cuda_matches_cpu():
    model = make(num_context_features=1, context_hidden_dims=(4,), pairs=((0, 1),)).eval()
    x, c = data(K=1)
    mask = torch.tensor([[1, 1, 0, 1, 0]] * 3).bool()
    expected = model(x, c, mask)
    assert torch.allclose(model.cuda()(x.cuda(), c.cuda(), mask.cuda()).cpu(), expected, atol=1e-5)
