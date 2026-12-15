"""PyTorch-only tests of the towers and the model."""
import inspect
import math
import re
from pathlib import Path

import pytest
import torch

from ranking_gam.losses import LOSSES
from ranking_gam.metrics import average_precision, mrr, ndcg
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


@pytest.mark.parametrize("rate", [0.5, 0.2])
def test_dropout_position_and_rate(rate):
    tower = GroupedTower(1, 1, (4,), 1, activation=torch.square, use_batch_norm=False, dropout=rate)
    with torch.no_grad():
        tower.linears[0].weight.fill_(1.0)
        tower.linears[1].weight.fill_(1.0)
    out = tower.train()(torch.ones(2000, 1, 1))[:, 0, 0]
    # four hidden units, each 0 or 1 / (1 - rate) (its square if dropout came before the activation);
    # the last linear sums them without dropout
    unit = {0.5: 2.0, 0.2: 1.25}[rate]
    assert set(out.tolist()) <= {0.0, unit, 2 * unit, 3 * unit, 4 * unit}
    assert {unit, 3 * unit} <= set(out.tolist())
    assert abs(out.mean().item() - 4.0) < 0.2
    assert torch.equal(tower.eval()(torch.ones(3, 1, 1)), torch.full((3, 1, 1), 4.0))


def test_default_arguments():
    defaults = {k: p.default for k, p in inspect.signature(RankingGAM).parameters.items()}
    expected = dict(hidden_dims=(16, 8), pairs=(), batch_norm_momentum=0.999, dropout=0.5)
    assert {k: defaults[k] for k in expected} == expected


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
    with pytest.raises(ValueError, match=r"expected 3.*got shape \(2, 5, 4\)"):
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


def toy(L=4, dtype=torch.float64):
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(3, L, generator=g, dtype=dtype)
    labels = torch.tensor([[0., 1, 2, 3], [3, 1, 2, 0], [1, 0, 3, 2]], dtype=dtype)[:, :L]
    return logits, labels


@pytest.mark.parametrize("name", LOSSES)
def test_mask_equals_negative_labels(name):
    logits, labels = toy()
    mask = torch.tensor([[1, 1, 1, 0], [1, 0, 1, 1], [1, 1, 1, 1]]).bool()
    by_mask = LOSSES[name](logits, labels, mask)
    by_label = LOSSES[name](logits, labels.masked_fill(~mask, -1.0))
    torch.testing.assert_close(by_mask, by_label)


@pytest.mark.parametrize("name", ["approx_ndcg", "softmax", "pairwise_logistic", "mean_squared"])
def test_padding_length_changes_only_the_divisor(name):
    logits, labels = toy()
    pad = (0, 4)
    padded = LOSSES[name](torch.nn.functional.pad(logits, pad), torch.nn.functional.pad(labels, pad, value=-1.0))
    factor = 0.5 if name in ("pairwise_logistic", "mean_squared") else 1.0
    torch.testing.assert_close(padded, factor * LOSSES[name](logits, labels))


def test_pairwise_logistic_zero_gradient_at_ties():
    logits = torch.zeros(1, 2, requires_grad=True)
    LOSSES["pairwise_logistic"](logits, torch.tensor([[1.0, 0.0]])).backward()
    assert logits.grad.tolist() == [[0.0, 0.0]]


def test_list_mle_padding_constant():
    loss = LOSSES["list_mle"](torch.tensor([[-20.0, 0.0]], dtype=torch.float64), torch.tensor([[1.0, -1.0]], dtype=torch.float64))
    assert loss.item() == pytest.approx(0.047376, abs=1e-6)


def test_softmax_padding_constant():
    logits = torch.tensor([[-20.0, -21.0, 0.0]], dtype=torch.float64)
    loss = LOSSES["softmax"](logits, torch.tensor([[1.0, 0.0, -1.0]], dtype=torch.float64))
    # the padded document has logit log(1e-10), so it adds 1e-10 to the sum of exponentials:
    # log(e^-20 + e^-21 + 1e-10) + 20 = log(1 + e^-1 + 1e-10 * e^20) = log(1 + 0.3678794 + 0.0485165) = 0.348116
    assert loss.item() == pytest.approx(0.348116, abs=1e-6)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("name", LOSSES)
def test_losses_are_finite_without_relevant_documents(name, dtype):
    logits, _ = toy(dtype=dtype)
    logits.requires_grad_()
    loss = LOSSES[name](logits, torch.zeros(3, 4, dtype=torch.float64))  # labels in another dtype
    loss.backward()
    assert loss.dtype == dtype and torch.isfinite(loss) and torch.isfinite(logits.grad).all()


def test_ndcg_by_hand():
    value = ndcg(torch.tensor([[1.0, 3.0, 2.0]]), torch.tensor([[2.0, 0.0, 1.0]]))
    expected = (1 / math.log2(3) + 3 / 2) / (3 + 1 / math.log2(3))
    assert value.item() == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("metric", [ndcg, mrr, average_precision])
def test_no_relevant_documents_scores_zero(metric):
    assert metric(torch.tensor([[1.0, 2.0, 3.0]]), torch.zeros(1, 3)).tolist() == [0.0]


def test_map_at_k_divides_by_relevant_in_top_k():
    scores = torch.tensor([[3.0, 2.0, 1.0]])
    assert average_precision(scores, torch.tensor([[1.0, 0.0, 1.0]]), k=1).item() == 1.0


def test_mrr_respects_k():
    scores, labels = torch.tensor([[3.0, 2.0, 1.0]]), torch.tensor([[0.0, 0.0, 1.0]])
    assert mrr(scores, labels, k=2).item() == 0.0
    assert mrr(scores, labels, k=3).item() == pytest.approx(1 / 3)
    assert mrr(scores, labels, k=10).item() == pytest.approx(1 / 3)  # k larger than the list


def test_relevance_threshold_is_one():
    scores, labels = torch.tensor([[1.0, 0.0]]), torch.tensor([[0.5, 0.0]])
    assert mrr(scores, labels).item() == 0.0 and average_precision(scores, labels).item() == 0.0


def test_constant_scores_are_not_rewarded():
    labels = torch.tensor([[4.0, 3, 2, 1, 0]]).repeat(2000, 1)  # sorted by label, as a file might be
    scores = torch.zeros(2000, 5)
    value = ndcg(scores, labels, k=1)
    assert 0.3 < value.mean().item() < 0.45  # expected (15 + 7 + 3 + 1 + 0) / 5 / 15 = 0.347
    torch.testing.assert_close(ndcg(scores, labels, k=1, seed=0), value)
    state = torch.get_rng_state()
    ndcg(scores, labels, k=1, seed=3)
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("metric", [ndcg, mrr, average_precision])
def test_padding_ranks_last(metric):
    scores, labels = torch.tensor([[-1e6, -1e6, 0.0]]), torch.tensor([[1.0, 0.0, -1.0]])
    mask = torch.tensor([[True, True, False]])
    torch.testing.assert_close(metric(scores, labels, mask), metric(scores[:, :2], labels[:, :2]))
    torch.testing.assert_close(metric(scores, labels), metric(scores[:, :2], labels[:, :2]))  # label -1 alone


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_metrics_on_cuda_match_cpu():
    scores, labels = torch.randn(4, 6), torch.randint(0, 3, (4, 6)).float()
    torch.testing.assert_close(ndcg(scores.cuda(), labels.cuda(), k=3).cpu(), ndcg(scores, labels, k=3))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("metric", [ndcg, mrr, average_precision])
def test_nonfinite_scores_raise(metric, bad):
    labels = torch.tensor([[1.0, 0.0, -1.0]])
    mask = torch.tensor([[True, True, False]])
    with pytest.raises(ValueError, match="NaN or infinity"):
        metric(torch.tensor([[bad, 0.0, 0.0]]), labels, mask)
    with pytest.raises(ValueError, match="NaN or infinity"):
        metric(torch.tensor([[0.0, bad, 0.0]]), labels)
    padded = torch.tensor([[2.0, 1.0, bad]])  # padded through the mask and through the label -1
    expected = metric(padded[:, :2], labels[:, :2])
    torch.testing.assert_close(metric(padded, labels, mask), expected)
    torch.testing.assert_close(metric(padded, labels), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("metric, expected", [(ndcg, 1.0), (mrr, 0.5), (average_precision, 0.5)])
def test_metrics_keep_score_dtype(metric, expected, dtype):
    scores, labels = torch.tensor([[3.0, 2.0]], dtype=dtype), torch.tensor([[0, 1]])  # int64 labels
    value = metric(scores, labels)
    assert value.dtype == dtype and value.item() == pytest.approx(0.63092975 if metric is ndcg else expected)


def test_context_without_context_features_is_rejected():
    with pytest.raises(ValueError, match="context.*no context features"):
        RankingGAM(3, seed=0)(torch.zeros(2, 5, 3), torch.zeros(2, 2))


def test_two_dimensional_x_reports_its_shape():
    with pytest.raises(ValueError, match=r"got shape \(5, 3\)"):
        RankingGAM(3, seed=0)(torch.zeros(5, 3))


def _pairs_model(pairs, seed=0):
    return RankingGAM(4, pairs=pairs, seed=seed, dropout=0.0)


def _consistent(model, pairs):
    assert model.pairs == pairs
    assert model.pair_i.tolist() == [i for i, _ in pairs] and model.pair_j.tolist() == [j for _, j in pairs]


def test_state_without_pairs_keeps_its_keys():
    assert not {"pair_i", "pair_j"} & set(RankingGAM(4).state_dict())


def test_load_rejects_different_pairs():
    x = torch.randn(2, 5, 4)
    saved = _pairs_model(((0, 1),), seed=1)
    for target, pairs in ((_pairs_model(((2, 3),)), ((2, 3),)),   # same count, other pairs
                          (RankingGAM(4, seed=0), ()),            # target without pairs
                          (_pairs_model(((0, 1), (2, 3))), ((0, 1), (2, 3)))):  # other count
        before = {k: v.clone() for k, v in target.state_dict().items()}
        with pytest.raises((ValueError, RuntimeError)):
            target.load_state_dict(saved.state_dict())
        _consistent(target, pairs)
        assert all(torch.equal(v, before[k]) for k, v in target.state_dict().items())
    with pytest.raises((ValueError, RuntimeError)):  # saved without pairs, target with pairs
        _pairs_model(((0, 1),)).load_state_dict(RankingGAM(4, seed=0).state_dict())
    target = _pairs_model(((0, 1),))
    target.load_state_dict(saved.state_dict())  # round trip
    _consistent(target, ((0, 1),))
    assert torch.equal(target.eval()(x), saved.eval()(x))


def test_load_with_non_strict_still_checks_pairs():
    saved = _pairs_model(((0, 1),), seed=1)
    target = _pairs_model(((2, 3),))
    with pytest.raises(ValueError, match="pairs"):
        target.load_state_dict(saved.state_dict(), strict=False)
    _consistent(target, ((2, 3),))
