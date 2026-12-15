"""Equivalence with the TF-Ranking v0.3.1 fixtures in tests/data (produced by legacy_tf_runner.py)."""
from pathlib import Path

import numpy as np
import pytest
import torch

from ranking_gam.losses import LOSSES
from ranking_gam.metrics import average_precision, mrr, ndcg
from ranking_gam.models.gam import RankingGAM

HERE = Path(__file__).parent
ERRORS_CSV = HERE / "equivalence_errors.csv"
ERRORS_CSV.write_text("name,max_abs_error,max_rel_error\n")  # emptied at the start of each session
CASES = ["plain", "nobn", "ctx1", "ctx2", "large"]
DTYPES = [torch.float64, torch.float32]
TOL = dict(rtol=1e-5, atol=1e-6)


def load_case(name: str) -> dict[str, np.ndarray]:
    with np.load(HERE / "data" / f"legacy_{name}.npz") as f:
        return {k: f[k] for k in f.files}


def build_model(case: dict, prefix: str = "state/", dtype=torch.float64) -> RankingGAM:
    """Model with dropout 0 and the weights stored under `prefix`; D, K and batch norm are inferred from them."""
    state = {k[len(prefix):]: torch.tensor(v, dtype=dtype) for k, v in case.items() if k.startswith(prefix)}
    shapes = {k: v.shape for k, v in state.items() if k.endswith(".weight")}

    def hidden(tower):  # output size of every linear except the last one
        n = sum(k.startswith(f"{tower}.linears.") for k in shapes)
        return tuple(shapes[f"{tower}.linears.{i}.weight"][-1] for i in range(n - 1))

    K = shapes["context_tower.linears.0.weight"][0] if "context_tower.linears.0.weight" in shapes else 0
    model = RankingGAM(
        shapes["item_tower.linears.0.weight"][0], K, hidden_dims=hidden("item_tower"),
        context_hidden_dims=hidden("context_tower") if K else (),
        use_batch_norm="item_tower.norms.0.gamma" in state, dropout=0.0)
    model.load_state_dict(state, strict=True)
    return model.to(dtype)


def assert_close(name: str, actual, expected, rtol: float, atol: float) -> None:
    """Fail unless |a - e| <= atol + rtol * |e|; log the errors to tests/equivalence_errors.csv first."""
    a = torch.as_tensor(actual).detach().double().cpu().numpy()
    e = np.asarray(expected, dtype=np.float64)
    diff = np.abs(a - e)
    with ERRORS_CSV.open("a") as f:
        f.write(f"{name},{diff.max():.3e},{(diff / np.maximum(np.abs(e), atol)).max():.3e}\n")
    np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, err_msg=name)


def run(case, dtype, mode, prefix="state/"):
    model = build_model(case, prefix, dtype).train(mode == "train")
    ctx = torch.tensor(case["context"], dtype=dtype) if "context" in case else None
    return model, model.forward_components(
        torch.tensor(case["x"], dtype=dtype), ctx, torch.tensor(case["mask"]))


def check_outputs(name, dtype, mode):
    case = load_case(name)
    _, out = run(case, dtype, mode)
    tag = f"{name}/{dtype}/{mode}"
    assert out.logits.dtype == dtype
    assert_close(f"{tag}/logits", out.logits, case[f"{mode}/logits"], **TOL)
    assert_close(f"{tag}/subscores", out.subscores, case[f"{mode}/subscores"], **TOL)
    if "context" in case:
        assert_close(f"{tag}/context_weights", out.context_weights, case[f"{mode}/context_weights"], **TOL)
    else:
        assert out.context_weights is None


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", CASES)
def test_eval_outputs(name, dtype):
    check_outputs(name, dtype, "eval")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", CASES)
def test_train_outputs(name, dtype):
    check_outputs(name, dtype, "train")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", CASES)
def test_batch_norm_statistics(name, dtype):
    case = load_case(name)
    model, _ = run(case, dtype, "train")
    state = model.state_dict()
    expected = {k[len("state_after/"):]: v for k, v in case.items() if k.startswith("state_after/")}
    assert bool(expected) == (name != "nobn")
    for k, v in expected.items():
        assert_close(f"{name}/{dtype}/state_after/{k}", state[k], v, **TOL)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", CASES)
def test_shape_grid(name, dtype):
    case = load_case(name)
    model = build_model(case, dtype=dtype).eval()
    grid = torch.tensor(case["grid/x"], dtype=dtype)[:, None].repeat(1, model.num_features)
    out = model.item_tower(grid.unsqueeze(-1)).squeeze(-1)
    assert_close(f"{name}/{dtype}/grid", out, case["grid/subscores"], **TOL)


@pytest.mark.parametrize("loss_name", LOSSES)
@pytest.mark.parametrize("name", CASES)
def test_losses_and_gradients(name, loss_name):
    case = load_case(name)
    model, out = run(case, torch.float64, "train")
    labels = torch.tensor(case["labels_untied" if loss_name == "list_mle" else "labels"])
    value = LOSSES[loss_name](out.logits, labels)
    tag = f"{name}/loss/{loss_name}"
    assert value.shape == () and value.dtype == torch.float64
    assert_close(f"{tag}/value", value, case[f"loss/{loss_name}/value"], rtol=1e-4, atol=1e-5)
    params = dict(model.named_parameters())
    expected = {k[len(f"loss/{loss_name}/grad/"):]: v for k, v in case.items() if k.startswith(f"loss/{loss_name}/grad/")}
    assert expected.keys() == params.keys()
    grads = torch.autograd.grad(value, list(params.values()))
    for (k, _), g in zip(params.items(), grads):
        assert_close(f"{tag}/grad/{k}", g, expected[k], rtol=1e-4, atol=1e-5)


METRICS = {"ndcg": ndcg, "mrr": mrr, "map": average_precision}


@pytest.mark.parametrize("name", ["plain", "large"])
def test_metrics(name):
    case = load_case(name)
    scores, labels = torch.tensor(case["metric_scores"]), torch.tensor(case["labels"])
    for key in [k for k in case if k.startswith("metric/")]:
        metric, suffix = key[len("metric/"):].split("_")
        value = METRICS[metric](scores, labels, k=None if suffix == "full" else int(suffix))
        assert value.shape == (len(labels),)
        assert_close(f"{name}/{key}", value, case[key], **TOL)
