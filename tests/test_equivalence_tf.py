"""Equivalence with the TF-Ranking v0.3.1 fixtures in tests/data (produced by legacy_tf_runner.py)."""
from pathlib import Path

import numpy as np
import pytest
import torch

from ranking_gam.losses import LOSSES
from ranking_gam.metrics import average_precision, mrr, ndcg
from ranking_gam.models.gam import RankingGAM
from ranking_gam.train import make_optimizer

HERE = Path(__file__).parent
ERRORS_CSV = HERE / "equivalence_errors.csv"
ERRORS_CSV.write_text("name,max_abs_error,max_rel_error\n")  # emptied at the start of each session
CASES = ["plain", "nobn", "ctx1", "ctx2", "large", "alt"]
DTYPES = [torch.float64, torch.float32]
TOL = dict(rtol=1e-5, atol=1e-6)


def load_case(name: str) -> dict[str, np.ndarray]:
    with np.load(HERE / "data" / f"legacy_{name}.npz") as f:
        return {k: f[k] for k in f.files}


def build_model(case: dict, prefix: str = "state/", dtype=torch.float64) -> RankingGAM:
    """Model with dropout 0 and the weights stored under `prefix`; sizes and batch norm are inferred from them."""
    state = {k[len(prefix):]: torch.tensor(v, dtype=dtype) for k, v in case.items() if k.startswith(prefix)}
    shapes = {k: v.shape for k, v in state.items() if k.endswith(".weight")}

    def hidden(tower):  # output size of every linear except the last one
        n = sum(k.startswith(f"{tower}.linears.") for k in shapes)
        return tuple(shapes[f"{tower}.linears.{i}.weight"][-1] for i in range(n - 1))

    K = shapes["context_tower.linears.0.weight"][0] if "context_tower.linears.0.weight" in shapes else 0
    settings = dict(activation=getattr(torch, str(case["meta/activation"])),
                    batch_norm_momentum=float(case["meta/batch_norm_momentum"])) if "meta/activation" in case else {}
    model = RankingGAM(
        shapes["item_tower.linears.0.weight"][0], K, hidden_dims=hidden("item_tower"),
        context_hidden_dims=hidden("context_tower") if K else (),
        use_batch_norm="item_tower.norms.0.gamma" in state, dropout=0.0, **settings)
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


def unpack(packed, mask):
    """Document positions from the original's layout, where the valid documents of a list come first (padding is 0)."""
    out = np.zeros_like(packed)
    out[mask] = packed[np.arange(mask.shape[1]) < mask.sum(1, keepdims=True)]
    return out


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
    assert_close(f"{tag}/logits", out.logits, unpack(case[f"{mode}/logits"], case["mask"]), **TOL)
    assert_close(f"{tag}/subscores", out.subscores, unpack(case[f"{mode}/subscores"], case["mask"]), **TOL)
    if "context" in case:
        assert_close(f"{tag}/context_weights", out.context_weights,
                     unpack(case[f"{mode}/context_weights"], case["mask"]), **TOL)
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
    assert expected.keys() == {k for k in state if k.endswith((".mean", ".var"))}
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


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("loss_name", LOSSES)
@pytest.mark.parametrize("name", CASES)
def test_losses_and_gradients(name, loss_name, dtype):
    case = load_case(name)
    model, out = run(case, dtype, "train")
    labels = torch.tensor(case["labels_untied" if loss_name == "list_mle" else "labels"])
    value = LOSSES[loss_name](out.logits, labels)
    tag = f"{name}/{dtype}/loss/{loss_name}"
    assert value.shape == () and value.dtype == dtype
    assert_close(f"{tag}/value", value, case[f"loss/{loss_name}/value"], rtol=1e-4, atol=1e-5)
    if dtype == torch.float32:
        return  # float32 rounding noise alone exceeds the gradient tolerance
    params = dict(model.named_parameters())
    expected = {k[len(f"loss/{loss_name}/grad/"):]: v for k, v in case.items() if k.startswith(f"loss/{loss_name}/grad/")}
    assert expected.keys() == params.keys()
    grads = torch.autograd.grad(value, list(params.values()))
    for (k, _), g in zip(params.items(), grads):
        assert_close(f"{tag}/grad/{k}", g, expected[k], rtol=1e-4, atol=1e-5)


def test_list_mle_ties_match_tf():
    # v0.3.1 draws a new order of the tied documents at every call: one value per order, all equally likely
    case = load_case("list_mle_ties")
    logits, labels = torch.tensor(case["logits"], dtype=torch.float64), torch.tensor(case["labels"])
    calls = 6000
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        values, counts = np.unique([LOSSES["list_mle"](logits, labels).item() for _ in range(calls)], return_counts=True)
        two_lists = [LOSSES["list_mle"](logits.repeat(2, 1), labels.repeat(2, 1)).item() for _ in range(20)]
    assert len(values) == len(case["values"]) == 12
    assert_close("list_mle_ties/values", values, case["values"], rtol=1e-4, atol=1e-5)
    p = 1 / 12
    assert (np.abs(counts - calls * p) < 5 * (calls * p * (1 - p)) ** 0.5).all(), counts
    assert not np.isin(np.round(two_lists, 9), np.round(values, 9)).all()  # each list has its own order


METRICS = {"ndcg": ndcg, "mrr": mrr, "map": average_precision}
METRIC_KEYS = {"metric/" + k for k in ("ndcg_1", "ndcg_5", "ndcg_full", "mrr_5", "mrr_full", "map_5", "map_full")}


@pytest.mark.parametrize("name", ["plain", "large", "alt"])
def test_metrics(name):
    case = load_case(name)
    scores, labels = torch.tensor(case["metric_scores"]), torch.tensor(case["labels"])
    keys = {k for k in case if k.startswith("metric/")}
    assert keys == METRIC_KEYS | ({"metric/mrr_1"} if name == "alt" else set())
    for key in sorted(keys):
        metric, suffix = key[len("metric/"):].split("_")
        value = METRICS[metric](scores, labels, k=None if suffix == "full" else int(suffix))
        assert value.shape == (len(labels),)
        assert_close(f"{name}/{key}", value, case[key], **TOL)


# ---- training: AdaGrad steps on the batches of legacy_training.npz (float32, no padding, dropout 0)
def train_steps(case, prefix, loss_name, lr, steps):
    """Per-step losses, measured before each update, of the PyTorch model trained on the fixture batches."""
    model = build_model(case, prefix, dtype=torch.float32).train()
    optimizer = make_optimizer(model, lr)
    losses = []
    for i in range(steps):
        loss = LOSSES[loss_name](model(torch.tensor(case["x"][i])), torch.tensor(case["labels"][i]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model, np.array(losses)


def test_training_default():
    case = load_case("training")
    _, losses = train_steps(case, "default/state/", "approx_ndcg", 0.05, 5)
    assert_close("training/default/losses", losses, case["default/losses"], rtol=1e-4, atol=0)


def test_training_stable():
    case = load_case("training")
    _, losses = train_steps(case, "stable/state/", "softmax", 0.005, 100)
    assert_close("training/stable/losses", losses, case["stable/losses"], rtol=1e-3, atol=0)


def test_training_seeds_report():
    # chaotic: only reports mean and standard deviation of held-out NDCG@5 (columns: value, empty)
    case = load_case("training")
    values = []
    for s in range(10):
        model, _ = train_steps(case, f"seeds/{s}/state/", "approx_ndcg", 0.05, 100)
        with torch.no_grad():
            scores = model.eval()(torch.tensor(case["x_test"]))
        values.append(ndcg(scores, torch.tensor(case["labels_test"]), k=5).mean().item())
    reference = case["seeds/ndcg_5"].astype(np.float64)
    with ERRORS_CSV.open("a") as f:
        for name, v in (("torch", np.array(values)), ("tf", reference)):
            f.write(f"seeds/ndcg5_{name}_mean,{v.mean():.4f},\nseeds/ndcg5_{name}_std,{v.std(ddof=1):.4f},\n")
    assert np.isfinite(values).all() and np.isfinite(reference).all()


def test_optimizer_settings():
    defaults = make_optimizer(build_model(load_case("plain")), 0.05).defaults
    assert defaults["initial_accumulator_value"] == 0.1 and defaults["eps"] == 1e-7 and defaults["lr"] == 0.05
    assert defaults["weight_decay"] == 0 and defaults["lr_decay"] == 0


@pytest.mark.parametrize("dtype", DTYPES)
def test_shape_function(dtype):
    from ranking_gam.interpretability import shape_function
    case = load_case("plain")
    model = build_model(case, dtype=dtype)
    for j in range(model.num_features):
        assert_close(f"plain/{dtype}/shape_function/{j}", shape_function(model, j, case["grid/x"]),
                     case["grid/subscores"][:, j], **TOL)
