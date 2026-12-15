"""Training, prediction and evaluation of a RankingGAM on RankingDatasets."""
import numpy as np
import torch

from .data import RankingDataset, collate
from .losses import LOSSES
from .metrics import _check_k, ndcg


def make_optimizer(model, lr: float) -> torch.optim.Adagrad:
    """AdaGrad with the Keras defaults; PyTorch's own defaults differ."""
    return torch.optim.Adagrad(model.parameters(), lr=lr, initial_accumulator_value=0.1, eps=1e-7)


def _require_positive(**values: int) -> None:
    for name, value in values.items():
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value}")


def _device(device) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def _check_dataset(model, dataset: RankingDataset, name: str) -> None:
    if dataset.num_features != model.num_features:
        raise ValueError(f"{name}: expected {model.num_features} features, got {dataset.num_features}")
    if dataset.num_context_features != model.num_context_features:
        raise ValueError(f"{name}: context: expected {model.num_context_features} features, "
                         f"got {dataset.num_context_features}")


def _to(batch: dict, device, dtype) -> dict:
    """Move a collated batch to the device; floating tensors take the model's dtype."""
    return {k: None if v is None else v.to(device, dtype) if v.is_floating_point() else v.to(device)
            for k, v in batch.items()}


@torch.no_grad()
def predict(model, dataset: RankingDataset, batch_size: int = 32, device=None) -> np.ndarray:
    """One float32 score per input row, from full lists. Evaluation mode; the previous mode is restored.

    The model is moved to the chosen device and stays there.
    """
    _require_positive(batch_size=batch_size)
    _check_dataset(model, dataset, "dataset")
    device, was_training = _device(device), model.training
    model.to(device).eval()
    dtype = next(model.parameters()).dtype
    scores = np.zeros(dataset.num_rows, dtype=np.float32)
    try:
        for start in range(0, len(dataset), batch_size):
            batch = _to(collate([dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]), device, dtype)
            mask = batch["mask"]
            logits = model(batch["x"], batch["context"], mask)
            scores[batch["rows"][mask].cpu().numpy()] = logits[mask].cpu().numpy()
    finally:
        model.train(was_training)
    return scores


def evaluate(dataset: RankingDataset, scores, metric=ndcg, k: int | None = None, seed: int = 0) -> np.ndarray:
    """One metric value per query, in ONE metric call so tie-breaking permutations are not reused.

    scores: one score per input row of `dataset`, from any ranker (array or list). float32 and float64 are kept
    as they are, because rounding float64 scores to float32 could create ties.
    """
    scores = np.asarray(scores)
    if scores.dtype not in (np.float32, np.float64):
        scores = scores.astype(np.float64)
    if scores.shape != (dataset.num_rows,):
        raise ValueError(f"scores: expected shape ({dataset.num_rows},), got {scores.shape}")
    # pad only labels, scores and mask (never the features), using the dataset's rows grouped by query
    lengths = np.diff(dataset.bounds)
    query = np.repeat(np.arange(len(dataset)), lengths)
    column = np.arange(dataset.num_rows) - dataset.bounds[query]
    shape = (len(dataset), lengths.max())
    mask = torch.zeros(shape, dtype=torch.bool)
    mask[query, column] = True
    labels = torch.full(shape, -1.0)
    labels[query, column] = torch.from_numpy(dataset.y[dataset.order])
    padded = torch.zeros(shape, dtype=torch.float32 if scores.dtype == np.float32 else torch.float64)
    padded[query, column] = torch.from_numpy(scores[dataset.order])
    return metric(padded, labels, mask, k=k, seed=seed).numpy()


def fit(model, train: RankingDataset, valid: RankingDataset, loss: str = "approx_ndcg", lr: float = 0.05,
        batch_size: int = 32, list_size: int = 100, max_steps: int = 15000, eval_every: int = 500,
        patience: int = 10, eval_k: int | None = 5, seed: int = 0, device=None) -> list[dict]:
    """Train with AdaGrad; every `eval_every` steps (and at the last) compute mean validation NDCG@eval_k (None: full list).

    Stops after `patience` evaluations without a strictly higher NDCG, then restores the best weights and leaves
    the model in evaluation mode. Returns one dict per evaluation: step, loss (mean since the previous one),
    valid_ndcg. Queries are drawn from `train` in shuffled passes; lists longer than `list_size` are subsampled
    at every step. Batches wrap across passes, so one batch can contain the same query twice. The model is moved
    to the chosen device and stays there. The global random state of torch and NumPy is left untouched. If fit is
    interrupted or raises, the best weights seen so far are restored, the model is left in evaluation mode and the
    exception propagates.
    """
    _require_positive(batch_size=batch_size, list_size=list_size, max_steps=max_steps, eval_every=eval_every,
                      patience=patience)
    _check_k(eval_k, "eval_k")
    if loss not in LOSSES:
        raise ValueError(f"unknown loss {loss!r}; valid names: {', '.join(LOSSES)}")
    _check_dataset(model, train, "train")
    _check_dataset(model, valid, "valid")
    loss_fn, device = LOSSES[loss], _device(device)
    model.to(device)
    dtype = next(model.parameters()).dtype
    optimizer = make_optimizer(model, lr)
    rng = np.random.default_rng(seed)  # query order and subsampling
    history, best, best_state, stale = [], -np.inf, None, 0
    pool, running = np.empty(0, dtype=np.int64), torch.zeros((), device=device)
    cuda = [device] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=cuda):  # dropout uses its own seeded stream
            torch.manual_seed(seed)
            model.train()
            for step in range(1, max_steps + 1):
                while len(pool) < batch_size:  # batches wrap across passes, so every batch is full
                    pool = np.concatenate([pool, rng.permutation(len(train))])
                ids, pool = pool[:batch_size], pool[batch_size:]
                batch = _to(collate([train[i] for i in ids], list_size, rng), device, dtype)
                value = loss_fn(model(batch["x"], batch["context"], batch["mask"]), batch["labels"], batch["mask"])
                optimizer.zero_grad()
                value.backward()
                optimizer.step()
                running += value.detach()
                if step % eval_every and step != max_steps:
                    continue
                score = evaluate(valid, predict(model, valid, batch_size, device), k=eval_k).mean().item()
                history.append({"step": step, "loss": running.item() / (step - (history[-1]["step"] if history else 0)),
                                "valid_ndcg": score})
                running.zero_()
                if score > best:
                    best, stale = score, 0
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    stale += 1
                    if stale >= patience:
                        break
    finally:  # also on an interruption or an error: best weights so far, evaluation mode
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
    return history
