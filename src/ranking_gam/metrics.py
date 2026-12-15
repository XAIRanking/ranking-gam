"""Per-list ranking metrics transcribed from TF-Ranking v0.3.1 (`metrics_impl.py`).

Every metric is `metric(scores, labels, mask=None, k=None, seed=0) -> [B]` with inputs of shape [B, L].
A document is valid if `mask` is true (when given) and its label is >= 0. Lists without relevant documents score 0.

Evaluate a whole dataset in ONE call. Ties are broken by a random permutation drawn from `seed` at each call, so
separate calls with the same seed reuse the same permutations. Lists labeled [4, 3, 2, 1, 0] with constant scores and
seed 0: expected mean NDCG@1 0.347; measured 0.343 in one call over 2000 lists, 0.325 in batches of 32, 0.200 one list
at a time. `evaluate` in train.py makes the single call for a whole dataset.
"""
import torch
from torch import Tensor


def _sorted_labels(scores: Tensor, labels: Tensor, mask: Tensor | None, seed: int) -> Tensor:
    """Labels ordered by descending score; ties broken by a random permutation per list, padding last (label 0)."""
    valid = labels >= 0 if mask is None else (labels >= 0) & mask
    if not torch.isfinite(scores[valid]).all():
        raise ValueError("scores contain NaN or infinity for valid documents")
    labels = torch.where(valid, labels, 0).to(scores.dtype)
    scores = scores.masked_fill(~valid, -torch.inf)
    # own generator: the global random state is untouched; it lives on the device of the inputs
    generator = torch.Generator(scores.device).manual_seed(seed)
    perm = torch.rand(scores.shape, generator=generator, device=scores.device).argsort(-1)  # one per list
    order = torch.sort(scores.gather(1, perm), dim=-1, descending=True, stable=True).indices
    return labels.gather(1, perm).gather(1, order)


def _check_k(k: int | None, name: str = "k") -> None:
    if k is not None and k < 1:
        raise ValueError(f"{name} must be None or at least 1, got {k}")


def _rank_discount(labels: Tensor) -> Tensor:
    return 1 / torch.log2(torch.arange(2, labels.shape[1] + 2, device=labels.device).to(labels))


def ndcg(scores: Tensor, labels: Tensor, mask: Tensor | None = None, k: int | None = None, seed: int = 0) -> Tensor:
    _check_k(k)
    full = _sorted_labels(scores, labels, mask, seed)
    ranked, ideal = full[:, :k], torch.sort(full, dim=-1, descending=True).values[:, :k]
    discount = _rank_discount(ranked)
    dcg = ((2.0 ** ranked - 1) * discount).sum(-1)
    max_dcg = ((2.0 ** ideal - 1) * discount).sum(-1)
    return torch.where(max_dcg > 0, dcg / torch.where(max_dcg > 0, max_dcg, 1.0), 0.0)


def mrr(scores: Tensor, labels: Tensor, mask: Tensor | None = None, k: int | None = None, seed: int = 0) -> Tensor:
    _check_k(k)
    relevant = (_sorted_labels(scores, labels, mask, seed) >= 1.0)[:, :k]
    ranks = torch.arange(1, relevant.shape[1] + 1, device=relevant.device)
    return (relevant.to(scores.dtype) / ranks).max(-1).values  # the first relevant document has the largest 1 / rank


def average_precision(scores: Tensor, labels: Tensor, mask: Tensor | None = None, k: int | None = None, seed: int = 0) -> Tensor:
    _check_k(k)
    relevant = (_sorted_labels(scores, labels, mask, seed) >= 1.0)[:, :k].to(scores.dtype)
    ranks = torch.arange(1, relevant.shape[1] + 1, device=relevant.device)
    total = relevant.sum(-1)  # relevant documents in the top k, as in v0.3.1
    ap = (relevant.cumsum(-1) / ranks * relevant).sum(-1)
    return torch.where(total > 0, ap / torch.where(total > 0, total, 1.0), 0.0)
