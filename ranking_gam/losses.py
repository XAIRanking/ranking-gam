"""Ranking losses transcribed from TF-Ranking v0.3.1 (`losses_impl.py`), reduced like Keras SUM_OVER_BATCH_SIZE.

Every loss is `loss(logits, labels, mask=None) -> scalar` with logits and labels of shape [B, L].
A document is valid if `mask` is true (when given) and its label is >= 0.
"""
import math

import torch
from torch import Tensor
import torch.nn.functional as F

LOG_EPSILON = math.log(1e-10)  # logit of padded documents in softmax and ListMLE


def _prepare(logits: Tensor, labels: Tensor, mask: Tensor | None):
    """Return (labels cast to the logits dtype, is_valid)."""
    labels = labels.to(logits.dtype)
    valid = labels >= 0
    return labels, valid if mask is None else valid & mask


def approx_ndcg(logits: Tensor, labels: Tensor, mask: Tensor | None = None) -> Tensor:
    labels, valid = _prepare(logits, labels, mask)
    labels = torch.where(valid, labels, 0.0)
    logits = torch.where(valid, logits, logits.min(-1, keepdim=True).values - 1000.0)
    ranks = torch.sigmoid(10.0 * (logits.unsqueeze(1) - logits.unsqueeze(2))).sum(-1) + 0.5
    dcg = ((2.0 ** labels - 1) / torch.log1p(ranks)).sum(-1)
    ideal = torch.sort(labels, descending=True).values
    max_dcg = ((2.0 ** ideal - 1) / torch.log1p(torch.arange(1, labels.shape[1] + 1).to(labels))).sum(-1)
    # lists without relevant documents have max_dcg 0 and contribute 0, but still count in B
    ndcg = torch.where(max_dcg > 0, dcg / torch.where(max_dcg > 0, max_dcg, 1.0), 0.0)
    return -ndcg.sum() / len(ndcg)


def softmax(logits: Tensor, labels: Tensor, mask: Tensor | None = None) -> Tensor:
    labels, valid = _prepare(logits, labels, mask)
    labels = torch.where(valid, labels, 0.0)
    logits = torch.where(valid, logits, LOG_EPSILON)
    label_sum = labels.sum(-1)
    targets = labels / torch.where(label_sum > 0, label_sum, 1.0).unsqueeze(-1)
    cross_entropy = -(targets * F.log_softmax(logits, -1)).sum(-1)
    return (cross_entropy * label_sum).sum() / len(label_sum)


def pairwise_logistic(logits: Tensor, labels: Tensor, mask: Tensor | None = None) -> Tensor:
    labels, valid = _prepare(logits, labels, mask)
    pair_valid = valid.unsqueeze(2) & valid.unsqueeze(1)
    weights = ((labels.unsqueeze(2) > labels.unsqueeze(1)) & pair_valid).to(logits.dtype)  # constant
    x = logits.unsqueeze(2) - logits.unsqueeze(1)
    # literal v0.3.1 formula: unlike softplus(-x), its gradient is 0 at ties
    return (weights * (F.relu(-x) + torch.log1p(torch.exp(-x.abs())))).sum() / labels.numel()


def list_mle(logits: Tensor, labels: Tensor, mask: Tensor | None = None) -> Tensor:
    """Random when labels are tied: each call draws a new order of the tied documents from the global torch generator."""
    labels, valid = _prepare(logits, labels, mask)
    perm = torch.rand(labels.shape, device=labels.device).argsort(-1)  # one per list
    labels = torch.where(valid, labels, -1.0).gather(1, perm)
    logits = torch.where(valid, logits, LOG_EPSILON).gather(1, perm)
    order = torch.sort(labels, descending=True, stable=True).indices  # padding last
    logits = logits.gather(1, order)
    # log of the reverse cumulative sum of exp(logits), minus the logits; padded terms stay in the sum
    tail = torch.logcumsumexp(logits.flip(1), 1).flip(1)
    return (tail - logits).sum() / len(logits)


def mean_squared(logits: Tensor, labels: Tensor, mask: Tensor | None = None) -> Tensor:
    labels, valid = _prepare(logits, labels, mask)
    return torch.where(valid, (labels - logits) ** 2, 0.0).sum() / labels.numel()


LOSSES = {f.__name__: f for f in (approx_ndcg, softmax, pairwise_logistic, list_mle, mean_squared)}
