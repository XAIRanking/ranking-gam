"""Grouped towers: `groups` independent small networks evaluated in one pass."""
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class GroupedLinear(nn.Module):
    """Per-group linear layer. [N, groups, in] -> [N, groups, out]; Glorot-uniform weight, zero bias."""

    def __init__(self, groups: int, in_features: int, out_features: int):
        super().__init__()
        bound = math.sqrt(6 / (in_features + out_features))
        self.weight = nn.Parameter(torch.empty(groups, in_features, out_features).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.zeros(groups, out_features))

    def forward(self, x: Tensor) -> Tensor:
        return torch.einsum("ngi,gio->ngo", x, self.weight) + self.bias


class GroupedBatchNorm(nn.Module):
    """Keras-style batch norm per group. [N, groups, features]; statistics over dim 0 (biased variance)."""

    def __init__(self, groups: int, features: int, momentum: float = 0.999, eps: float = 1e-3):
        super().__init__()
        self.momentum, self.eps = momentum, eps
        self.gamma = nn.Parameter(torch.ones(groups, features))
        self.beta = nn.Parameter(torch.zeros(groups, features))
        self.register_buffer("mean", torch.zeros(groups, features))
        self.register_buffer("var", torch.ones(groups, features))

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            mean = x.mean(0)
            var = ((x - mean) ** 2).mean(0)
            with torch.no_grad():  # Keras form: moving - (moving - batch) * (1 - momentum)
                self.mean -= (self.mean - mean) * (1 - self.momentum)
                self.var -= (self.var - var) * (1 - self.momentum)
        else:
            mean, var = self.mean, self.var
        inv = self.gamma / torch.sqrt(var + self.eps)
        return x * inv + (self.beta - mean * inv)


class GroupedTower(nn.Module):
    """[N, groups, in] -> [N, groups, out]. Order: BN, then per hidden layer Linear, BN, activation, dropout; Linear."""

    def __init__(self, groups, in_features, hidden_dims, out_features, activation=torch.relu,
                 use_batch_norm=True, batch_norm_momentum=0.999, dropout=0.5):
        super().__init__()
        self.activation, self.dropout = activation, dropout
        dims = [in_features, *hidden_dims, out_features]
        self.linears = nn.ModuleList(GroupedLinear(groups, a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.norms = nn.ModuleList(
            GroupedBatchNorm(groups, d, batch_norm_momentum) for d in dims[:-1]) if use_batch_norm else nn.ModuleList()

    def forward(self, x: Tensor) -> Tensor:
        if self.norms:
            x = self.norms[0](x)
        for i, linear in enumerate(self.linears[:-1]):
            x = linear(x)
            if self.norms:
                x = self.norms[i + 1](x)
            x = F.dropout(self.activation(x), self.dropout, self.training)
        return self.linears[-1](x)
