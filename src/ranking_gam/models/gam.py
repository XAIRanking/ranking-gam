"""Vectorized RankingGAM matching TF-Ranking v0.3.1 (plus optional pairwise terms)."""
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .subnetworks import GroupedTower


class Components(NamedTuple):
    logits: Tensor                   # [B, L]
    subscores: Tensor                # [B, L, D]
    context_weights: Tensor | None   # [B, L, D]
    pair_scores: Tensor | None       # [B, L, P]


def fill_indices(mask: Tensor) -> Tensor:
    """[B, L] bool -> [B, L] long. Valid slots keep their index; the k-th padded slot takes valid document k mod n."""
    n_valid = mask.sum(1, keepdim=True).clamp(min=1)
    rank = torch.where(mask, mask.cumsum(1), (~mask).cumsum(1)) - 1  # position among its own kind
    valid_first = torch.argsort((~mask).int(), dim=1, stable=True)
    return valid_first.gather(1, rank % n_valid)


class RankingGAM(nn.Module):
    """logits = sum_j w_j(q) f_j(x_j) + sum_(i,j) f_ij(x_i, x_j); x is [B, L, D]."""

    def __init__(self, num_features, num_context_features=0, hidden_dims=(16, 8), context_hidden_dims=(),
                 pairs=(), pair_hidden_dims=(16, 8), activation=torch.relu, use_batch_norm=True,
                 batch_norm_momentum=0.999, dropout=0.5, seed=None):
        super().__init__()
        pairs = tuple((int(i), int(j)) for i, j in pairs)
        if not hidden_dims:
            raise ValueError("hidden_dims must not be empty")
        if num_context_features and not context_hidden_dims:
            raise ValueError("context features need context_hidden_dims")
        if pairs and not pair_hidden_dims:
            raise ValueError("pairs need pair_hidden_dims")
        if len(set(pairs)) != len(pairs) or any(not 0 <= i < j < num_features for i, j in pairs):
            raise ValueError(f"pairs must be unique (i, j) with 0 <= i < j < {num_features}: {pairs}")
        self.num_features, self.num_context_features, self.pairs = num_features, num_context_features, pairs
        kw = dict(activation=activation, use_batch_norm=use_batch_norm,
                  batch_norm_momentum=batch_norm_momentum, dropout=dropout)
        with torch.random.fork_rng(devices=[], enabled=seed is not None):
            if seed is not None:
                torch.manual_seed(seed)
            self.item_tower = GroupedTower(num_features, 1, hidden_dims, 1, **kw)
            self.context_tower = GroupedTower(
                num_context_features, 1, context_hidden_dims, num_features, **kw) if num_context_features else None
            self.pair_tower = GroupedTower(len(pairs), 2, pair_hidden_dims, 1, **kw) if pairs else None
        # saved only with pairs, so that states without pairs keep their keys; _load_from_state_dict checks them
        self.register_buffer("pair_i", torch.tensor([i for i, _ in pairs], dtype=torch.long), persistent=bool(pairs))
        self.register_buffer("pair_j", torch.tensor([j for _, j in pairs], dtype=torch.long), persistent=bool(pairs))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for name in ("pair_i", "pair_j"):
            saved = state_dict.get(prefix + name)
            if saved is not None and not torch.equal(saved.to(getattr(self, name)), getattr(self, name)):
                raise ValueError(f"state_dict was saved with other pairs: {name} is {saved.tolist()}, "
                                 f"this model has pairs {self.pairs}")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def explain_global(self, background, feature_names=None, context_background=None, name=None):
        """InterpretML explanation of the whole model. See ranking_gam.explain.explain_global."""
        from ..explain import explain_global  # interpret-core is optional
        return explain_global(self, background, feature_names, context_background, name)

    def explain_local(self, X, background, y=None, feature_names=None, context=None, context_background=None,
                      name=None):
        """InterpretML explanation of the score of each row of X. See ranking_gam.explain.explain_local."""
        from ..explain import explain_local  # interpret-core is optional
        return explain_local(self, X, background, y, feature_names, context, context_background, name)

    def context_weights(self, context: Tensor) -> Tensor:
        """[N, K] -> [N, D]: softmax over features per context tower, summed over contexts (adds up to K)."""
        return torch.softmax(self.context_tower(context.unsqueeze(-1)), -1).sum(1)

    def forward(self, x, context=None, mask=None) -> Tensor:
        return self.forward_components(x, context, mask).logits

    def forward_components(self, x, context=None, mask=None) -> Components:
        if x.ndim != 3 or x.shape[-1] != self.num_features:
            raise ValueError(f"x: expected {self.num_features} features as [B, L, D], got shape {tuple(x.shape)}")
        B, L, D = x.shape
        K = self.num_context_features
        if context is not None and not K:
            raise ValueError("context given, but the model has no context features")
        if K:
            if context is None:
                raise ValueError("context is required")
            if context.shape[-1] != K:
                raise ValueError(f"context: expected {K} features, got {context.shape[-1]}")
            if context.ndim == 2:  # expand to every document
                context = context.unsqueeze(1).expand(B, L, K)
        if mask is None:
            mask = torch.ones(B, L, dtype=torch.bool, device=x.device)
        idx = fill_indices(mask).unsqueeze(-1)
        xf = x.gather(1, idx.expand(B, L, D)).reshape(B * L, D)

        subscores = self.item_tower(xf.unsqueeze(-1)).squeeze(-1)
        weights = None
        if K:
            weights = self.context_weights(context.gather(1, idx.expand(B, L, K)).reshape(B * L, K))
        logits = subscores.sum(-1) if weights is None else (weights * subscores).sum(-1)
        pair_scores = None
        if self.pair_tower is not None:
            pair_scores = self.pair_tower(torch.stack([xf[:, self.pair_i], xf[:, self.pair_j]], -1)).squeeze(-1)
            logits = logits + pair_scores.sum(-1)

        def clean(t):  # [B * L, ...] -> [B, L, ...] with padded entries set to 0
            if t is None:
                return None
            t = t.reshape(B, L, *t.shape[1:])
            return torch.where(mask.reshape(B, L, *[1] * (t.ndim - 2)), t, 0.0)

        return Components(clean(logits), clean(subscores), clean(weights), clean(pair_scores))
