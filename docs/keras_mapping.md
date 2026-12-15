# Keras to PyTorch mapping (TF-Ranking v0.3.1, TensorFlow 2.3.0)

Source paths are relative to the parent folder (`tensorflow_ranking/python/...`) unless marked `TF`
(`<site-packages>/tensorflow/python/...` of the `tfr_legacy` environment).

## Contradictions with the spec

None found. Every internal the spec relies on was confirmed by `check_keras_internals()` in
`tests/legacy_tf_runner.py` (results below). Two details the spec leaves implicit:

- ListMLE shuffles tied labels with a fresh random draw on every call, so two calls with tied labels
  differ. Fixtures therefore use `labels_untied` for `list_mle` (as the spec says).
- The moving averages are updated as `var - (var - batch) * (1 - momentum)`, not `momentum * var + (1 - momentum) * batch`.
  Use the first form in PyTorch to stay within rounding of Keras.

## Symbols

| Keras symbol | Source | PyTorch counterpart | Shapes |
|---|---|---|---|
| `_make_tower_layers` (BN, then per hidden layer Dense, BN, Activation, optional Dropout, then final Dense) | `keras/canned/gam.py:29-67` | `GroupedTower` | list of layers per feature |
| `if dropout:` (0 and `None` add no Dropout layer) | `gam.py:64` | `dropout=0` builds no dropout module | - |
| `tf.keras.layers.Dense` kernel, bias | `gam.py:59,66` | `GroupedLinear.weight`, `.bias` (`item_tower.linears.{i}.*`) | kernel `[in, out]` per feature, stacked to `[D, in, out]`; bias `[D, out]` |
| `BatchNormalization` gamma, beta, moving_mean, moving_variance | `gam.py:57,62` | `GroupedBatchNorm.gamma`, `.beta`, buffers `.mean`, `.var` (`...norms.{i}.*`) | `[D, features]` |
| `_per_example_feature_layers[name]` | `gam.py:146` | `RankingGAM.item_tower` (groups = D) | out features 1 |
| `_per_context_feature_layers[name]` | `gam.py:136` | `RankingGAM.context_tower` (groups = K) | out features D |
| feature order `sorted(...)` | `gam.py:167-168` | stacking order (feature index = name order) | - |
| `tf.keras.layers.Softmax()` over the context tower output | `gam.py:201` | softmax over D | `[N, D]` |
| `Add()` of context weights | `gam.py:212-214` | sum over K, weights add up to K | `[N, D]` |
| `backend.sum(sub_logits * sub_weights, -1)` / `Add()` without context | `gam.py:211-218` | `(w * f).sum(-1)` / `f.sum(-1)` | `[N]` |
| `padded_nd_indices`, `_circular_indices` (padded slot k takes valid document `k mod n`; `n = 0` uses index 0) | `utils.py:288-372` | `fill_indices` | `[B, L]` |
| `compute_logits`: gather features, expand context to every document, score `B*L` rows, `tf.where(nd_mask, logits, 0)` | `keras/network.py:218-244` | `forward_components` | `[B*L, ...]` then `[B, L]` |
| `tfr.keras.losses.get("<key>_loss", reduction=SUM_OVER_BATCH_SIZE)` | `keras/losses.py:47-101` | `LOSSES[...]` | see divisors below |
| `losses_impl._EPSILON = 1e-10` (padded softmax/ListMLE logits become `log(1e-10)`) | `losses_impl.py:31,639` | constant in `losses.py` | - |
| `metrics_impl.NDCGMetric`, `MRRMetric`, `MeanAveragePrecisionMetric` (`compute` returns `[B, 1]` and weights) | `metrics_impl.py:201,284,324` | `ndcg`, `mrr`, `average_precision` | `[B]` |
| gain `2^l - 1`, discount `log 2 / log1p(rank)` | `metrics_impl.py:30-32` | metrics | - |

## Confirmed internals (runner output)

1. **Loss reduction.** `SUM_OVER_BATCH_SIZE` equals `sum(unreduced) / unreduced.size`, zeros included. Unreduced shapes on B=3, L=4:

   | Loss | Unreduced shape | Divisor |
   |---|---|---|
   | `approx_ndcg` | `[B, 1]` | B |
   | `softmax` (per-list loss times label sum) | `[B]` | B |
   | `list_mle` | `[B, 1]` | B |
   | `pairwise_logistic` (summed over the second document of the pair) | `[B, L]` | B*L |
   | `mean_squared` | `[B, L]` | B*L |

2. **Batch norm.** `epsilon == 1e-3` for `momentum=0.999`. After one training call on `[64, 3]` input the moving variance equals
   `0.999 + 0.001 * np.var(x, axis=0)` (biased, `ddof=0`) within `1e-6`, and differs from the unbiased version by more than `1e-6`.
   Rank-2 input never takes the fused path (`TF normalization.py:318-329`), so training uses `nn.moments` (`reduce_mean` of
   `squared_difference`, i.e. biased variance, `TF nn_impl.py:1313-1319`) and the update is `var - (var - batch) * 0.001`
   (`TF normalization.py:480-490`).
3. **Batch-norm arithmetic form** (`TF ops/nn_impl.py:1536-1542`, `batch_normalization`), used in training and inference:

   ```python
   inv = rsqrt(variance + epsilon)
   inv *= scale                       # gamma
   return x * inv + (offset - mean * inv)   # offset = beta
   ```

   The runner checks both modes against this form with numpy (`atol=1e-5`).
4. **AdaGrad.** Defaults `initial_accumulator_value=0.1`, `epsilon=1e-7` (`TF keras/optimizer_v2/adagrad.py:64-65`).
   Epsilon is added outside the square root: `var -= lr * g / (sqrt(acc) + eps)` with `acc = 0.1 + g^2` (checked with `epsilon=0.5`,
   where the two forms differ by more than `1e-3`). PyTorch's `Adagrad(initial_accumulator_value=0.1, eps=1e-7)` has the same form.
5. **Dense.** Kernel initializer is `GlorotUniform`, bias initializer `Zeros`; a built layer has a zero bias and a kernel bounded by
   `sqrt(6 / (in + out))`.
6. **Towers.** Layers are built lazily on the first call. The runner calls the network once in inference mode (which changes
   nothing) before collecting variables. With `dropout=0` (or `None`) no `Dropout` layer exists; the runner asserts this.

## Fixture conventions

- Weight keys `state/<name>` use the PyTorch `state_dict` names. Norm index 0 is the input batch norm (1 feature); norm `i >= 1`
  follows hidden linear `i - 1`. `nobn` has no `norms` keys.
- `state_after/*` holds only the moving statistics (`.mean`, `.var`) after one training-mode `network(...)` call.
- `eval/context_weights`, `train/context_weights` and `context` exist only when K > 0.
- Gradients are stored for trainable tensors only (`weight`, `bias`, `gamma`, `beta`); they are taken in training mode with the
  weights restored from `state/*` first. Every measurement restores `state/*` and verifies the restore is exact.
- `labels_untied` is `perm / (n - 1) * 4`; it is 0 for a one-document list and -1 everywhere for the empty list.
- `legacy_training.npz`: `x` is `[steps, B, L, D] = [100, 16, 20, 5]`; step `i` uses batch `i`; losses are measured before the update.
  `default/state` and `stable/state` are the same initial weights. `seeds/{s}/state` is the initial state of the network built
  with `tf.random.set_seed(s)`; `default` and `stable` use seed 100.
