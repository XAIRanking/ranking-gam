# ranking_gam

PyTorch port of `GAMRankingNetwork` from TF-Ranking v0.3.1, the generalized additive model for ranking of
Zhuang et al. (arXiv:2005.02553). Each feature has its own small network. The scores of the features are summed
into one score per document. Optional context features weight the feature networks per query. Optional pairwise
terms are an extension of this package, not part of v0.3.1.

## Install

With conda, from the root of this repository:

```bash
conda env create -f environment.yml    # creates the environment "ranking_gam" (Python 3.12) and installs the package
conda activate ranking_gam
```

Or with pip, in any Python 3.12+ environment:

```bash
pip install -e .              # torch, numpy, pandas, scikit-learn, matplotlib
pip install -e ".[explain]"   # adds interpret-core, for explain_global and explain_local
pip install -e ".[test]"      # adds pytest
```

## Quick start

[`example/ranking_gam_example.ipynb`](example/ranking_gam_example.ipynb) builds a synthetic dataset, trains a model
and explains it. No downloads are needed:

```bash
pip install jupyter    # only after a pip install: environment.yml already includes it
jupyter notebook example/ranking_gam_example.ipynb
```

## Example

The block below loads three LibSVM files with qid fields (`train.txt`, `vali.txt`, `test.txt`), trains a model,
and writes one score per row of `test.txt`.

```python
import numpy as np

from ranking_gam import RankingGAM, evaluate, fit, from_libsvm, predict

train = from_libsvm("train.txt")
valid = from_libsvm("vali.txt", n_features=train.num_features)
test = from_libsvm("test.txt", n_features=train.num_features)

model = RankingGAM(num_features=train.num_features, seed=0)
fit(model, train, valid)  # restores the weights with the best validation NDCG@5
scores = predict(model, test)
np.savetxt("test_scores.txt", scores)  # one score per row of test.txt, in file order

print(f"test NDCG@5: {evaluate(test, scores, k=5).mean():.4f}")
```

## Input rules

- Every line of a LibSVM file needs a qid. Feature indices are 1-based unless `zero_based=True` is passed.
- On each line, feature indices must be sorted and unique, and qids must be integers. scikit-learn rejects the rest.
- Each qid is one list. Rows of a list keep their input order, and queries may be interleaved in the file.
- Every feature must be a finite number. NaN and infinity raise an error, so impute missing values first.
- Labels must be finite and >= 0. A label of -1 (unjudged) raises an error. Remove those rows or relabel them first.
- A dataset needs at least one row. Predictions are float32, one per input row.
- `from_pandas(df, label, qid, features, context=())` builds a dataset from DataFrame columns.

## Feature scaling

The package does not preprocess features. The input batch norm fixes the scale, not heavy tails. A heavy-tailed
feature can cripple the model without any error. Tree rankers do not change under monotone transforms, so a
comparison on raw MSLR-like features can understate the GAM.

Synthetic check, one seed: 1,500 training queries, 6 features, one relevant log-normal feature, default `fit`.
Best validation NDCG@5 with raw sigma 3 was 0.755, and 0.964 after `log1p`. With sigma 1.5 it was 0.952 raw and
0.964 after `log1p`. This was not tested on real MSLR data.

Apply `sign(x) * log1p(|x|)` to every feature of every split (train, validation and test) before building the
datasets. Report the choice with the results.

## Model and training

`RankingGAM(num_features, num_context_features=0, hidden_dims=(16, 8), context_hidden_dims=(), pairs=(),
pair_hidden_dims=(16, 8), activation=torch.relu, use_batch_norm=True, batch_norm_momentum=0.999, dropout=0.5,
seed=None)`. Context features need `context_hidden_dims`. The default activation is ReLU.

`fit(model, train, valid, loss="approx_ndcg", lr=0.05, batch_size=32, list_size=100, max_steps=15000,
eval_every=500, patience=10, eval_k=5, seed=0, device=None)`:

- Optimizer: AdaGrad with the Keras defaults (initial accumulator 0.1, epsilon 1e-7).
- Every `eval_every` steps it computes the mean validation NDCG@`eval_k` (`None` means the full list).
- It stops after `patience` evaluations without a strictly higher value, then restores the best weights.
- If it is interrupted or raises, it also restores the best weights so far (when there are any), sets evaluation
  mode and re-raises.
- Calling `fit` again on a fitted model restarts AdaGrad and ignores the earlier best score, so it can return a
  slightly worse model.
- It returns one dict per evaluation: `step`, `loss` (mean since the previous evaluation) and `valid_ndcg`.
- Losses: `approx_ndcg`, `softmax`, `pairwise_logistic`, `list_mle` and `mean_squared`.
- Lists longer than `list_size` get a random sample of `list_size` rows at every step.
- Batches wrap across passes over the data, so one batch can contain the same list twice.
- `device` defaults to CUDA when it is available. The CUDA code paths were never run (see Not verified).

Other points:

- `list_mle` is random when labels are tied: each call draws a new order of the tied documents. `fit` seeds this
  draw, so runs with the same `seed` are reproducible on CPU. Reproducible weights also need `RankingGAM(seed=...)`.
- With the default `batch_norm_momentum=0.999`, the batch-norm moving averages need a few thousand steps to settle.
  For short experiments, lower `batch_norm_momentum`.
- Interactions (`pairs`) are an extension. Report a model with pairs as a separate variant, not as the paper's model.
- `interpretability.py` has `get_feature_contributions`, `get_context_weights`, `shape_function`,
  `pair_shape_function`, `effective_range`, `permutation_importance` and `make_grid` (a grid of feature values).
  `visualization.py` plots their outputs. `permutation_importance` runs one full `predict` per feature.
- Interpretability functions are imported from their modules, not from the package root:

```python
import matplotlib.pyplot as plt

from ranking_gam.interpretability import make_grid, shape_function
from ranking_gam.visualization import plot_shape_function

grid = make_grid(train.X[:, 0])  # train is the dataset from the example above
plot_shape_function(grid, shape_function(model, 0, grid))
plt.savefig("feature0.png")
```

- To save and reload a model, keep the constructor arguments next to the `state_dict`:

```python
import torch

config = dict(num_features=train.num_features, seed=0)  # the arguments the fitted model was built with
torch.save({"config": config, "state": model.state_dict()}, "model.pt")

saved = torch.load("model.pt")
reloaded = RankingGAM(**saved["config"])
reloaded.load_state_dict(saved["state"])
assert np.array_equal(predict(reloaded, test), scores)  # same scores as the fitted model
```

  If `config` holds a function, for example `activation=torch.tanh`, pass `weights_only=False` to `torch.load`.
  Do this only for files you trust.

  Loading raises an error when the saved pairs differ from the model's pairs. Other arguments, for example
  `activation`, are not checked.

## Explanations

`explain_global` and `explain_local` follow the interface of the
[EBM of InterpretML](https://interpret.ml/docs/index.html), which also draws the plots. They need the `explain` extra.

```python
from interpret import show

show(model.explain_global(train.X))                              # importances, curve of each feature and pair
show(model.explain_local(test.X[:5], train.X, y=test.y[:5]))     # contribution of each term to each score
```

- A term is a feature (weighted by its context weight, if any) or a pair.
- The second argument of `explain_local`, and the first of `explain_global`, is the `background`: 0 is its average
  document and the intercept is its mean score. For each document, contributions and intercept add up to the score.
- With context features, pass `context_background` (and `context` for `explain_local`). The global curves are then
  drawn with the mean context weight of the background.
- `feature_names` sets the names to show, one per feature.
- `y` is only displayed. `show` also lists its difference from the score (`Resid`), which has no meaning for a ranker.

## Evaluation and fair comparison

- `predict(model, dataset)` scores the full lists in evaluation mode and returns one float32 score per input row.
- `evaluate(dataset, scores, metric=ndcg, k=None, seed=0)` returns one value per query.
- Pass the scores of the whole dataset to `evaluate` in one call. Ties are broken by a random permutation drawn
  per call. Calling `evaluate` or the functions in `metrics.py` query by query reuses the same tie permutation
  for queries of the same length, which biases rankers that produce tied scores.
- To compare rankers, export each ranker's scores for the same file, then evaluate all of them with `evaluate`
  on the whole dataset.
- Queries without a relevant document score 0 here. LightGBM counts them as 1 (confirmed with LightGBM
  4.3.0.99: NDCG@5 is 1.0 for them), so its NDCG will not match this package on such queries.

## Deliberate differences from v0.3.1

1. **Non-contiguous masks.** The original returns scores packed to the front, so mask `[0, 1, 0, 1]` yields logits for documents 1 and 3 at positions 0 and 1. The port keeps every score at its own position. Results are identical when padding is at the end, the only case its pipeline produces.
2. **Padded items when ranking.** The original places them at `min - 1e-6`, which float32 rounds away for large scores and creates ties. The port always ranks them last.
3. **Context features without hidden layers.** The original silently applies a softmax to a single number, giving constant weights. The port raises an error.
4. **Ties** use a different random generator: in ListMLE (a fresh order at every call, as in the original) and in the metrics (a seeded permutation).
5. **Extreme logits in ListMLE.** The original can return `-inf` when the logits of a list spread over more than 87 and the lowest ones are ranked last (float32 underflow); the port stays finite.
6. **One item feature with context.** The original fails; the port runs.
7. **Default activation.** In the original, `activation=None` means no activation; the port defaults to ReLU, the value the paper and the library's example use.

## Verification

Test suite, in the `ranking_gam_pt` conda environment: `pytest -q -W error` gives `287 passed, 2 skipped`.
The 2 skipped tests are CUDA tests, skipped because this machine has no GPU.

Equivalence with v0.3.1. The reference values come from `tests/legacy_tf_runner.py`, which runs the original
`GAMRankingNetwork` in TensorFlow 2.3.0 with tensorflow-ranking 0.3.1 (see Reference environment). The tests compare
outputs, losses, gradients, metrics, batch-norm statistics and training losses with these values. Tolerances are
`|a - e| <= atol + rtol * |e|`.

Error table, from `tests/equivalence_errors.csv` after a full run (one row per test array, grouped here).
Columns:

- Max abs: largest `|a - e|`.
- Max rel: largest `|a - e| / max(|e|, atol)`, as written to the CSV. It is large where `e` is near zero.
- Max share: largest `|a - e| / (atol + rtol * |e|)`, element by element. A share below 1 passes. This
  column is not in the CSV. It was computed by re-running a copy of the test module kept outside the repository.

| Group | Tolerance (rtol, atol) | float64 max abs | float64 max rel | float64 max share | float32 max abs | float32 max rel | float32 max share |
|---|---|---|---|---|---|---|---|
| Logits | 1e-5, 1e-6 | 2.73e-07 | 5.76e-08 | 0.005 | 3.81e-06 | 7.44e-05 | 0.317 |
| Sub-scores | 1e-5, 1e-6 | 2.14e-07 | 5.92e-08 | 0.005 | 1.43e-06 | 1.58e-03 | 0.448 |
| Context weights | 1e-5, 1e-6 | 2.94e-08 | 5.67e-08 | 0.004 | 5.96e-08 | 2.84e-07 | 0.016 |
| Shape grids | 1e-5, 1e-6 | 1.19e-07 | 5.92e-08 | 0.005 | 9.54e-07 | 8.82e-05 | 0.251 |
| Batch-norm statistics | 1e-5, 1e-6 | 1.38e-07 | 5.88e-08 | 0.005 | 1.19e-07 | 1.19e-02 | 0.012 |
| Loss values | 1e-4, 1e-5 | 2.69e-06 | 1.08e-07 | 0.001 | 3.81e-06 | 2.52e-07 | 0.003 |
| Gradients | 1e-4, 1e-5 | 2.72e-06 | 2.53e-02 | 0.026 | n/a | n/a | n/a |
| Metrics | 1e-5, 1e-6 | n/a | n/a | n/a | 5.96e-08 | 1.39e-07 | 0.011 |
| Training losses | 1e-4 / 1e-3 (default / stable) | n/a | n/a | n/a | 1.53e-05 | 1.89e-07 | 0.001 |

Notes on the table:

- Gradients are compared in float64 only. Float32 rounding noise alone reaches five times the gradient tolerance.
- Metrics and training losses use float32 inputs only.
- The largest share is 0.448 (float32, sub-scores of the `alt` case in training mode). The largest float64 share is
  0.026 (approx-NDCG gradient of `item_tower.linears.0.weight`, `alt` case). Both are inside the tolerance.
- Batch-norm statistics are checked after one training step. The training losses use 5 AdaGrad steps (default
  setup) and 100 steps (stable setup, softmax loss, rate 0.005).
- Shape grids include the `shape_function` checks of the interpretability module.

10-seed NDCG@5 on held-out data, default setup (approx-NDCG, AdaGrad rate 0.05, 100 steps, dropout 0). Both
implementations start from the same TF initial weights and see the same 100 batches of 16 lists of 20 documents.
NDCG@5 is computed on 64 held-out lists of 20 documents.

| Implementation | Mean NDCG@5 | Sample standard deviation (ddof=1) |
|---|---|---|
| PyTorch (this package) | 0.8682 | 0.0455 |
| TensorFlow v0.3.1 | 0.8629 | 0.0518 |

This comparison has no pass threshold. Long default training runs are chaotic: two arithmetically equivalent
PyTorch versions of the same model differed by more than 1e-3, often within 10 to 70 steps (9 to 68 measured over
10 seeds). Per-seed values differ by
up to about 0.02 between the two implementations, so only the means and spreads are reported.

The 10-seed comparison runs a plain training loop in the tests, not the public `fit`.

Not verified:

- CUDA. The code paths exist, but no GPU was available.
- Dropout above 0 against TensorFlow, step by step. The random streams differ, so it is compared only through the
  final metrics (see Comparison on MSLR-WEB10K).
- Long training runs step by step against TensorFlow (see the 10-seed table).
- Interactions. v0.3.1 has no counterpart, so they are tested on their own, not against a reference.

## Comparison on MSLR-WEB10K

The original v0.3.1 network and this port, trained on MSLR-WEB10K (one split: 6000 train and 2000 test queries).
Both start from the same TensorFlow initial weights and see the same 15,000 batches of 32 lists of 100 documents,
with `sign(x) * log1p(|x|)` features and the settings of the v0.3.1 GAM example (hidden sizes 16 and 8, dropout 0.5,
batch-norm momentum 0.999, approx-NDCG, AdaGrad rate 0.05). The models after the last step are scored on test.

| Metric | TF-Ranking v0.3.1, mean (std) | This package, mean (std) | Difference of means |
|---|---|---|---|
| NDCG@5 | 0.3943 (0.0017) | 0.3937 (0.0021) | 0.0006 |
| NDCG@10 | 0.4128 (0.0009) | 0.4126 (0.0024) | 0.0003 |

Three seeds each; the largest difference for a single seed is 0.0018. Queries without a relevant document score 0.
The TensorFlow side uses the original network, loss and optimizer in a plain training loop, not the original Estimator
pipeline, and lists longer than 100 are randomly sampled. Reproduce it with `tests/web10k_compare.py` (see its
docstring).

## Benchmark

`tests/benchmark.py` compares the vectorized item towers with a looped version. The looped version has one
single-group tower per feature and lives only in the benchmark file. Run it with `python tests/benchmark.py`.
Defaults: 136 features, 32 lists of 100 documents, hidden sizes 16 and 8, batch norm on, 20 timed runs after 3
warm-ups, dropout 0, training mode, CPU.

Output of the run reported here (macOS 27.2.1, arm64, Python 3.12.16, torch 2.15.0, 4 threads from
`torch.get_num_threads()`, CPU):

| Variant | Forward (ms) | Backward (ms) | Peak memory (MB) | Peak minus baseline (MB) |
|---|---:|---:|---:|---:|
| Looped | 74.35 | 138.52 | 462.5 | 157.7 |
| Vectorized | 19.64 | 51.26 | 555.4 | 254.7 |

Looped / vectorized: forward 3.79x, backward 2.70x, peak 0.83x, peak minus baseline 0.62x.

How the table was measured:

- Times are medians of 20 runs after 3 warm-ups. Forward and backward are timed separately, in training mode, with dropout 0.
- Before timing, both towers must give outputs equal within 1e-5 in evaluation mode. This run had a maximum difference of 0.
- Peak memory comes from a fresh process per variant that runs one forward and one backward pass. The column "Peak memory" is
  `ru_maxrss` (the process high-water mark, including Python and torch). The last column subtracts the value measured
  just before the first forward pass. If the pass stays below an earlier peak, that difference is 0.
- The run shared the machine with an unrelated process (`python -m benchmark.run --hours 2`) that used about 3 CPU cores
  while the benchmark ran. Rerun `python tests/benchmark.py` on an idle machine before quoting these times.

## Benchmark on LTR datasets

[`ltr_benchmark/`](ltr_benchmark/run.py) runs a hyperparameter search of RankingGAM (Optuna, TPE) on MQ2007, MQ2008,
MSLR-WEB10K and Yahoo, with the same metrics and CSV layout as the ILMART benchmark: NDCG@5/10/15, MRR and RBP@10
(p=0.8, labels divided by the maximum label) on train, valid and test for **every** trial. Trials are ranked by valid
NDCG@10.

```bash
pip install -e ".[benchmark,test]"
python -m pytest ltr_benchmark/tests                              # tests
python -m ltr_benchmark.check_steps                               # are MAX_STEPS training steps enough?
caffeinate -i python -m ltr_benchmark.run --hours 2 --device gpu  # all datasets, 2 hours each
```

- Data are read from `--data` (default `/Users/jacons/repository/XAIRanking/data/datasets/<dataset>/{train,valid,test}.txt`).
- Output in `results/`: `{dataset}_gridsearch.csv` (one row per trial) and `{dataset}.db` (Optuna storage).
- **Stop and resume:** stop with Ctrl-C and run the same command again. To restart a dataset, delete its `.db` and CSV.
- **Memory:** the run stops by itself (exit status 3) before the machine swaps: more than 8 GB used by the process,
  less than 30% of the system memory free, or swap growing. Run the same command again to resume.
- Choices to report with the results: every feature is transformed with `sign(x) * log1p(|x|)`; at most 3000 training
  steps per trial (early stopping on valid NDCG@10); batch 32 and lists of 100; no pairwise terms (ILMART uses
  interactions); queries without a relevant document count 1 in NDCG, as in ILMART and unlike `ranking_gam.evaluate`.
- ILMART was run for 2 hours per dataset on the CPU, this benchmark uses the Apple GPU for the same time.
- Results are explored in [`ltr_benchmark/plots.ipynb`](ltr_benchmark/plots.ipynb).

## Reference environment

Legacy TensorFlow environment `tfr_legacy` (x86_64 under Rosetta, TensorFlow 2.3.0), used to extract reference
values from the original source, which is not part of this repository. Get it with
`git clone --branch v0.3.1 --depth 1 https://github.com/tensorflow/ranking.git` and regenerate the values with
`conda run -n tfr_legacy python tests/legacy_tf_runner.py --tf-src <that folder> --out tests/data`.

```bash
CONDA_SUBDIR=osx-64 conda create -n tfr_legacy python=3.8 -y
conda env config vars set -n tfr_legacy ROSETTA_ADVERTISE_AVX=1 CONDA_SUBDIR=osx-64 PYTHONDONTWRITEBYTECODE=1
# pip 24.1+ rejects the metadata of tensorflow-serving-api 2.3.0, so pin pip first
conda run -n tfr_legacy python -m pip install "pip<24.1"
conda run -n tfr_legacy pip install "tensorflow==2.3.0" "tensorflow-ranking==0.3.1" \
    "protobuf==3.20.3" "numpy==1.18.5" "tensorflow-serving-api==2.3.0"
```

Notes: the bare pins (`tensorflow==2.3.0`, `protobuf<3.21`) fail to resolve because pip
picks `tensorflow-serving-api` 2.5.x; the extra pins above fix it. The commands below run from the folder of the v0.3.1
source, so that `tensorflow_ranking` resolves to it, not to site-packages.

Installed: tensorflow 2.3.0, numpy 1.18.5, protobuf 3.20.3, tensorflow-serving-api 2.3.0.

Import check (from the v0.3.1 folder):
`conda run -n tfr_legacy python -c "import platform, tensorflow as tf, tensorflow_ranking as tfr; print(platform.machine(), tf.__version__, tfr.__file__)"`
prints `x86_64 2.3.0 <that folder>/tensorflow_ranking/__init__.py`.
`ROSETTA_ADVERTISE_AVX=1` is visible inside the Python process.

v0.3.1 own tests (from that folder, `conda run -n tfr_legacy python -m <module>`):

| Module | Result |
|---|---|
| `tensorflow_ranking.python.utils_test` | Ran 22, OK (skipped=1) |
| `tensorflow_ranking.python.keras.losses_test` | Ran 42, OK (skipped=2) |
| `tensorflow_ranking.python.keras.metrics_test` | Ran 25, OK (skipped=2) |
| `tensorflow_ranking.python.keras.network_test` | Ran 6, OK (skipped=2) |
| `tensorflow_ranking.python.keras.canned.gam_test` | Ran 9, OK (skipped=1) |

The skips are the `test_session` placeholder ("Not a test.").
