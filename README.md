# ranking_gam

PyTorch port of the TF-Ranking v0.3.1 GAM.

## Reference environment

Legacy TensorFlow environment `tfr_legacy` (Plan A, x86_64 under Rosetta, TensorFlow 2.3.0),
used to extract reference values from the original v0.3.1 source in `..`.

```bash
CONDA_SUBDIR=osx-64 conda create -n tfr_legacy python=3.8 -y
conda env config vars set -n tfr_legacy ROSETTA_ADVERTISE_AVX=1 CONDA_SUBDIR=osx-64 PYTHONDONTWRITEBYTECODE=1
# pip 24.1+ rejects the metadata of tensorflow-serving-api 2.3.0, so pin pip first
conda run -n tfr_legacy python -m pip install "pip<24.1"
conda run -n tfr_legacy pip install "tensorflow==2.3.0" "tensorflow-ranking==0.3.1" \
    "protobuf==3.20.3" "numpy==1.18.5" "tensorflow-serving-api==2.3.0"
```

Notes: the bare Plan A pins (`tensorflow==2.3.0`, `protobuf<3.21`) fail to resolve because pip
picks `tensorflow-serving-api` 2.5.x; the extra pins above fix it. Run everything from the
parent folder `..` so that `tensorflow_ranking` resolves to the local source, not site-packages.

Installed: tensorflow 2.3.0, numpy 1.18.5, protobuf 3.20.3, tensorflow-serving-api 2.3.0.

Import check (from `..`):
`conda run -n tfr_legacy python -c "import platform, tensorflow as tf, tensorflow_ranking as tfr; print(platform.machine(), tf.__version__, tfr.__file__)"`
prints `x86_64 2.3.0 .../ranking-0.3.1/tensorflow_ranking/__init__.py`.
`ROSETTA_ADVERTISE_AVX=1` is visible inside the Python process.

v0.3.1 own tests (from `..`, `conda run -n tfr_legacy python -m <module>`):

| Module | Result |
|---|---|
| `tensorflow_ranking.python.utils_test` | Ran 22, OK (skipped=1) |
| `tensorflow_ranking.python.keras.losses_test` | Ran 42, OK (skipped=2) |
| `tensorflow_ranking.python.keras.metrics_test` | Ran 25, OK (skipped=2) |
| `tensorflow_ranking.python.keras.network_test` | Ran 6, OK (skipped=2) |
| `tensorflow_ranking.python.keras.canned.gam_test` | Ran 9, OK (skipped=1) |

The skips are the `test_session` placeholder ("Not a test.").
