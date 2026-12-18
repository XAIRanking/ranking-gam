"""
Hyperparameter search of RankingGAM on the LTR datasets, one resumable Optuna study per dataset.

    python -m benchmark.run --datasets mq2008 yahoo --hours 2 --device gpu

Trials are stored in RESULTS/{key}.db (../data/beachmark_results/query-split/ranking-gam); the CSV {key}_gridsearch.csv is written when the time budget of the
dataset is spent. Run the same command again to resume; delete the .db and the CSV to restart a dataset.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.datasets import load_svmlight_files

from ranking_gam import RankingDataset
from . import guard, search

DATASETS = {"mq2007": "MQ2007", "mq2008": "MQ2008", "web10k": "MSLR-WEB10K", "yahoo": "Yahoo"}
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / "datasets"
RESULTS = Path(__file__).resolve().parents[2] / "data" / "beachmark_results" / "query-split" / "ranking-gam"
TRANSFORM = "signlog1p"  # applied to every feature of every split, as the README of ranking_gam recommends
PARAMS = ["hidden_dims", "learning_rate", "dropout", "batch_norm_momentum", "loss", "batch_size", "list_size",
          "transform"]
METRICS = [f"{s}_{m}" for s in ("train", "valid", "test") for m in ("ndcg5", "ndcg10", "ndcg15", "mrr", "rbp10")]
INFO = ["max_steps", "steps_run", "best_step", "fit_seconds"]
COLUMNS = ["model", "dataset", "trial", "state", "seed", "device"] + PARAMS + METRICS + INFO + ["error"]

log = logging.getLogger("benchmark")


def load_splits(data_dir: Path, folder: str) -> tuple[RankingDataset, RankingDataset, RankingDataset]:
    """train, valid and test with the same number of features (the files are sparse), transformed with sign*log1p."""
    paths = [str(Path(data_dir) / folder / f"{name}.txt") for name in ("train", "valid", "test")]
    parts = load_svmlight_files(paths, dtype=np.float32, zero_based=False, query_id=True)
    splits = []
    for i in range(3):
        sparse, y, qid = parts[3 * i:3 * i + 3]
        parts[3 * i] = None  # free the sparse matrix as soon as it is dense
        X = sparse.toarray()
        del sparse
        sign = np.sign(X)  # in place: X is large on MSLR-WEB10K
        np.abs(X, out=X)
        np.log1p(X, out=X)
        X *= sign
        splits.append(RankingDataset(X, y, qid))
    return tuple(splits)


def export_csv(study: optuna.Study, key: str, path: Path, seed: int) -> None:
    """One row per trial. FAIL trials without an error (interrupted by Ctrl-C) are left out."""
    rows = []
    for t in study.trials:
        if t.state.name not in ("COMPLETE", "FAIL") or (t.state.name == "FAIL" and "error" not in t.user_attrs):
            continue
        rows.append({"model": "ranking_gam", "dataset": key, "trial": t.number, "state": t.state.name, "seed": seed,
                     "transform": TRANSFORM, **t.params, **t.user_attrs})
    pd.DataFrame(rows).reindex(columns=COLUMNS).to_csv(path, index=False)


def run_dataset(key: str, splits: tuple[RankingDataset, RankingDataset, RankingDataset], results_dir: Path,
                hours: float, device: str, seed: int, max_trials: int | None = None) -> None:
    """
    Search until `hours` of cumulative time are spent (across restarts), or the study holds `max_trials` COMPLETE trials
    (counted over the whole study, so a resumed run does not get a new allowance).
    The CSV is always (re)written. The dataset is marked done only when the budget is spent. KeyboardInterrupt
    propagates: nothing is exported and the next call continues.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    train, valid, test = splits
    max_label = float(max(d.y.max() for d in splits))
    study = optuna.create_study(study_name=f"ranking_gam_{key}", storage=f"sqlite:///{results_dir / (key + '.db')}",
                                load_if_exists=True, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    if not study.trials:
        study.enqueue_trial(search.DEFAULTS)
    csv_path = results_dir / f"{key}_gridsearch.csv"
    budget = hours * 3600
    elapsed = study.user_attrs.get("elapsed", 0.0)

    def objective(trial: optuna.Trial) -> float:
        params = search.sample(trial, train.num_features)
        log.info("%s trial %d start %s", key, trial.number, params)
        try:
            result = search.train_and_eval(params, train, valid, test, max_label, device, seed)
        except Exception as e:
            trial.set_user_attr("error", str(e))
            log.warning("%s trial %d failed: %s", key, trial.number, e)
            raise
        finally:
            if device == "mps":  # so that the memory guard sees the live trial, not the cache of the earlier ones
                torch.mps.empty_cache()
            elif device.startswith("cuda"):
                torch.cuda.empty_cache()
        for name, value in result.items():
            trial.set_user_attr(name, value)
        return result["valid_ndcg10"]

    def n_complete() -> int:
        return sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)

    if (not study.user_attrs.get("done") and budget - elapsed > 0
            and (max_trials is None or n_complete() < max_trials)):
        start = time.perf_counter()

        def after_trial(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            study.set_user_attr("elapsed", elapsed + time.perf_counter() - start)
            log.info("%s trial %d %s valid_ndcg10=%s elapsed=%.0fs/%.0fs", key, trial.number, trial.state.name,
                     trial.value, study.user_attrs["elapsed"], budget)
            if max_trials is not None and n_complete() >= max_trials:
                study.stop()

        study.optimize(objective, timeout=budget - elapsed, callbacks=[after_trial],
                       catch=(Exception,))
        elapsed = study.user_attrs.get("elapsed", elapsed)
    if max_trials is None or budget - elapsed <= 0:
        study.set_user_attr("done", True)
    export_csv(study, key, csv_path, seed)
    log.info("%s: %d trials, CSV in %s", key, len(study.trials), csv_path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    ap.add_argument("--hours", type=float, default=2.0, help="time budget of each dataset (default 2)")
    ap.add_argument("--max-trials", type=int, default=None, help="stop each dataset once its study has this many COMPLETE trials (counting those of earlier runs)")
    ap.add_argument("--device", default="gpu", help="cpu, gpu (CUDA or Apple), cuda or cuda:N (default gpu)")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    device = search.check_device(args.device)
    if sys.platform == "darwin":  # the watchdog relies on macOS tools
        guard.start()
    try:
        for key in args.datasets:
            run_dataset(key, load_splits(args.data, DATASETS[key]), args.results, args.hours, device, args.seed,
                        args.max_trials)
    except KeyboardInterrupt:
        log.warning("Interrupted: run the same command to resume.")
        sys.exit(130)


if __name__ == "__main__":
    main()
