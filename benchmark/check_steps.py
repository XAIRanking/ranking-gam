"""
Check before the search: is MAX_STEPS enough? One long training with the default hyperparameters per dataset.

    python -m benchmark.check_steps

The curve is written to results/check_steps_{key}.csv. The valid NDCG@10 printed here is the one of `fit` (queries
without relevant documents count 0): it is lower than in the benchmark CSV by a constant, so differences are the same.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

import ranking_gam
from ranking_gam import RankingGAM, fit
from . import guard, run, search

log = logging.getLogger("benchmark")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--datasets", nargs="+", choices=list(run.DATASETS), default=["mq2007", "web10k"])
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--device", default="gpu", help="cpu, gpu (CUDA or Apple), cuda or cuda:N (default gpu)")
    ap.add_argument("--data", type=Path, default=run.DEFAULT_DATA)
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = search.check_device(args.device)
    if sys.platform == "darwin":  # the watchdog relies on macOS tools
        guard.start()
    args.results.mkdir(parents=True, exist_ok=True)
    evaluate = ranking_gam.train.evaluate
    for key in args.datasets:
        train, valid, _ = run.load_splits(args.data, run.DATASETS[key])
        curve = []

        def logged(*a, **kw):
            """`fit` calls `evaluate` once every EVAL_EVERY steps: log the value as soon as it is known."""
            values = evaluate(*a, **kw)
            curve.append({"step": min((len(curve) + 1) * search.EVAL_EVERY, args.steps),
                          "valid_ndcg10": float(values.mean())})
            log.info("%s step %d valid_ndcg10=%.4f", key, curve[-1]["step"], curve[-1]["valid_ndcg10"])
            pd.DataFrame(curve).to_csv(args.results / f"check_steps_{key}.csv", index=False)
            return values

        ranking_gam.train.evaluate = logged
        p = search.DEFAULTS
        model = RankingGAM(train.num_features, hidden_dims=search.HIDDEN[p["hidden_dims"]], dropout=p["dropout"],
                           batch_norm_momentum=p["batch_norm_momentum"], seed=0)
        try:
            fit(model, train, valid, loss=p["loss"], lr=p["learning_rate"], batch_size=search.BATCH_SIZE,
                list_size=search.LIST_SIZE, max_steps=args.steps, eval_every=search.EVAL_EVERY, patience=10**9,
                eval_k=10, seed=0, device=device)
        finally:
            ranking_gam.train.evaluate = evaluate
        short = max(c["valid_ndcg10"] for c in curve if c["step"] <= search.MAX_STEPS)
        long = max(c["valid_ndcg10"] for c in curve)
        log.info("%s: best within %d steps %.4f, best within %d steps %.4f, lost %.4f", key, search.MAX_STEPS,
                 short, args.steps, long, long - short)


if __name__ == "__main__":
    main()
