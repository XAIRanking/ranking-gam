"""Search space of RankingGAM and one trial: fit on train/valid, evaluate train/valid/test."""
from __future__ import annotations

import time
from typing import Any

import optuna
import torch

from ranking_gam import RankingDataset, RankingGAM, fit, predict
from .metrics import evaluate_split

MAX_STEPS = 3000  # training steps of a trial, with early stopping on valid NDCG@10
EVAL_EVERY = 250
PATIENCE = 5
BATCH_SIZE, LIST_SIZE = 32, 100  # fixed: memory grows with batch x list x features x hidden units
HIDDEN = {"16-8": (16, 8), "32-16": (32, 16), "64-32": (64, 32)}
MAX_WIDTH = 700 * 48  # features x hidden units: the largest network allowed (Yahoo with 32-16)
LOSS_NAMES = ["approx_ndcg", "softmax", "pairwise_logistic", "list_mle"]
# First trial of every study: the package defaults, with the batch-norm momentum lowered for short training
DEFAULTS = {"hidden_dims": "16-8", "learning_rate": 0.05, "dropout": 0.5, "batch_norm_momentum": 0.99,
            "loss": "approx_ndcg"}


def hidden_choices(n_features: int) -> list[str]:
    return [name for name, dims in HIDDEN.items() if n_features * sum(dims) <= MAX_WIDTH] or ["16-8"]


def sample(trial: optuna.Trial, n_features: int) -> dict[str, Any]:
    """Hyperparameters of one trial."""
    return {
        "hidden_dims": trial.suggest_categorical("hidden_dims", hidden_choices(n_features)),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "batch_norm_momentum": trial.suggest_categorical("batch_norm_momentum", [0.9, 0.99]),
        "loss": trial.suggest_categorical("loss", LOSS_NAMES),
    }


def check_device(device: str) -> str:
    """
    'cpu'; 'gpu' -> 'cuda' (NVIDIA) or 'mps' (Apple); 'cuda' or 'cuda:N' for a specific NVIDIA GPU.
    Raise instead of silently training on the CPU.
    """
    if device == "cpu":
        return "cpu"
    if device.startswith("cuda"):
        try:
            index = torch.device(device).index
        except RuntimeError:
            raise ValueError(f"Invalid device {device!r}; use cpu, gpu, cuda or cuda:N") from None
        if not torch.cuda.is_available() or (index is not None and index >= torch.cuda.device_count()):
            raise RuntimeError(f"Requested {device} but PyTorch sees {torch.cuda.device_count()} CUDA device(s)")
        return device
    if device != "gpu":
        raise ValueError(f"Invalid device {device!r}; use cpu, gpu, cuda or cuda:N")
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    raise RuntimeError("Requested the GPU but PyTorch has neither a CUDA nor an MPS device; use --device cpu")


def train_and_eval(params: dict[str, Any], train: RankingDataset, valid: RankingDataset, test: RankingDataset,
                   max_label: float, device: str, seed: int) -> dict[str, Any]:
    """Fit RankingGAM with the sampled params and return the metrics of the three splits plus training info."""
    model = RankingGAM(train.num_features, hidden_dims=HIDDEN[params["hidden_dims"]], dropout=params["dropout"],
                       batch_norm_momentum=params["batch_norm_momentum"], seed=seed)
    start = time.perf_counter()
    history = fit(model, train, valid, loss=params["loss"], lr=params["learning_rate"], batch_size=BATCH_SIZE,
                  list_size=LIST_SIZE, max_steps=MAX_STEPS, eval_every=EVAL_EVERY, patience=PATIENCE, eval_k=10,
                  seed=seed, device=device)
    out: dict[str, Any] = {"batch_size": BATCH_SIZE, "list_size": LIST_SIZE, "max_steps": MAX_STEPS,
                           "steps_run": history[-1]["step"],
                           "best_step": max(history, key=lambda h: h["valid_ndcg"])["step"],
                           "fit_seconds": time.perf_counter() - start, "device": device}
    for name, split in (("train", train), ("valid", valid), ("test", test)):
        for metric, value in evaluate_split(split, predict(model, split, device=device), max_label).items():
            out[f"{name}_{metric}"] = value
    return out
