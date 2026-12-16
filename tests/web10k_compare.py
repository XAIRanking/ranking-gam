"""WEB10K comparison of the ORIGINAL TF-Ranking v0.3.1 GAM and this port (not collected by pytest).

Both get the same initial weights (drawn by TensorFlow), the same batches, sign(x)*log1p(|x|) features and the
hyperparameters of the v0.3.1 GAM example. Only the dropout noise differs. Run from the repository root:

    W=<work folder>
    python tests/web10k_compare.py prep  --work $W --data <MSLR-WEB10K/Fold1> --steps 15000 --seeds 0 1 2
    conda run -n tfr_legacy python tests/web10k_compare.py tf --work $W --seed 0 --tf-src <v0.3.1 folder>
    python tests/web10k_compare.py torch --work $W --seed 0
    python tests/web10k_compare.py report --work $W
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

BATCH, LIST, LR, DROPOUT, D = 32, 100, 0.05, 0.5, 136


def load(work, split):
    with np.load(os.path.join(work, split + ".npz")) as f:
        return f["X"], f["y"], f["qid"]


def bounds_of(qid):  # rows of a query are contiguous in WEB10K (checked in prep)
    return np.concatenate(([0], np.flatnonzero(np.diff(qid)) + 1, [len(qid)]))


def prep(args):
    assert args.steps > 0, "prep needs --steps (15000 in the v0.3.1 example)"
    from sklearn.datasets import load_svmlight_file
    for split, name in (("train", "train"), ("test", "test")):
        X, y, qid = load_svmlight_file(os.path.join(args.data, name + ".txt"), n_features=D, dtype=np.float32,
                                       query_id=True)
        X = X.toarray()
        X = np.sign(X) * np.log1p(np.abs(X))
        assert len(bounds_of(qid)) - 1 == len(np.unique(qid)), "queries are not contiguous"
        np.savez(os.path.join(args.work, split + ".npz"), X=X, y=y.astype(np.float32), qid=qid)
        print(split, X.shape, len(np.unique(qid)), "queries")
    b = bounds_of(load(args.work, "train")[2])
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        rows = np.full((args.steps, BATCH, LIST), -1, np.int32)  # row of every slot, -1 is padding
        pool = np.empty(0, np.int64)
        for step in range(args.steps):
            while len(pool) < BATCH:
                pool = np.concatenate([pool, rng.permutation(len(b) - 1)])
            ids, pool = pool[:BATCH], pool[BATCH:]
            for i, q in enumerate(ids):
                n = b[q + 1] - b[q]
                keep = np.arange(n) if n <= LIST else np.sort(rng.choice(n, LIST, replace=False))
                rows[step, i, :len(keep)] = b[q] + keep
        np.save(os.path.join(args.work, "batches_%d.npy" % seed), rows)


def batch_of(X, y, rows):
    mask = rows >= 0
    safe = np.where(mask, rows, 0)
    return np.where(mask[..., None], X[safe], 0).astype(np.float32), np.where(mask, y[safe], -1).astype(np.float32), mask


def test_batches(work):
    """Full test lists, BATCH queries at a time: (rows [B, longest], padded with -1)."""
    b = bounds_of(load(work, "test")[2])
    for start in range(0, len(b) - 1, BATCH):
        qs = range(start, min(start + BATCH, len(b) - 1))
        rows = np.full((len(qs), max(b[q + 1] - b[q] for q in qs)), -1, np.int64)
        for i, q in enumerate(qs):
            rows[i, :b[q + 1] - b[q]] = np.arange(b[q], b[q + 1])
        yield rows


def run_tf(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import legacy_tf_runner as legacy  # reads --tf-src from the command line
    tf, gam = legacy.tf, legacy.gam
    X, y, _ = load(args.work, "train")
    batches = np.load(os.path.join(args.work, "batches_%d.npy" % args.seed))
    tf.random.set_seed(args.seed)
    columns = {legacy.fname(j): tf.feature_column.numeric_column(legacy.fname(j), shape=(1,)) for j in range(D)}
    net = gam.GAMRankingNetwork(context_feature_columns=None, example_feature_columns=columns,
                                example_hidden_layer_dims=[16, 8], activation=tf.nn.relu, dropout=DROPOUT,
                                use_batch_norm=True, batch_norm_moment=0.999)
    x0, _, m0 = batch_of(X, y, batches[0])
    net(legacy.make_features(x0, None), training=False, mask=tf.constant(m0))  # builds the layers
    weights_only = type("Net", (), {  # dropout has no weights, and collect_slots does not expect it
        "_per_example_feature_layers": {n: [l for l in ls if not isinstance(l, tf.keras.layers.Dropout)]
                                        for n, ls in net._per_example_feature_layers.items()},
        "_per_context_feature_layers": {}})
    slots = legacy.collect_slots(weights_only)
    np.savez(os.path.join(args.work, "init_%d.npz" % args.seed), **legacy.get_state(slots))
    tvars = [v for _, v in legacy.trainable_vars(slots)]
    opt, loss_obj = tf.keras.optimizers.Adagrad(learning_rate=LR), legacy.make_loss("approx_ndcg")

    @tf.function
    def step(x, labels, mask):
        with tf.GradientTape() as tape:
            features = {legacy.fname(j): x[..., j:j + 1] for j in range(D)}
            loss = loss_obj(labels, net(features, training=True, mask=mask))
        opt.apply_gradients(zip(tape.gradient(loss, tvars), tvars))
        return loss

    start = time.time()
    for i, rows in enumerate(batches[:args.steps or None]):
        loss = step(*map(tf.constant, batch_of(X, y, rows)))
        if i % 100 == 0:
            print("tf seed %d step %d loss %.4f %.0fs" % (args.seed, i, loss, time.time() - start), flush=True)
    if args.steps:
        return  # timing probe: no scores
    Xt, yt, _ = load(args.work, "test")
    scores = np.zeros(len(yt), np.float32)
    for rows in test_batches(args.work):
        x, _, mask = batch_of(Xt, yt, rows)
        logits = net(legacy.make_features(x, None), training=False, mask=tf.constant(mask)).numpy()
        scores[rows[mask]] = logits[mask]  # padding is at the end, so the original's packing changes nothing
    np.save(os.path.join(args.work, "scores_tf_%d.npy" % args.seed), scores)


def run_torch(args):
    import torch
    from ranking_gam import RankingGAM
    from ranking_gam.losses import LOSSES
    from ranking_gam.train import make_optimizer
    X, y, _ = load(args.work, "train")
    batches = np.load(os.path.join(args.work, "batches_%d.npy" % args.seed))
    model = RankingGAM(D, dropout=DROPOUT)
    with np.load(os.path.join(args.work, "init_%d.npz" % args.seed)) as f:
        model.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files}, strict=True)
    torch.manual_seed(args.seed)
    opt = make_optimizer(model, LR)
    start = time.time()
    for i, rows in enumerate(batches[:args.steps or None]):
        x, labels, mask = map(torch.from_numpy, batch_of(X, y, rows))
        loss = LOSSES["approx_ndcg"](model(x, mask=mask), labels, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 100 == 0:
            print("torch seed %d step %d loss %.4f %.0fs" % (args.seed, i, loss.item(), time.time() - start), flush=True)
    if args.steps:
        return
    model.eval()
    Xt, yt, _ = load(args.work, "test")
    scores = np.zeros(len(yt), np.float32)
    with torch.no_grad():
        for rows in test_batches(args.work):
            x, _, mask = map(torch.from_numpy, batch_of(Xt, yt, rows))
            scores[rows[mask.numpy()]] = model(x, mask=mask)[mask].numpy()
    np.save(os.path.join(args.work, "scores_torch_%d.npy" % args.seed), scores)


def report(args):
    from ranking_gam import RankingDataset, evaluate
    test = RankingDataset(*load(args.work, "test"))
    seeds = [{os.path.basename(f).rsplit("_", 1)[1] for f in glob.glob(os.path.join(args.work, "scores_%s_*.npy" % i))}
             for i in ("tf", "torch")]
    assert seeds[0] and seeds[0] == seeds[1], "tf and torch need scores for the same seeds: %s" % seeds
    for k in (5, 10):
        means, per_seed = {}, {}
        for impl in ("tf", "torch"):
            files = sorted(glob.glob(os.path.join(args.work, "scores_%s_*.npy" % impl)))
            values = [evaluate(test, np.load(f), k=k).mean() for f in files]
            means[impl], per_seed[impl] = np.mean(values), np.array(values)
            print("NDCG@%d %-5s %s mean %.4f std %.4f" % (k, impl, np.round(values, 4), means[impl],
                                                        np.std(values, ddof=1) if len(values) > 1 else 0))
        print("NDCG@%d tf - torch per seed %s" % (k, np.round(per_seed["tf"] - per_seed["torch"], 4)))
        diff = abs(means["tf"] - means["torch"])
        print("NDCG@%d |difference of means| %.4f, below 0.01: %s" % (k, diff, diff < 0.01))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prep", "tf", "torch", "report"])
    p.add_argument("--work", required=True)
    p.add_argument("--data")
    p.add_argument("--tf-src")
    p.add_argument("--steps", type=int, default=0, help="prep: batches to draw; tf/torch: stop early, only to time")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = p.parse_args()
    {"prep": prep, "tf": run_tf, "torch": run_torch, "report": report}[args.command](args)
