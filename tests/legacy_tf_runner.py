"""Runs the ORIGINAL TF-Ranking v0.3.1 GAM and stores reference values as .npz files.

--tf-src is a checkout of tensorflow/ranking at tag v0.3.1:
    conda run -n tfr_legacy python tests/legacy_tf_runner.py --tf-src <folder> --out tests/data
Weight keys follow the PyTorch state_dict names (see tests/keras_mapping.md).
"""
import argparse
import os
import sys

sys.dont_write_bytecode = True  # the reference source must stay free of __pycache__
_early = argparse.ArgumentParser(add_help=False)  # the source must be on sys.path before the imports below
_early.add_argument("--tf-src", required=True)
ROOT = os.path.abspath(_early.parse_known_args()[0].tf_src)
sys.path.insert(0, ROOT)  # sys.path[0] is tests/, so put the local source first

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
import tensorflow_ranking as tfr  # noqa: E402
from tensorflow_ranking.python import metrics_impl, utils  # noqa: E402
from tensorflow_ranking.python.keras import losses as tfr_losses  # noqa: E402
from tensorflow_ranking.python.keras.canned import gam  # noqa: E402

assert os.path.realpath(tfr.__file__).startswith(os.path.realpath(ROOT) + os.sep), tfr.__file__
assert tf.__version__ == "2.3.0", tf.__version__

HIDDEN = [16, 8]
B, L = 8, 12
SIZES = np.array([12, 12, 9, 7, 5, 3, 1, 0])
CASES = {  # name: (D, K, use_batch_norm, seed)
    "plain": (5, 0, True, 11),
    "nobn": (5, 0, False, 12),
    "ctx1": (5, 1, True, 13),
    "ctx2": (5, 2, True, 14),
    "large": (30, 0, True, 15),
    "alt": (5, 2, True, 19),
}
# `alt` also uses other constructor arguments, scatters the padding and uses fractional labels
ALT_SETTINGS = dict(example_hidden_layer_dims=[12, 6, 4], context_hidden_layer_dims=[5],
                    activation=tf.nn.tanh, batch_norm_moment=0.9)
LOSS_KEYS = ["approx_ndcg", "softmax", "pairwise_logistic", "list_mle", "mean_squared"]
F32 = np.float32


# --------------------------------------------------------------------------- Step 1
def check_keras_internals():
    """One assertion per Keras behaviour the PyTorch port relies on."""
    # 1. SUM_OVER_BATCH_SIZE divides by the number of loss elements, zeros included.
    rng = np.random.RandomState(0)
    y_graded = rng.randint(0, 5, (3, 4)).astype(F32)
    y_graded[0] = 0  # a list whose loss is exactly 0
    y_graded[1, 3] = -1  # a padded entry
    p = rng.randn(3, 4).astype(F32)
    divisor = {"approx_ndcg": 3, "softmax": 3, "list_mle": 3, "pairwise_logistic": 12, "mean_squared": 12}
    untied = np.array([[0, 1, 2, 3], [3, 1, 2, -1], [1, 3, 0, 2]], F32)  # ListMLE shuffles tied labels randomly
    for key, expected in divisor.items():
        red = tf.keras.losses.Reduction
        y = untied if key == "list_mle" else y_graded
        unreduced = tfr_losses.get(key + "_loss", reduction=red.NONE)(y, p).numpy()
        reduced = tfr_losses.get(key + "_loss", reduction=red.SUM_OVER_BATCH_SIZE)(y, p).numpy()
        assert unreduced.size == expected, (key, unreduced.shape)
        # zero-loss elements (all-zero list, padding, diagonal) are counted in the divisor
        assert (unreduced == 0).any() or key == "list_mle", (key, "no zero element")
        np.testing.assert_allclose(reduced, unreduced.sum() / expected, rtol=1e-6)
        print("loss", key, "unreduced shape", unreduced.shape, "divisor", expected)

    # 2. BatchNormalization: epsilon, biased variance, moving-average update, arithmetic form.
    x = (rng.randn(64, 3) * 2 + 1).astype(F32)
    bn = tf.keras.layers.BatchNormalization(momentum=0.999)
    train_out = bn(x, training=True).numpy()
    assert bn.epsilon == 1e-3
    np.testing.assert_allclose(bn.moving_variance.numpy(), 0.999 + 0.001 * np.var(x, axis=0), atol=1e-6, rtol=0)
    assert np.abs(bn.moving_variance.numpy() - (0.999 + 0.001 * np.var(x, axis=0, ddof=1))).max() > 1e-6
    np.testing.assert_allclose(bn.moving_mean.numpy(), 0.001 * x.mean(0), atol=1e-6, rtol=0)
    inv = 1 / np.sqrt(np.var(x, axis=0) + 1e-3)  # gamma = 1, beta = 0
    np.testing.assert_allclose(train_out, x * inv - x.mean(0) * inv, atol=1e-5)
    mean, var = bn.moving_mean.numpy(), bn.moving_variance.numpy()
    inv = 1 / np.sqrt(var + 1e-3)
    np.testing.assert_allclose(bn(x, training=False).numpy(), x * inv + (0 - mean * inv), atol=1e-5)

    # 3. AdaGrad: defaults, and epsilon is added OUTSIDE the square root.
    cfg = tf.keras.optimizers.Adagrad().get_config()
    assert cfg["initial_accumulator_value"] == 0.1 and cfg["epsilon"] == 1e-7, cfg
    v = tf.Variable([1.0])
    tf.keras.optimizers.Adagrad(learning_rate=0.1, epsilon=0.5).apply_gradients([(tf.constant([2.0]), v)])
    outside = 1 - 0.1 * 2 / (np.sqrt(0.1 + 4) + 0.5)
    inside = 1 - 0.1 * 2 / np.sqrt(0.1 + 4 + 0.5)
    assert abs(v.numpy()[0] - outside) < 1e-6 and abs(outside - inside) > 1e-3

    # 4. Dense: GlorotUniform kernel, zero bias.
    dense = tf.keras.layers.Dense(16)
    dense(np.zeros((1, 7), F32))
    assert isinstance(dense.kernel_initializer, tf.keras.initializers.GlorotUniform)
    assert isinstance(dense.bias_initializer, tf.keras.initializers.Zeros)
    bound = np.sqrt(6 / (7 + 16))
    assert (dense.bias.numpy() == 0).all()
    assert 0.8 * bound < np.abs(dense.kernel.numpy()).max() <= bound
    print("keras internals ok")


# ----------------------------------------------------------------- network + state
def fname(i):
    return "f_%03d" % i


def cname(i):
    return "c_%03d" % i


def build_network(D, K, use_bn, seed, x, context, mask, **settings):
    tf.keras.backend.clear_session()
    tf.random.set_seed(seed)
    dtype = tf.as_dtype(tf.keras.backend.floatx())
    num = lambda n: tf.feature_column.numeric_column(n, shape=(1,), dtype=dtype)  # noqa: E731
    net = gam.GAMRankingNetwork(
        context_feature_columns={cname(k): num(cname(k)) for k in range(K)} or None,
        example_feature_columns={fname(j): num(fname(j)) for j in range(D)},
        use_batch_norm=use_bn,
        dropout=0,
        **{**dict(context_hidden_layer_dims=list(HIDDEN), example_hidden_layer_dims=list(HIDDEN),
                  activation=tf.nn.relu), **settings},
    )
    net(make_features(x, context), training=False, mask=mask)  # layers are built lazily
    return net


def make_features(x, context):
    dtype = tf.keras.backend.floatx()  # float64 for the case fixtures, float32 for the training file
    f = {fname(j): tf.constant(x[..., j:j + 1], dtype=dtype) for j in range(x.shape[-1])}
    if context is not None and context.shape[-1]:
        f.update({cname(k): tf.constant(context[:, k:k + 1], dtype=dtype) for k in range(context.shape[-1])})
    return f


def collect_slots(net):
    """Maps state_dict names to the list of per-feature Keras variables (sorted by name)."""
    slots = {}
    for prefix, towers in (("item_tower", net._per_example_feature_layers),
                           ("context_tower", net._per_context_feature_layers)):
        names = sorted(towers)
        if not names:
            continue
        for pos in range(len(towers[names[0]])):
            layers = [towers[n][pos] for n in names]
            kind = type(layers[0])
            assert all(type(l) is kind for l in layers)
            assert kind is not tf.keras.layers.Dropout, "dropout must not exist"
            if kind is tf.keras.layers.Dense:
                i = sum(k.startswith(prefix + ".linears.") and k.endswith(".weight") for k in slots)
                slots["%s.linears.%d.weight" % (prefix, i)] = [l.kernel for l in layers]
                slots["%s.linears.%d.bias" % (prefix, i)] = [l.bias for l in layers]
            elif kind is tf.keras.layers.BatchNormalization:
                i = sum(k.startswith(prefix + ".norms.") and k.endswith(".gamma") for k in slots)
                for attr, key in (("gamma", "gamma"), ("beta", "beta"),
                                  ("moving_mean", "mean"), ("moving_variance", "var")):
                    slots["%s.norms.%d.%s" % (prefix, i, key)] = [getattr(l, attr) for l in layers]
            else:
                assert kind is tf.keras.layers.Activation, kind
    return slots


TRAINABLE = (".weight", ".bias", ".gamma", ".beta")


def trainable_vars(slots):
    return [(k, v) for k, vs in slots.items() if k.endswith(TRAINABLE) for v in vs]


def get_state(slots):
    return {k: np.stack([v.numpy() for v in vs]).astype(F32) for k, vs in slots.items()}


def set_state(slots, state):
    """Restores every variable and checks the restore is exact."""
    for k, vs in slots.items():
        for g, v in enumerate(vs):
            v.assign(state[k][g].astype(v.dtype.as_numpy_dtype))
    now = get_state(slots)
    assert all(np.array_equal(now[k], state[k]) for k in state)


def pack_labels(labels, mask):
    """Labels in the layout of the network's logits: v0.3.1 moves the valid documents of a list to the front."""
    packed = -np.ones_like(labels)
    packed[np.arange(L)[None, :] < mask.sum(1, keepdims=True)] = labels[mask]
    return packed


def components(net, slots, x, context, mask, training):
    """Sub-scores and context weights from the tower layers, recombined to logits.

    Padded positions are filled cyclically exactly as the original does, then zeroed. Like the original's logits,
    the results are packed: the valid documents of a list come first.
    """
    nd_indices, nd_mask = utils.padded_nd_indices(is_valid=tf.constant(mask))
    dtype = tf.keras.backend.floatx()
    xp = tf.reshape(tf.gather_nd(tf.constant(x, dtype=dtype), nd_indices), [B * L, -1])
    mask_f = tf.cast(nd_mask, dtype)[..., None]

    def run(layers, cur, softmax=False):
        for layer in layers:
            cur = layer(cur, training=training)
        return tf.keras.layers.Softmax()(cur) if softmax else cur

    D = x.shape[-1]
    sub = tf.concat([run(net._per_example_feature_layers[fname(j)], xp[:, j:j + 1]) for j in range(D)], -1)
    sub = tf.reshape(sub, [B, L, D]) * mask_f
    weights = None
    if context is not None and context.shape[-1]:
        w = 0
        for k in range(context.shape[-1]):
            c = tf.reshape(tf.tile(tf.constant(context[:, k:k + 1], dtype=dtype)[:, None, :], [1, L, 1]), [B * L, 1])
            w += run(net._per_context_feature_layers[cname(k)], c, softmax=True)
        weights = tf.reshape(w, [B, L, D]) * mask_f
    logits = tf.reduce_sum(sub * weights, -1) if weights is not None else tf.reduce_sum(sub, -1)
    for t in (sub, logits, weights):
        assert t is None or t.dtype.name == dtype, (t.dtype, dtype)
    return sub.numpy(), None if weights is None else weights.numpy(), logits.numpy()


def make_loss(key):
    return tfr_losses.get(key + "_loss", reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE)


def adagrad_step(net, tvars, opt, loss_obj, features, labels, mask):
    with tf.GradientTape() as tape:
        # the v0.3.1 losses cast to float32 internally, so the (possibly float64) logits are cast here
        loss = loss_obj(labels, tf.cast(net(features, training=True, mask=mask), tf.float32))
    grads = tape.gradient(loss, tvars)
    assert all(g is not None for g in grads)
    opt.apply_gradients(zip(grads, tvars))
    return float(loss.numpy())


# --------------------------------------------------------------------------- Step 2
def make_inputs(D, K, seed, alt):
    rng = np.random.RandomState(seed)
    mask = np.arange(L)[None, :] < SIZES[:, None]
    if alt:
        for i in (2, 4, 5, 6):  # lists of 9, 5, 3 and 1 documents; the others keep their padding at the end
            mask[i] = rng.permutation(mask[i])
            assert mask[i, SIZES[i]:].any()
    x = rng.randn(B, L, D).astype(F32)
    context = rng.randn(B, K).astype(F32)
    labels = (rng.choice([0, 0.5, 1, 1.5, 2, 3, 4], (B, L)) if alt else rng.randint(0, 5, (B, L))).astype(F32)
    labels[1] = 0
    labels[~mask] = -1
    untied = -np.ones((B, L), F32)
    for i, n in enumerate(SIZES):
        if n == 1:
            untied[i, mask[i]] = 0  # scaling by n - 1 would divide by zero
        elif n > 1:
            untied[i, mask[i]] = rng.permutation(n) / (n - 1) * 4
    scores = rng.uniform(-7, 7, (B, L)).astype(F32)
    return x, context, mask, labels, untied, scores


def run_case(name, D, K, use_bn, seed):
    """Measures one case with the network in float64; arrays are stored as float32."""
    tf.keras.backend.set_floatx("float64")
    try:
        return _run_case(name, D, K, use_bn, seed)
    finally:
        tf.keras.backend.set_floatx("float32")


def _run_case(name, D, K, use_bn, seed):
    alt = name == "alt"
    x, context, mask, labels, untied, scores = make_inputs(D, K, seed, alt)
    labels_packed, untied_packed = pack_labels(labels, mask), pack_labels(untied, mask)
    ctx = context if K else None
    net = build_network(D, K, use_bn, seed, x, ctx, mask, **(ALT_SETTINGS if alt else {}))
    slots = collect_slots(net)
    tvars = trainable_vars(slots)
    assert sorted(id(v) for _, v in tvars) == sorted(id(v) for v in net.trainable_variables)
    features = make_features(x, ctx)
    mask_tf = tf.constant(mask)

    opt = tf.keras.optimizers.Adagrad(learning_rate=0.05)
    approx = make_loss("approx_ndcg")
    for _ in range(50):
        adagrad_step(net, [v for _, v in tvars], opt, approx, features, tf.constant(labels_packed), mask_tf)
    state = get_state(slots)

    out = {
        "meta/num_features": np.int64(D), "meta/num_context_features": np.int64(K),
        "meta/use_batch_norm": np.bool_(use_bn),
        "x": x, "mask": mask, "labels": labels, "labels_untied": untied, "metric_scores": scores,
    }
    if alt:
        out.update({"meta/activation": np.str_("tanh"), "meta/batch_norm_momentum": np.float64(0.9)})
    if K:
        out["context"] = context
    out.update({"state/" + k: v for k, v in state.items()})

    # inference mode
    set_state(slots, state)
    logits_tf = net(features, training=False, mask=mask_tf)
    assert logits_tf.dtype == tf.float64
    logits = logits_tf.numpy()
    sub, w, recomb = components(net, slots, x, ctx, mask, training=False)
    err_eval = np.abs(recomb - logits).max()
    np.testing.assert_allclose(recomb, logits, rtol=1e-9, atol=1e-9)
    out.update({"eval/logits": logits.astype(F32), "eval/subscores": sub.astype(F32)})
    if K:
        out["eval/context_weights"] = w.astype(F32)

    # training mode: network call first (its moving statistics are state_after)
    set_state(slots, state)
    logits = net(features, training=True, mask=mask_tf).numpy()
    after = get_state(slots)
    set_state(slots, state)
    sub, w, recomb = components(net, slots, x, ctx, mask, training=True)
    err_train = np.abs(recomb - logits).max()
    np.testing.assert_allclose(recomb, logits, rtol=1e-9, atol=1e-9)
    for k, v in get_state(slots).items():  # both paths must update the statistics alike
        np.testing.assert_allclose(v, after[k], rtol=1e-6, atol=1e-6)
    out.update({"train/logits": logits.astype(F32), "train/subscores": sub.astype(F32)})
    if K:
        out["train/context_weights"] = w.astype(F32)
    out.update({"state_after/" + k: v for k, v in after.items() if k.endswith((".mean", ".var"))})

    # losses and gradients, training mode
    names = [k for k, _ in tvars]
    for key in LOSS_KEYS:
        set_state(slots, state)
        with tf.GradientTape() as tape:
            lab = tf.constant(untied_packed if key == "list_mle" else labels_packed)
            loss = make_loss(key)(lab, tf.cast(net(features, training=True, mask=mask_tf), tf.float32))
        grads = tape.gradient(loss, [v for _, v in tvars])
        assert all(g is not None for g in grads)
        out["loss/%s/value" % key] = np.float32(loss.numpy())
        for k in slots:
            if k.endswith(TRAINABLE):
                gs = [g.numpy() for n, g in zip(names, grads) if n == k]
                out["loss/%s/grad/%s" % (key, k)] = np.stack(gs).astype(F32)

    # shape-function grid, inference mode
    set_state(slots, state)
    grid = np.linspace(-3, 3, 50).astype(F32)
    cols = []
    for j in range(D):
        cur = tf.constant(grid[:, None], dtype=tf.float64)
        for layer in net._per_example_feature_layers[fname(j)]:
            cur = layer(cur, training=False)
        assert cur.dtype == tf.float64
        cols.append(cur.numpy()[:, 0])
    out.update({"grid/x": grid, "grid/subscores": np.stack(cols, -1).astype(F32)})
    set_state(slots, state)  # the grid is evaluated in inference mode: nothing may have changed

    # metrics (labels and scores in document positions: the network is not involved)
    metrics = [
        ("ndcg_1", metrics_impl.NDCGMetric("ndcg_1", topn=1)),
        ("ndcg_5", metrics_impl.NDCGMetric("ndcg_5", topn=5)),
        ("ndcg_full", metrics_impl.NDCGMetric("ndcg_full", topn=None)),
        ("mrr_5", metrics_impl.MRRMetric("mrr_5", topn=5)),
        ("mrr_full", metrics_impl.MRRMetric("mrr_full", topn=None)),
        ("map_5", metrics_impl.MeanAveragePrecisionMetric("map_5", topn=5)),
        ("map_full", metrics_impl.MeanAveragePrecisionMetric("map_full", topn=None)),
    ]
    if alt:
        metrics.append(("mrr_1", metrics_impl.MRRMetric("mrr_1", topn=1)))
    for mname, metric in metrics:
        value, _ = metric.compute(tf.constant(labels), tf.constant(scores), None)
        out["metric/" + mname] = value.numpy()[:, 0].astype(F32)
    if alt:  # a first relevant document at rank 2: the cutoff at 1 changes the result, a cutoff at 2 would not
        assert ((out["metric/mrr_1"] == 0) & (out["metric/mrr_full"] == 0.5)).any()

    print("%-6s recombination max abs error: eval %.2e train %.2e" % (name, err_eval, err_train))
    return out


# --------------------------------------------------------------------------- Step 3
def make_training_data():
    rng = np.random.RandomState(7)
    NB, TB, TL, TD = 100, 16, 20, 5
    x = rng.randn(NB, TB, TL, TD).astype(F32)
    x_test = rng.randn(64, TL, TD).astype(F32)
    w = rng.randn(TD)

    def score(v):
        return v @ w + np.sin(2 * v[..., 0]) + 0.5 * rng.randn(*v.shape[:-1])

    z, z_test = score(x), score(x_test)
    cuts = np.quantile(z, [0.4, 0.65, 0.85, 0.95])  # graded 0 to 4 from the training scores
    labels = np.digitize(z, cuts).astype(F32)
    labels_test = np.digitize(z_test, cuts).astype(F32)
    assert set(np.unique(labels)) == {0, 1, 2, 3, 4}
    return x, labels, x_test, labels_test


def run_training():
    x, labels, x_test, labels_test = make_training_data()
    mask = tf.ones(x.shape[1:3], tf.bool)
    mask_test = tf.ones(x_test.shape[:2], tf.bool)
    out = {"x": x, "labels": labels, "x_test": x_test, "labels_test": labels_test}

    def fresh(seed):
        net = build_network(5, 0, True, seed, x[0], None, mask)
        slots = collect_slots(net)
        return net, slots, [v for _, v in trainable_vars(slots)]

    def train(net, tvars, loss_key, lr, steps):
        opt, loss_obj, losses = tf.keras.optimizers.Adagrad(learning_rate=lr), make_loss(loss_key), []
        for i in range(steps):  # each step uses its own batch; the loss is measured before the update
            losses.append(adagrad_step(net, tvars, opt, loss_obj, make_features(x[i], None),
                                       tf.constant(labels[i]), mask))
        return np.array(losses, F32)

    net, slots, tvars = fresh(100)
    init = get_state(slots)
    out.update({"default/state/" + k: v for k, v in init.items()})
    out["default/losses"] = train(net, tvars, "approx_ndcg", 0.05, 5)
    set_state(slots, init)
    out.update({"stable/state/" + k: v for k, v in init.items()})
    out["stable/losses"] = train(net, tvars, "softmax", 0.005, 100)

    ndcg5 = metrics_impl.NDCGMetric("ndcg_5", topn=5)
    results = []
    for s in range(10):
        net, slots, tvars = fresh(s)
        out.update({"seeds/%d/state/%s" % (s, k): v for k, v in get_state(slots).items()})
        train(net, tvars, "approx_ndcg", 0.05, 100)
        logits = net(make_features(x_test, None), training=False, mask=mask_test)
        value, _ = ndcg5.compute(tf.constant(labels_test), logits, None)
        results.append(value.numpy().mean())
    out["seeds/ndcg_5"] = np.array(results, F32)
    print("training: default losses", out["default/losses"], "seeds ndcg_5", out["seeds/ndcg_5"])
    return out


# --------------------------------------------------------------------------- Step 4
def run_list_mle_ties():
    """Distinct ListMLE values over many calls on one list with tied labels: one per order of the tied documents."""
    logits = np.array([[0.3, -1.2, 1.5, 0.9, -0.4, 2.1]], F32)
    labels = np.array([[2, 1, 1, 0, 0, 0]], F32)
    tf.random.set_seed(0)
    loss = make_loss("list_mle")
    values = np.unique([loss(labels, logits).numpy() for _ in range(2000)])
    assert len(values) == 12, values  # 2! x 3!
    assert np.diff(values).min() > 1e-2, values  # far more than the tolerance of the test
    print("list_mle ties", values)
    return {"logits": logits, "labels": labels, "values": values}


def save(path, arrays):
    for k, v in arrays.items():
        if v.dtype.kind == "f":
            assert np.isfinite(v).all(), k
    np.savez_compressed(path, **arrays)
    print("wrote %s (%d keys, %d bytes)" % (path, len(arrays), os.path.getsize(path)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tf-src", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    check_keras_internals()
    for name, spec in CASES.items():
        save(os.path.join(args.out, "legacy_%s.npz" % name), run_case(name, *spec))
    save(os.path.join(args.out, "legacy_training.npz"), run_training())
    save(os.path.join(args.out, "legacy_list_mle_ties.npz"), run_list_mle_ties())


if __name__ == "__main__":
    main()
