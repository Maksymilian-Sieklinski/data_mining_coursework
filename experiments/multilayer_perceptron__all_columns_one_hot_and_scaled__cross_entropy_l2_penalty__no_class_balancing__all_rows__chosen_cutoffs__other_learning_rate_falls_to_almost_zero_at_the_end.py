"""One network, as before, plus 4 last epochs in which the learning rate falls to almost zero."""
import itertools

import numpy as np
import torch

from common.data import CLASSES
from common.folds import SEED
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors
from experiments.multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import BATCH, DECAY_EPOCHS, DEVICE, FACTOR_STARTS, HIDDEN, MAX_EPOCHS, ORDER, PENALTIES, RATES, STARTS, average, codes, dense, encoder, forward, make_parts, measure, probabilities
from experiments.multilayer_perceptrons_for_returning_then_multilayer_perceptrons_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import train, wide

NAME = "multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs__other_learning_rate_falls_to_almost_zero_at_the_end"
MOTIVATED_BY = """The check inside multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
suggested that a few last epochs with a falling learning rate give one network nearly all that averaging 16 networks gives. A model trained in a
check is only evidence, so this tests it as a model of its own. It was preferred to combining the network with other kinds of models, which
other directions already study, because it asks what is wrong with the network itself."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: the urgency score is higher than that of the same network without these last epochs on every fold.
Why: with small batches, stochastic gradient descent never settles but keeps jumping around the optimum by an amount that grows with the
learning rate. The learning rate was still a tenth of its start when training stopped, so each network ended at a random level of
probabilities that its cut-offs did not fit. (a) A falling rate lets it settle, so the level agrees between starts. (b) It is the falling rate
that helps, not the longer training. (c) This is a property of the training and not of the hidden layer, so a network without
hidden layer gains as well.
Wrong if: the urgency score is not higher on every fold. (a) is wrong if the spread of the average probabilities between starts does not at
least halve. (b) is wrong if 4 more epochs at an unchanged rate gain half as much urgency or more, averaged over starts. (c) is wrong if a
network without hidden layer gains less than half as much urgency as the network with one."""
COMPARE_TO = ["multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5, 9]
MEMORY_GB = 6
GPU = True

LAST_EPOCHS = 4
END = 0.01    # the rate at the very end, as a share of the rate at which the last epochs begin


def select(parts, architectures):
    """The same search as in the compared network; the inner splits are only trained side by side, which is faster."""
    tried, tables, watches = {}, [(A, b) for A, b, *_ in parts], [(C, d) for _, _, C, d, _ in parts]

    def score(hidden, options):
        options = [k for k in options if (hidden, *k) not in tried]
        if not options:
            return
        settings = [(r, p, SEED + s) for r, p in options for s in range(STARTS)]
        curves = train(tables, 3, hidden, settings, MAX_EPOCHS, watches)[1].mean(axis=1)
        curves = np.nan_to_num(curves.reshape(MAX_EPOCHS, len(options), STARTS).mean(axis=2), nan=np.inf)
        for i, k in enumerate(options):
            tried[(hidden, *k)] = (float(curves[:, i].min()), int(curves[:, i].argmin()) + 1)

    for hidden in architectures:
        score(hidden, list(itertools.product(RATES, PENALTIES)))
    for _ in range(5):
        hidden, rate, penalty = best = min(tried, key=lambda k: tried[k][0])
        rates, penalties = [k[1] for k in tried if k[0] == hidden], [k[2] for k in tried if k[0] == hidden]
        near = [(rate * f, penalty) for f in (1 / 2, 2) if not min(rates) <= rate * f <= max(rates)]
        near += [(rate, penalty * f) for f in (1 / 3, 3) if not min(penalties) <= penalty * f <= max(penalties)]
        score(hidden, near)
        if hidden and hidden[0] == max(h[0] for h, _, _ in tried if len(h) == len(hidden)) and hidden[0] < 2048:
            score(tuple(2 * h for h in hidden), [(rate, penalty), (rate, penalty * 3)])
        if min(tried, key=lambda k: tried[k][0]) == best:
            break
    best = min(tried, key=lambda k: tried[k][0])
    table = {f"{list(h)} rate {r:.3g} penalty {p:.3g}": [round(v[0], 5), v[1]] for (h, r, p), v in tried.items()}
    return {"hidden": best[0], "rate": best[1], "penalty": best[2], "epochs": tried[best][1], "cross-entropy": tried[best][0]}, table


def first_part(tables, c, seeds):
    """The compared network: everything before the last epochs."""
    return train(tables, 3, c["hidden"], [(c["rate"], c["penalty"], s) for s in seeds], c["epochs"])


def last_part(nets, A, b, c, end):
    """LAST_EPOCHS more epochs; the rate falls evenly on a logarithmic scale to `end` times its value. `end`=1 leaves it unchanged."""
    weights, biases = [w.clone().requires_grad_() for w in nets[0]], [w.clone().requires_grad_() for w in nets[1]]
    A = wide(A, weights[0].shape[1])
    rate, steps, done = c["rate"] * np.exp(-(c["epochs"] - 1) / DECAY_EPOCHS), LAST_EPOCHS * (len(A) // BATCH), 0
    random = torch.Generator(DEVICE).manual_seed(SEED + 99)
    for _ in range(LAST_EPOCHS):
        order = torch.stack([torch.randperm(len(A), generator=random, device=DEVICE) for _ in range(len(weights[0]))])
        for start in range(0, len(A) - BATCH + 1, BATCH):
            rows, step = order[:, start:start + BATCH], float(rate * end ** (done / steps))
            out = forward(weights, biases, A[rows])
            loss = torch.nn.functional.cross_entropy(out.reshape(-1, len(CLASSES)), b[rows].reshape(-1), reduction="sum") / BATCH
            slopes = torch.autograd.grad(loss, weights + biases)
            with torch.no_grad():
                for w, g in zip(weights, slopes):
                    w -= step * (g + c["penalty"] * w)
                for w, g in zip(biases, slopes[len(weights):]):
                    w -= step * g
            done += 1
    return [w.detach() for w in weights], [w.detach() for w in biases]


def fit_with(X, y, architectures):
    parts = make_parts(X, y)
    c, table = select(parts, architectures)
    seeds = range(SEED, SEED + FACTOR_STARTS)
    before, after = np.zeros((FACTOR_STARTS, len(y), 3)), np.zeros((FACTOR_STARTS, len(y), 3))
    for nets, (A, b, C, _, outside) in zip(first_part([(A, b) for A, b, *_ in parts], c, seeds), parts):
        C = wide(C, nets[0][0].shape[1])
        before[:, outside], after[:, outside] = probabilities(nets, C), probabilities(last_part(nets, A, b, c, END), C)
    truth = np.tile(y.to_numpy(), FACTOR_STARTS)
    factors, inner = choose_factors(truth, after.reshape(-1, 3))
    earlier, _ = choose_factors(truth, before.reshape(-1, 3))    # for the comparison in explain
    del parts
    columns = encoder(X).fit(X)
    A, b = dense(columns, X), codes(y)
    nets = last_part(first_part([(A, b)], c, [SEED])[0], A, b, c, END)
    return {"columns": columns, "nets": nets, "chosen": c, "table": table, "factors": factors, "inner urgency": inner,
            "factors without last epochs": earlier}


def fit(X_train, y_train):
    return fit_with(X_train, y_train, HIDDEN)


def predict(model, X):
    p = probabilities(model["nets"], dense(model["columns"], X))[0]
    return choose(p, model["factors"]), p


def explain(folds):
    out = {}
    for f in folds:
        m, y = f.model, f.y_valid.to_numpy()
        A, b, V = dense(m["columns"], f.X_train), codes(f.y_train), dense(m["columns"], f.X_valid)
        found = {"chosen": m["chosen"], "chosen factors": m["factors"], "factors without last epochs": m["factors without last epochs"],
                 "inner urgency": m["inner urgency"], "inner cross-entropy and epochs": m["table"],
                 "network": measure(y, f.class_scores, m["factors"]),
                 "network, training": measure(f.y_train, probabilities(m["nets"], A)[0], m["factors"])}
        flat = fit_with(f.X_train, f.y_train, [()])
        found["no hidden layer, chosen"] = flat["chosen"]
        for name, model in (("hidden layer", m), ("no hidden layer", flat)):
            c = model["chosen"]
            nets = first_part([(A, b)], c, range(1, 9))[0]
            versions = {"without last epochs": (nets, model["factors without last epochs"]),
                        "falling rate": (last_part(nets, A, b, c, END), model["factors"]),
                        "unchanged rate": (last_part(nets, A, b, c, 1), model["factors without last epochs"])}
            means = {}
            for version, (n, factors) in versions.items():
                p = probabilities(n, V)
                rows = [measure(y, q, factors) for q in p]
                means[version] = average(rows)
                found[f"{name}, {version}: average of 8 starts"] = means[version]
                found[f"{name}, {version}: spread of urgency, ROC-AUC <30"] = [
                    float(np.std([r[k] for r in rows], ddof=1)) for k in ("urgency", "ROC-AUC <30")]
                found[f"{name}, {version}: spread of the average probability of each class"] = p.mean(axis=1).std(axis=0, ddof=1)
                found[f"{name}, {version}: 8 starts averaged"] = measure(y, p.mean(axis=0), factors)
            for version in ("falling rate", "unchanged rate"):
                found[f"{name}, gain of last epochs with {version}"] = {k: means[version][k] - means["without last epochs"][k] for k in ORDER}
        out[f"fold {f.number}"] = found
    return out
