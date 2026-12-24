"""The same network trained from 16 random starts; their probabilities are averaged before the final class is chosen."""
import numpy as np
import torch

from common.data import CLASSES
from common.folds import SEED, inner_splits
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors
from experiments.multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import BATCH, DECAY_EPOCHS, DEVICE, HIDDEN, ORDER, average, codes, dense, encoder, forward, held_out, make_parts, measure, probabilities, select, starts, train

NAME = "multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: the urgency score is higher than that of the logistic regression with chosen cut-offs on every fold, and on average
higher than that of one network.
Why: one network ends at a random level: the average probability it gives to a class differs by about 0.02 between starts, so the cut-offs
chosen on other networks do not fit it. (a) Averaging removes this shared shift, and that gives most of the gain in urgency; the ranking
improves only a little. (b) The shift comes from the last noisy steps of stochastic gradient descent, not from different local optima,
because it is as large without a hidden layer, where there is only one optimum.
Wrong if: the urgency score is not higher than that of the logistic regression on every fold. (a) is wrong if single networks whose level
is corrected with the training rows gain less than half of what averaging gains. (b) is wrong if a few more epochs with a learning rate
that falls to almost zero remove less than half of the difference in level between starts."""
COMPARE_TO = ["multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5, 9]
MEMORY_GB = 6
GPU = True

NETWORKS = 16


def fit(X_train, y_train):
    parts = make_parts(X_train, y_train)
    chosen, table = select(parts, HIDDEN)    # exactly as for one network
    seeds = range(SEED, SEED + NETWORKS)
    p = held_out(parts, y_train, chosen, seeds)
    factors, inner = choose_factors(y_train, p.mean(axis=0))
    # For comparison only: cut-offs that suit single networks.
    single, _ = choose_factors(np.tile(y_train.to_numpy(), 4), p[:4].reshape(-1, 3))
    del parts
    columns = encoder(X_train).fit(X_train)
    nets = train(dense(columns, X_train), codes(y_train), chosen["hidden"], starts(chosen, seeds), chosen["epochs"])
    return {"columns": columns, "nets": nets, "chosen": chosen, "table": table, "factors": factors, "inner urgency": inner,
            "single factors": single}


def predict(model, X):
    p = probabilities(model["nets"], dense(model["columns"], X)).mean(axis=0)
    return choose(p, model["factors"]), p


def cool_down(nets, A, b, chosen, epochs=4):
    """Goes on training while the learning rate falls from where it was to 1% of that."""
    weights, biases = [w.clone().requires_grad_() for w in nets[0]], [w.clone().requires_grad_() for w in nets[1]]
    rate, steps, done = chosen["rate"] * np.exp(-(chosen["epochs"] - 1) / DECAY_EPOCHS), epochs * (len(A) // BATCH), 0
    random = torch.Generator(DEVICE).manual_seed(SEED + 99)
    for _ in range(epochs):
        order = torch.stack([torch.randperm(len(A), generator=random, device=DEVICE) for _ in range(len(weights[0]))])
        for start in range(0, len(A) - BATCH + 1, BATCH):
            rows, step = order[:, start:start + BATCH], float(rate * 0.01 ** (done / steps))
            out = forward(weights, biases, A[rows])
            loss = torch.nn.functional.cross_entropy(out.reshape(-1, len(CLASSES)), b[rows].reshape(-1), reduction="sum") / BATCH
            slopes = torch.autograd.grad(loss, weights + biases)
            with torch.no_grad():
                for w, g in zip(weights, slopes):
                    w -= step * (g + chosen["penalty"] * w)
                for w, g in zip(biases, slopes[len(weights):]):
                    w -= step * g
            done += 1
    return [w.detach() for w in weights], [w.detach() for w in biases]


def level(p, shares):
    """Factors that make the average probability of each class equal to its share of the training rows."""
    c = np.ones(3)
    for _ in range(200):
        q = p * c
        c *= shares / (q / q.sum(axis=1, keepdims=True)).mean(axis=0)
        c /= c[0]
    return c


def corrected(p, c):
    q = p * c
    return q / q.sum(axis=1, keepdims=True)


def explain(folds):
    out = {}
    for f in folds:
        m, y, c = f.model, f.y_valid.to_numpy(), f.model["chosen"]
        A, b, V = dense(m["columns"], f.X_train), codes(f.y_train), dense(m["columns"], f.X_valid)
        shares = np.array([(f.y_train == k).mean() for k in CLASSES])
        fitted, p = probabilities(m["nets"], A), probabilities(m["nets"], V)
        found = {"chosen": c, "chosen factors": m["factors"], "factors for single networks": m["single factors"],
                 "inner urgency": m["inner urgency"], "inner cross-entropy and epochs": m["table"],
                 "average of 16": measure(y, f.class_scores, m["factors"]),
                 "average of 16, training": measure(f.y_train, fitted.mean(axis=0), m["factors"]),
                 "best urgency possible on this fold": choose_factors(y, f.class_scores)[1]}

        def single(name, q, factors):
            rows = [measure(y, v, factors) for v in q]
            found[f"{name}: average"] = average(rows)
            found[f"{name}: spread"] = {k: float(np.std([r[k] for r in rows], ddof=1)) for k in ORDER}
            found[f"{name}: spread of the average probability of each class"] = q.mean(axis=1).std(axis=0, ddof=1)
            found[f"{name}: spread of one patient's probabilities"] = q.std(axis=0, ddof=1).mean(axis=0)

        single("16 single networks", p, m["single factors"])
        # (a) the level only: each network is corrected with its own training rows, without averaging anything
        fixes = [level(q, shares) for q in fitted]
        fixed = np.array([corrected(q, k) for q, k in zip(p, fixes)])
        single("single networks with corrected level", fixed, m["factors"])
        found["average of 16 with corrected level"] = measure(y, corrected(p.mean(axis=0), level(fitted.mean(axis=0), shares)), m["factors"])
        found["averages of fewer networks"] = {
            str(n): average([measure(y, p[i:i + n].mean(axis=0), m["factors"]) for i in range(0, NETWORKS, n)]) for n in (2, 4, 8)}

        # (b) the last noisy steps
        cool = probabilities(cool_down(m["nets"], A, b, c), V)
        single("single networks after cooling down", cool, m["factors"])
        found["average of 16 after cooling down"] = measure(y, cool.mean(axis=0), m["factors"])

        # The remedy of the lecture instead: keep the start that is best on held-out training rows
        inside, outside = inner_splits(f.X_train, f.y_train, 5)[0]
        nets = train(A[inside], b[inside], c["hidden"], starts(c, range(NETWORKS)), c["epochs"])
        h, v, truth = probabilities(nets, A[outside]), probabilities(nets, V), f.y_train.iloc[outside]
        scores = [measure(truth, q, m["single factors"]) for q in h]
        all_starts = [measure(y, q, m["single factors"]) for q in v]
        found["trained on 80% of the training rows"] = {
            "average start": average(all_starts), "average of 16": measure(y, v.mean(axis=0), m["factors"]),
            "best start by held-out cross-entropy": all_starts[int(np.argmin([s["cross-entropy"] for s in scores]))],
            "best start by held-out urgency": all_starts[int(np.argmax([s["urgency"] for s in scores]))]}
        out[f"fold {f.number}"] = found
    return out
