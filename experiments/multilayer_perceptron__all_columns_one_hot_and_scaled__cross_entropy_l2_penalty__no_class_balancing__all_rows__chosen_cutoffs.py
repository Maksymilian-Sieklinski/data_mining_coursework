"""Fair try of a multilayer perceptron: more settings, several starts per setting, and chosen class cut-offs."""
import itertools

import numpy as np
import torch
from sklearn.compose import make_column_transformer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.scores import all_scores
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors, cross_entropy, pairs

NAME = "multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: the urgency score is higher than that of the logistic regression with chosen cut-offs on every fold.
Why: (a) the hidden layer ranks every class better, and once the final class is chosen sensibly this ranking becomes urgency.
(b) The gain is smaller and less steady than the ranking suggests, because the general level of the probabilities differs between
random starts, so cut-offs chosen on some networks do not quite fit the next one.
Wrong if: the urgency score is not higher on every fold. (a) is wrong if the same network without hidden layer, tuned and given
cut-offs in the same way, has half or more of the gain. (b) is wrong if giving every random start its own best cut-offs does not
make the urgency score at least a third less spread between starts than one fixed set of cut-offs."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class", "linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5, 9]
MEMORY_GB = 6
GPU = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 128
DECAY_EPOCHS = 10       # learning rate alpha0 * exp(-epoch / 10)
MAX_EPOCHS = 25
SPLITS = 3
STARTS = 2              # random starts per setting and split during selection
HIDDEN = [(64,), (256,), (64, 32), (256, 64)]    # doubled while the largest of its depth wins
RATES = [0.05, 0.1, 0.2]
PENALTIES = [1e-4, 3e-4, 1e-3, 3e-3]
FACTOR_STARTS = 4       # random starts whose held-out probabilities choose the cut-offs


def encoder(X):
    numbers = [c for c in X if X[c].dtype != object]
    texts = [c for c in X if X[c].dtype == object]
    return make_column_transformer(
        (StandardScaler(), numbers),
        (OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist"), texts), sparse_threshold=0)


def dense(columns, X):
    return torch.tensor(np.asarray(columns.transform(X), dtype=np.float32), device=DEVICE)


def codes(y):
    return torch.tensor(np.array([CLASSES.index(v) for v in y]), device=DEVICE)


def forward(weights, biases, z):
    """`z` is (networks, rows, inputs), or (rows, inputs) shared by all networks."""
    if z.ndim == 2:
        z = z.expand(len(weights[0]), *z.shape)
    for k, (w, b) in enumerate(zip(weights, biases)):
        z = torch.baddbmm(b, z, w)
        if k < len(weights) - 1:
            z = torch.relu(z)
    return z


def probabilities(nets, A):
    """(networks, rows, classes)"""
    with torch.no_grad():
        return torch.cat([torch.softmax(forward(*nets, part), dim=2) for part in A.split(2048)], dim=1).cpu().numpy().astype(float)


def train(A, b, hidden, settings, epochs, watch=None):
    """Trains one independent network per setting (rate, penalty, start) side by side on the graphics card, by plain stochastic
    gradient descent. With `watch` it also returns the cross-entropy on those rows after every epoch."""
    sizes, P, n = [A.shape[1], *hidden, len(CLASSES)], len(settings), len(A)
    makers = [torch.Generator().manual_seed(int(s)) for _, _, s in settings]
    orders = [torch.Generator(DEVICE).manual_seed(int(s)) for _, _, s in settings]
    # He initialisation; the same start gives the same first weights for every rate and penalty.
    weights = [torch.stack([torch.randn(i, o, generator=g) * (2 / i) ** 0.5 for g in makers]).to(DEVICE).requires_grad_()
               for i, o in zip(sizes, sizes[1:])]
    biases = [torch.zeros(P, 1, o, device=DEVICE, requires_grad=True) for o in sizes[1:]]
    rate = torch.tensor([s[0] for s in settings], device=DEVICE, dtype=torch.float32)[:, None, None]
    penalty = torch.tensor([s[1] for s in settings], device=DEVICE, dtype=torch.float32)[:, None, None]
    curve = []
    for epoch in range(epochs):
        step = rate * float(np.exp(-epoch / DECAY_EPOCHS))
        order = torch.stack([torch.randperm(n, generator=g, device=DEVICE) for g in orders])
        for start in range(0, n - BATCH + 1, BATCH):
            rows = order[:, start:start + BATCH]
            out = forward(weights, biases, A[rows])
            loss = torch.nn.functional.cross_entropy(out.reshape(-1, len(CLASSES)), b[rows].reshape(-1), reduction="sum") / BATCH
            slopes = torch.autograd.grad(loss, weights + biases)
            with torch.no_grad():
                for w, g in zip(weights, slopes):
                    w -= step * (g + penalty * w)
                for w, g in zip(biases, slopes[len(weights):]):
                    w -= step * g
        if watch is not None:
            C, d = watch
            with torch.no_grad():
                losses = sum(torch.nn.functional.cross_entropy(
                    forward(weights, biases, c).reshape(-1, len(CLASSES)), e.repeat(P), reduction="none").view(P, -1).sum(1)
                    for c, e in zip(C.split(2048), d.split(2048)))
            curve.append((losses / len(d)).cpu().numpy())
    nets = ([w.detach() for w in weights], [w.detach() for w in biases])
    return (nets, np.array(curve)) if watch is not None else nets


def make_parts(X, y):
    parts = []
    for inside, outside in inner_splits(X, y, SPLITS):
        columns = encoder(X).fit(X.iloc[inside])
        parts.append((dense(columns, X.iloc[inside]), codes(y.iloc[inside]),
                      dense(columns, X.iloc[outside]), codes(y.iloc[outside]), outside))
    return parts


def select(parts, architectures):
    """Layers, rate, penalty and epochs with the lowest held-out cross-entropy, averaged over splits and starts."""
    tried = {}

    def score(hidden, pairs_):
        pairs_ = [k for k in pairs_ if (hidden, *k) not in tried]
        if not pairs_:
            return
        settings = [(r, p, SEED + s) for r, p in pairs_ for s in range(STARTS)]
        curves = np.mean([train(A, b, hidden, settings, MAX_EPOCHS, (C, d))[1] for A, b, C, d, _ in parts], axis=0)
        curves = np.nan_to_num(curves.reshape(MAX_EPOCHS, len(pairs_), STARTS).mean(axis=2), nan=np.inf)
        for i, k in enumerate(pairs_):
            tried[(hidden, *k)] = (float(curves[:, i].min()), int(curves[:, i].argmin()) + 1)

    for hidden in architectures:
        score(hidden, list(itertools.product(RATES, PENALTIES)))
    for _ in range(5):    # widen the range while the winner is at its edge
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


def starts(chosen, seeds):
    return [(chosen["rate"], chosen["penalty"], s) for s in seeds]


def held_out(parts, y, chosen, seeds):
    """(starts, rows, classes): probabilities of every training row from networks that did not see its patient."""
    out = np.zeros((len(seeds), len(y), 3))
    for A, b, C, _, outside in parts:
        out[:, outside] = probabilities(train(A, b, chosen["hidden"], starts(chosen, seeds), chosen["epochs"]), C)
    return out


def fit_with(X, y, architectures):
    parts = make_parts(X, y)
    chosen, table = select(parts, architectures)
    p = held_out(parts, y, chosen, range(SEED, SEED + FACTOR_STARTS))
    # One set of cut-offs that suits several random starts at once.
    factors, inner = choose_factors(np.tile(y.to_numpy(), FACTOR_STARTS), p.reshape(-1, 3))
    del parts
    columns = encoder(X).fit(X)
    A = dense(columns, X)
    nets = train(A, codes(y), chosen["hidden"], starts(chosen, [SEED]), chosen["epochs"])
    return {"columns": columns, "nets": nets, "chosen": chosen, "table": table, "factors": factors, "inner urgency": inner}


def fit(X_train, y_train):
    return fit_with(X_train, y_train, HIDDEN)


def predict(model, X):
    p = probabilities(model["nets"], dense(model["columns"], X))[0]
    return choose(p, model["factors"]), p


ORDER = ["urgency", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30", "<30 against NO", "<30 against >30", ">30 against NO", "cross-entropy",
         "F1 NO", "F1 >30", "F2 <30", "recall <30", "precision <30"]


def measure(y, p, factors):
    y = np.asarray(y)
    s = {**all_scores(y, choose(p, factors), p), **pairs(y, p), "cross-entropy": cross_entropy(y, p)}
    return {k: float(s[k]) for k in ORDER}


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def explain(folds):
    out = {}
    for f in folds:
        m, y = f.model, f.y_valid.to_numpy()
        A, b, V = dense(m["columns"], f.X_train), codes(f.y_train), dense(m["columns"], f.X_valid)
        found = {"chosen": m["chosen"], "chosen factors": m["factors"], "inner urgency": m["inner urgency"],
                 "inner cross-entropy and epochs": m["table"], "network": measure(y, f.class_scores, m["factors"]),
                 "network, training": measure(f.y_train, probabilities(m["nets"], A)[0], m["factors"]),
                 "best factors on this fold itself": choose_factors(y, f.class_scores)}

        # (a) the same without hidden layer, and both with several random starts
        flat = fit_with(f.X_train, f.y_train, [()])
        found["no hidden layer, chosen"] = {**flat["chosen"], "factors": flat["factors"]}
        seeds = range(1, 9)
        scores = {}
        for name, model in (("hidden layer", m), ("no hidden layer", flat)):
            c = model["chosen"]
            p = probabilities(train(A, b, c["hidden"], starts(c, seeds), c["epochs"]), V)
            scores[name] = [measure(y, q, model["factors"]) for q in p]
            found[f"{name}, average of the scores of 8 starts"] = average(scores[name])
            found[f"{name}, spread between starts"] = {k: float(np.std([s[k] for s in scores[name]], ddof=1)) for k in ORDER}
            # (b) every start gets the cut-offs that suit it best on this fold (only possible after seeing the answers)
            own = [choose_factors(y, q)[1] for q in p]
            found[f"{name}, urgency with own best factors: average, spread"] = [float(np.mean(own)), float(np.std(own, ddof=1))]
            found[f"{name}, average probability of each class: spread between starts"] = p.mean(axis=1).std(axis=0, ddof=1)
            found[f"{name}, spread of one patient's probabilities between starts"] = p.std(axis=0, ddof=1).mean(axis=0)
        found["hidden layer minus no hidden layer, averages of 8 starts"] = {
            k: average(scores["hidden layer"])[k] - average(scores["no hidden layer"])[k] for k in ORDER}
        out[f"fold {f.number}"] = found
    return out
