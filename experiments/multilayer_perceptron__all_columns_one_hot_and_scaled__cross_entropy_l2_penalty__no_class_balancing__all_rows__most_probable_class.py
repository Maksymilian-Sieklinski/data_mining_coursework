"""A multilayer perceptron on exactly the inputs of the first logistic regression."""
import itertools

import numpy as np
import torch
from sklearn.compose import make_column_transformer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.scores import all_scores

NAME = "multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the logistic regression on the same inputs on every fold.
Why: the hidden layer learns combinations of columns (interactions) and curved effects of single columns, such as the
number of earlier visits, that a linear model cannot represent; combinations matter more than curves.
Wrong if: ROC-AUC of <30 is not higher on every fold. The reason is wrong if a network without hidden layer that is
trained in the same way gains as much (then the gain is only better regularisation), or if the gain disappears
once numeric columns are also given as bins to both networks (then only curves mattered, not combinations)."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class"]
LECTURES = [2, 3, 5, 9]
MEMORY_GB = 5

BATCH = 128
DECAY_EPOCHS = 10       # learning rate alpha0 * exp(-epoch / 10)
MAX_EPOCHS = 40
PATIENCE = 4
INNER = 2               # inner splits used, of 5
WIDTHS = [(16,), (64,), (256,), (64, 32)]
RATES = [0.03, 0.1]
PENALTIES = [1e-4, 1e-3, 3e-3]


def encoder(X, bins=False):
    numbers = [c for c in X if X[c].dtype != object]
    texts = [c for c in X if X[c].dtype == object]
    parts = [(StandardScaler(), numbers),
             (OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist"), texts)]
    if bins:    # the same numbers once more as steps, so that a linear model can follow curves
        parts.append((KBinsDiscretizer(10, encode="onehot", strategy="quantile", quantile_method="averaged_inverted_cdf"), numbers))
        # Counts of earlier visits are mostly 0, so quantiles give them few steps; exact small values are added.
        visits = ["number_inpatient", "number_emergency", "number_outpatient"]
        parts.append((OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist"), visits))
    return make_column_transformer(*parts, sparse_threshold=0)


def dense(columns, X):
    return torch.tensor(np.asarray(columns.transform(X), dtype=np.float32))


def codes(y):
    return torch.tensor(np.array([CLASSES.index(v) for v in y]))


def network(n_inputs, hidden, seed):
    torch.manual_seed(seed)
    layers, size = [], n_inputs
    for units in hidden:
        layer = torch.nn.Linear(size, units)
        torch.nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        torch.nn.init.zeros_(layer.bias)
        layers += [layer, torch.nn.ReLU()]
        size = units
    return torch.nn.Sequential(*layers, torch.nn.Linear(size, len(CLASSES)))


def outputs(net, A):
    with torch.no_grad():
        return torch.softmax(net(A), dim=1).numpy().astype(float)


def loss_of(net, A, b):
    with torch.no_grad():
        return float(torch.nn.functional.cross_entropy(net(A), b))


def train(A, b, hidden, rate, penalty, epochs, seed=SEED, watch=None):
    """Plain stochastic gradient descent. With `watch` it stops early and returns (best loss, best epoch)."""
    net = network(A.shape[1], hidden, seed)
    decayed = [p for p in net.parameters() if p.ndim == 2]
    free = [p for p in net.parameters() if p.ndim == 1]
    optimiser = torch.optim.SGD([{"params": decayed, "weight_decay": penalty}, {"params": free}], lr=rate)
    order = torch.Generator().manual_seed(seed)
    best = (np.inf, 0)
    for epoch in range(1, epochs + 1):
        for group in optimiser.param_groups:
            group["lr"] = rate * np.exp(-(epoch - 1) / DECAY_EPOCHS)
        for rows in torch.randperm(len(A), generator=order).split(BATCH):
            optimiser.zero_grad()
            torch.nn.functional.cross_entropy(net(A[rows]), b[rows]).backward()
            optimiser.step()
        if watch is not None:
            loss = loss_of(net, *watch)
            if loss < best[0]:
                best = (loss, epoch)
            if not np.isfinite(loss) or epoch - best[1] >= PATIENCE:
                break
    return best if watch is not None else net


def select(X, y, widths, bins=False):
    """Chooses width, learning rate, penalty and epochs by cross-entropy on inner patient-safe splits."""
    parts = []
    for inside, outside in inner_splits(X, y)[:INNER]:
        columns = encoder(X, bins).fit(X.iloc[inside])
        parts.append((dense(columns, X.iloc[inside]), codes(y.iloc[inside]),
                      dense(columns, X.iloc[outside]), codes(y.iloc[outside])))
    tried = {}

    def score(hidden, rate, penalty):
        key = (hidden, rate, penalty)
        if key not in tried:
            runs = [train(A, b, hidden, rate, penalty, MAX_EPOCHS, watch=(C, d)) for A, b, C, d in parts]
            tried[key] = (float(np.mean([r[0] for r in runs])), max(1, round(np.mean([r[1] for r in runs]))))

    for key in itertools.product(widths, RATES, PENALTIES):
        score(*key)
    for _ in range(6):    # widen the range while the winner is at its edge
        hidden, rate, penalty = best = min(tried, key=lambda k: tried[k][0])
        near = [(hidden, rate * f, penalty) for f in (1 / 3, 3)] + [(hidden, rate, penalty * f) for f in (1 / 3, 3)]
        rates, penalties = [k[1] for k in tried], [k[2] for k in tried]
        near = [k for k in near if not min(rates) <= k[1] <= max(rates) or not min(penalties) <= k[2] <= max(penalties)]
        near = [k for k in near if k[1] <= 1]
        if not near:
            break
        for key in near:
            score(*key)
        if min(tried, key=lambda k: tried[k][0]) == best:
            break
    best = min(tried, key=lambda k: tried[k][0])
    table = {f"{list(h)} rate {r:.3g} penalty {p:.3g}": [round(v[0], 5), v[1]] for (h, r, p), v in tried.items()}
    return {"hidden": best[0], "rate": best[1], "penalty": best[2], "epochs": tried[best][1]}, table


def fit_chosen(X, y, chosen, bins=False, seed=SEED):
    columns = encoder(X, bins).fit(X)
    net = train(dense(columns, X), codes(y), chosen["hidden"], chosen["rate"], chosen["penalty"], chosen["epochs"], seed)
    return {"columns": columns, "net": net, "chosen": chosen}


def fit(X_train, y_train):
    chosen, table = select(X_train, y_train, WIDTHS)
    return {**fit_chosen(X_train, y_train, chosen), "table": table}


def probabilities(model, X):
    return outputs(model["net"], dense(model["columns"], X))


def predict(model, X):
    p = probabilities(model, X)
    return np.array(CLASSES)[p.argmax(axis=1)], p


def pairs(y, p):
    found = {}
    for a, b in ((2, 0), (2, 1), (1, 0)):
        keep = np.isin(y, [CLASSES[a], CLASSES[b]])
        ratio = np.log(p[keep, a] + 1e-12) - np.log(p[keep, b] + 1e-12)
        found[f"{CLASSES[a]} against {CLASSES[b]}"] = float(roc_auc_score(y[keep] == CLASSES[a], ratio))
    return found


def ranking(y, p, shares):
    """What a model learned, plus the urgency score with probabilities divided by the class shares."""
    y = np.asarray(y)
    s = all_scores(y, np.array(CLASSES)[(p / shares).argmax(axis=1)], p)
    log_loss = -np.log(p[np.arange(len(y)), codes(y).numpy()] + 1e-12).mean()
    return {"ROC-AUC <30": s["ROC-AUC <30"], "ROC-AUC NO": s["ROC-AUC NO"], "ROC-AUC >30": s["ROC-AUC >30"], **pairs(y, p),
            "cross-entropy": float(log_loss), "urgency if divided by class shares": s["urgency"]}


def explain(folds):
    out = {}
    for f in folds:
        shares = np.array([(f.y_train == c).mean() for c in CLASSES])
        found = {"chosen": f.model["chosen"], "inner cross-entropy and epochs": f.model["table"],
                 "network, training": ranking(f.y_train, probabilities(f.model, f.X_train), shares),
                 "network": ranking(f.y_valid, f.class_scores, shares)}
        linear, table = select(f.X_train, f.y_train, [()])
        linear_bins, table_bins = select(f.X_train, f.y_train, [()], bins=True)
        found["chosen without hidden layer"] = linear
        found["chosen without hidden layer, with bins"] = linear_bins
        found["best inner cross-entropy without hidden layer"] = min(v[0] for v in table.values())
        found["best inner cross-entropy without hidden layer, with bins"] = min(v[0] for v in table_bins.values())

        def score(chosen, bins, seed):
            model = fit_chosen(f.X_train, f.y_train, chosen, bins, seed)
            return ranking(f.y_valid, probabilities(model, f.X_valid), shares)

        # Seeds change the random start and the order of the rows.
        for name, chosen, bins in (("network", f.model["chosen"], False), ("no hidden layer", linear, False),
                                   ("network with bins", f.model["chosen"], True), ("no hidden layer with bins", linear_bins, True)):
            found[f"{name}, seeds 1 to 3"] = [score(chosen, bins, seed) for seed in (1, 2, 3)]
        out[f"fold {f.number}"] = found
    return out
