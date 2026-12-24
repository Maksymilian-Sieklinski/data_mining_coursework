"""Two separate groups of 16 averaged networks: does the patient return, and if so, within 30 days?"""
import itertools

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors
from experiments.multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import BATCH, DECAY_EPOCHS, DEVICE, codes, dense, encoder, forward, measure, probabilities

NAME = "multilayer_perceptrons_for_returning_then_multilayer_perceptrons_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the 16 averaged networks for three classes on every fold.
Why: the loss of a network for three classes is exactly the loss of 'returns or not' plus, for returning patients, the loss of 'within 30
days or not'. The first question has more rows and a stronger signal, so it (a) shapes the shared hidden layer and (b) decides the shared
penalty and number of epochs. A network that only sees returning patients can learn what matters for timing, such as effects that change
with the discharge destination, which the shared network ranks worse than products of columns do.
Wrong if: ROC-AUC of <30 is not higher on every fold. The reason is wrong if the separate network does not rank <30 against >30 better on
every fold. (a) is wrong if giving the timing part of the loss 3 or 10 times the weight in the shared network does not improve that pair.
(b) is wrong if the timing network does as well with the settings of the network for returning."""
COMPARE_TO = ["multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
USES = ["linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5, 9]
MEMORY_GB = 6
GPU = True

NETWORKS = 16
MAX_EPOCHS = 25
SPLITS = 3
STARTS = 2
HIDDEN = [(64,), (256,), (256, 64)]
RATES = [0.1, 0.2]
PENALTIES = [1e-3, 3e-3]


def plain_loss(out, target):
    return torch.nn.functional.cross_entropy(out.reshape(-1, out.shape[-1]), target.reshape(-1), reduction="none").view(target.shape)


def weighted_loss(weight):
    """Three classes: loss of returning, plus `weight` times the loss of timing. With weight 1 this is the usual cross-entropy.
    `weight` is one number per network."""
    def loss(out, target):
        logs = torch.log_softmax(out, dim=-1)
        returning = torch.logsumexp(logs[..., 1:], dim=-1)
        whether = -torch.where(target == 0, logs[..., 0], returning)
        when = -(logs.gather(-1, target[..., None])[..., 0] - returning) * (target > 0)
        return whether + weight * when
    return loss


def wide(A, m):
    """Adds empty columns up to `m`: splits can differ by a few rare categories."""
    return torch.nn.functional.pad(A, (0, m - A.shape[1]))


def train(tables, outputs, hidden, settings, epochs, watches=None, loss_of=plain_loss):
    """As in the network for three classes, but for any number of outputs and any loss. All settings are trained on every table
    (rows, targets), all side by side, which is only a faster way to train the same independent networks. Returns the networks of
    each table, and with `watches` their losses after every epoch."""
    m, S = max(A.shape[1] for A, _ in tables), len(settings)
    A, b = torch.cat([wide(A, m) for A, _ in tables]), torch.cat([b for _, b in tables])
    lengths = [len(b) for _, b in tables]
    offsets, steps = np.cumsum([0, *lengths[:-1]]), min(lengths) // BATCH
    sizes, owners = [m, *hidden, outputs], [(k, s) for k in range(len(tables)) for s in settings]
    P = len(owners)
    makers = [torch.Generator().manual_seed(int(s[2])) for _, s in owners]
    orders = [torch.Generator(DEVICE).manual_seed(int(s[2])) for _, s in owners]

    def first(i, o, layer):
        inputs = [tables[k][0].shape[1] if layer == 0 else i for k, _ in owners]
        return torch.stack([torch.nn.functional.pad(torch.randn(j, o, generator=g) * (2 / j) ** 0.5, (0, 0, 0, i - j))
                            for j, g in zip(inputs, makers)]).to(DEVICE).requires_grad_()

    weights = [first(i, o, layer) for layer, (i, o) in enumerate(zip(sizes, sizes[1:]))]
    biases = [torch.zeros(P, 1, o, device=DEVICE, requires_grad=True) for o in sizes[1:]]
    rate = torch.tensor([s[0] for _, s in owners], device=DEVICE, dtype=torch.float32)[:, None, None]
    penalty = torch.tensor([s[1] for _, s in owners], device=DEVICE, dtype=torch.float32)[:, None, None]

    def of_table(k):
        return [w[k * S:(k + 1) * S].detach() for w in weights], [w[k * S:(k + 1) * S].detach() for w in biases]

    curve = []
    for epoch in range(epochs):
        step = rate * float(np.exp(-epoch / DECAY_EPOCHS))
        order = torch.stack([torch.randperm(lengths[k], generator=g, device=DEVICE)[:steps * BATCH] + int(offsets[k])
                             for (k, _), g in zip(owners, orders)])
        for start in range(0, steps * BATCH, BATCH):
            rows = order[:, start:start + BATCH]
            loss = loss_of(forward(weights, biases, A[rows]), b[rows]).sum() / BATCH
            slopes = torch.autograd.grad(loss, weights + biases)
            with torch.no_grad():
                for w, g in zip(weights, slopes):
                    w -= step * (g + penalty * w)
                for w, g in zip(biases, slopes[len(weights):]):
                    w -= step * g
        if watches is not None:
            with torch.no_grad():
                curve.append([(sum(loss_of(forward(*of_table(k), wide(c, m)), e.expand(S, -1)).sum(1)
                                   for c, e in zip(C.split(2048), d.split(2048))) / len(d)).cpu().numpy()
                              for k, (C, d) in enumerate(watches)])
    nets = [of_table(k) for k in range(len(tables))]
    return (nets, np.array(curve)) if watches is not None else nets


def select(parts):
    """Lowest held-out cross-entropy over splits and starts. `parts`: tables and 0/1 targets of one question."""
    tried = {}

    def score(hidden, options):
        options = [k for k in options if (hidden, *k) not in tried]
        if not options:
            return
        settings = [(r, p, SEED + s) for r, p in options for s in range(STARTS)]
        curves = train([(A, b) for A, b, _, _ in parts], 2, hidden, settings, MAX_EPOCHS, [(C, d) for _, _, C, d in parts])[1].mean(axis=1)
        curves = np.nan_to_num(curves.reshape(MAX_EPOCHS, len(options), STARTS).mean(axis=2), nan=np.inf)
        for i, k in enumerate(options):
            tried[(hidden, *k)] = (float(curves[:, i].min()), int(curves[:, i].argmin()) + 1)

    for hidden in HIDDEN:
        score(hidden, list(itertools.product(RATES, PENALTIES)))
    for _ in range(6):    # widen the range while the winner is at its edge
        hidden, rate, penalty = best = min(tried, key=lambda k: tried[k][0])
        rates, penalties = [k[1] for k in tried if k[0] == hidden], [k[2] for k in tried if k[0] == hidden]
        near = [(rate * f, penalty) for f in (1 / 2, 2) if not min(rates) <= rate * f <= max(rates)]
        near += [(rate, penalty * f) for f in (1 / 3, 3) if not min(penalties) <= penalty * f <= max(penalties)]
        score(hidden, near)
        same_depth = [h[0] for h, _, _ in tried if len(h) == len(hidden)]
        for factor, edge in ((2, max(same_depth)), (0.25, min(same_depth))):
            if hidden[0] == edge and 8 <= hidden[0] * factor <= 1024:
                score(tuple(int(h * factor) for h in hidden), [(rate, penalty)])
        if min(tried, key=lambda k: tried[k][0]) == best:
            break
    best = min(tried, key=lambda k: tried[k][0])
    table = {f"{list(h)} rate {r:.3g} penalty {p:.3g}": [round(v[0], 5), v[1]] for (h, r, p), v in tried.items()}
    return {"hidden": best[0], "rate": best[1], "penalty": best[2], "epochs": tried[best][1], "cross-entropy": tried[best][0]}, table


def group(tables, chosen, seeds):
    """16 random starts with the chosen settings, for each table."""
    return train(tables, 2, chosen["hidden"], [(chosen["rate"], chosen["penalty"], s) for s in seeds], chosen["epochs"])


def yes(nets, C):
    """Average probability of 'yes' over the networks."""
    return probabilities(nets, wide(C, nets[0][0].shape[1])).mean(axis=0)[:, 1]


def three(returning, early):
    return np.column_stack([1 - returning, returning * (1 - early), returning * early])


def fit(X_train, y_train):
    whether, when, places = [], [], []
    for inside, outside in inner_splits(X_train, y_train, SPLITS):
        columns = encoder(X_train).fit(X_train.iloc[inside])
        A, C = dense(columns, X_train.iloc[inside]), dense(columns, X_train.iloc[outside])
        b, d = codes(y_train.iloc[inside]), codes(y_train.iloc[outside])
        whether.append((A, (b > 0).long(), C, (d > 0).long()))
        when.append((A[b > 0], (b[b > 0] == 2).long(), C[d > 0], (d[d > 0] == 2).long()))
        places.append(outside)
    chosen, tables = {}, {}
    chosen["returning"], tables["returning"] = select(whether)
    chosen["early"], tables["early"] = select(when)
    seeds, p = range(SEED, SEED + NETWORKS), np.zeros((len(y_train), 3))
    first = group([(A, b) for A, b, _, _ in whether], chosen["returning"], seeds)
    second = group([(A, b) for A, b, _, _ in when], chosen["early"], seeds)
    for one, two, (_, _, C, _), outside in zip(first, second, whether, places):
        p[outside] = three(yes(one, C), yes(two, C))
    factors, inner = choose_factors(y_train, p)
    del whether, when
    columns = encoder(X_train).fit(X_train)
    A, b = dense(columns, X_train), codes(y_train)
    return {"columns": columns, "chosen": chosen, "tables": tables, "factors": factors, "inner urgency": inner,
            "returning": group([(A, (b > 0).long())], chosen["returning"], seeds)[0],
            "early": group([(A[b > 0], (b[b > 0] == 2).long())], chosen["early"], seeds)[0]}


def predict(model, X):
    V = dense(model["columns"], X)
    p = three(yes(model["returning"], V), yes(model["early"], V))
    return choose(p, model["factors"]), p


def explain(folds):
    other = {"shared networks": load(COMPARE_TO[0]), "logistic regression in two stages": load(COMPARE_TO[1]), "products": load(USES[0])}
    out = {}
    for f in folds:
        m, y = f.model, f.y_valid.to_numpy()
        back = y != "NO"
        elsewhere = (f.X_valid["discharge_disposition_id"] != "1").to_numpy()

        def two(returning, early):
            """ROC-AUC of both questions, and of timing by destination."""
            r = {"returning against NO": roc_auc_score(back, returning), "<30 against >30": roc_auc_score(y[back] == "<30", early[back])}
            for name, rows in (("home", ~elsewhere), ("elsewhere", elsewhere)):
                r[f"<30 against >30, {name}"] = roc_auc_score(y[back & rows] == "<30", early[back & rows])
            return {k: float(v) for k, v in r.items()}

        def split(p):
            p = np.maximum(p, 0.01) if (p <= 0).any() else p    # regression scores may be negative
            return 1 - p[:, 0], p[:, 2] / (p[:, 1] + p[:, 2])

        mine = split(f.class_scores)
        found = {"chosen": m["chosen"], "chosen factors": m["factors"], "inner urgency": m["inner urgency"],
                 "inner cross-entropy, returning": m["tables"]["returning"], "inner cross-entropy, early": m["tables"]["early"],
                 "separate networks": {**two(*mine), **measure(y, f.class_scores, m["factors"])}}
        parts = {}
        for name, t in other.items():
            parts[name] = split(t.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy(dtype=float))
            found[name] = two(*parts[name])
        shared = parts["shared networks"]
        # Which of the two questions makes the difference in ROC-AUC of <30?
        low = y == "<30"
        found["ROC-AUC of <30 by source of: returning, early"] = {
            f"{a}, {b}": float(roc_auc_score(low, r * e)) for a, r in (("shared", shared[0]), ("separate", mine[0]))
            for b, e in (("shared", shared[1]), ("separate", mine[1]))}

        A, b, V = dense(m["columns"], f.X_train), codes(f.y_train), dense(m["columns"], f.X_valid)
        A2, b2, seeds = A[b > 0], (b[b > 0] == 2).long(), range(NETWORKS)
        fitted = yes(m["early"], A2)
        found["separate, <30 against >30 on training rows"] = float(roc_auc_score(b2.cpu().numpy(), fitted))

        # (a) shared networks in which timing counts more; weight 1 is the usual loss with these settings. The learning rate is lowered for
        # larger weights, because the same rate made training diverge with weight 10.
        c, heavier = m["chosen"]["returning"], {1: 1, 3: 2, 10: 5}
        weight = torch.tensor([w for w in heavier for _ in seeds], device=DEVICE)[:, None]
        nets = train([(A, b)], 3, c["hidden"], [(c["rate"] / r, c["penalty"], s) for r in heavier.values() for s in seeds],
                     c["epochs"], loss_of=weighted_loss(weight))[0]
        q = probabilities(nets, V).reshape(len(heavier), NETWORKS, len(y), 3)
        usable = np.isfinite(q).all(axis=(2, 3))
        found["shared networks, number of 16 that did not diverge"] = usable.sum(axis=1)
        found["shared networks, timing loss times"] = {
            str(w): two(*split(q[i][usable[i]].mean(axis=0))) for i, w in enumerate(heavier) if usable[i].any()}
        # (b) the timing network with the settings of the other network, and with other penalties
        found["timing network with settings of returning"] = two(mine[0], yes(group([(A2, b2)], c, seeds)[0], V))
        own, times = m["chosen"]["early"], (0.1, 0.33, 3)
        nets = train([(A2, b2)], 2, own["hidden"], [(own["rate"], own["penalty"] * k, s) for k in times for s in seeds], own["epochs"])[0]
        early = probabilities(nets, V)[..., 1].reshape(len(times), NETWORKS, len(y)).mean(axis=1)
        found["timing network, penalty times"] = {str(k): two(mine[0], e) for k, e in zip(times, early)}
        out[f"fold {f.number}"] = found
    return out
