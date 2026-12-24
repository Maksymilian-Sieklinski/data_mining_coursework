"""Naive Bayes corrected twice: one weight per column, plus extra evidence from pairs of columns that occur together more
in one class than in another. Extra evidence of a pair = log p(a, b | class) - log p(a | class) - log p(b | class)."""
import numpy as np
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.scores import all_scores, urgency_score

NAME = "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same model without the pairs, on every fold.
Why: one weight per column repaired the counting of repeated evidence for <30, but that only removes the harm of dependence. Where
two columns depend on each other differently in the three classes, their combination is evidence in itself, which neither naive
Bayes nor any sum of one weight per category can use. Counting the pairs adds exactly this missing part.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if the pairs stand out no more often on the
real classes than on classes drawn from the model without pairs (in which no pair matters by construction)."""
COMPARE_TO = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_with_one_weight_per_column__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares",
              "logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares"]
LECTURES = [2, 3, 4, 5]
MEMORY_GB = 8

PAIRS = [10, 30, 100, 300]            # how many pairs are added
DRAWS = 3                             # explain: how many times classes are drawn from the model without pairs
CAUTION = [10, 50]                    # rows added to the seen and the expected count of each combination: pulls towards "no extra evidence"
PENALTIES = [1e-4, 1e-3, 1e-2]        # pulls the weights of the pairs towards 0
COLUMN_PENALTY, ALPHA = 1e-5, 1.0     # most often chosen in the experiment without pairs
MERGE_BELOW, BIN_SHARE = 50, 0.02


class Categories:
    """Turns every column into category numbers. Category 0 holds rare and unseen values."""

    def __init__(self, X, merge_below):
        self.edges, self.maps = {}, {}
        for c in X:
            if X[c].dtype != object:
                values, counts = np.unique(X[c], return_counts=True)
                edges, inside = [], 0
                for v, n in zip(values, counts):
                    inside += n
                    if inside >= BIN_SHARE * len(X):
                        edges.append(v)
                        inside = 0
                self.edges[c] = np.array(edges[:-1] if inside == 0 else edges)
            else:
                counts = X[c].value_counts()
                self.maps[c] = {v: i + 1 for i, v in enumerate(sorted(counts.index[counts >= merge_below]))}
        self.columns = list(X)
        self.sizes = [len(self.edges[c]) + 1 if c in self.edges else len(self.maps[c]) + 1 for c in self.columns]

    def __call__(self, X):
        return np.column_stack([
            np.searchsorted(self.edges[c], X[c].to_numpy(), side="left") if c in self.edges
            else X[c].map(self.maps[c]).fillna(0).to_numpy(int) for c in self.columns])


def class_numbers(y):
    return np.array([CLASSES.index(v) for v in y])


def column_evidence(codes, k, sizes, new):
    """Rows x columns x classes: log p(value | class), centred over the classes."""
    out = np.empty((*new.shape, 3), dtype=np.float32)
    for j, s in enumerate(sizes):
        n = np.bincount(codes[:, j] * 3 + k, minlength=3 * s).reshape(s, 3)
        t = np.log((n + ALPHA) / (n.sum(0) + ALPHA * s))
        out[:, j] = (t - t.mean(1, keepdims=True))[new[:, j]]
    return out


def pair_tables(codes, k, sizes, pair, caution, groups=None):
    """Tables of the extra evidence of a pair: log of (seen + caution) / (expected if independent within the class + caution),
    centred over the classes. With `groups`, one table per group, counted on the rows outside that group. Also returns the rows seen."""
    (i, j), g = pair, 1 if groups is None else groups.max() + 1
    cell = (codes[:, i] * sizes[j] + codes[:, j]) * 3 + k
    if groups is None:
        seen = np.bincount(cell, minlength=3 * sizes[i] * sizes[j]).reshape(1, sizes[i], sizes[j], 3)
    else:
        inside = np.bincount(groups * (3 * sizes[i] * sizes[j]) + cell, minlength=3 * g * sizes[i] * sizes[j])
        inside = inside.reshape(g, sizes[i], sizes[j], 3)
        seen = inside.sum(0) - inside
    expected = seen.sum(2)[:, :, None] * (seen.sum(1)[:, None] / seen.sum((1, 2))[:, None, None])
    t = np.log((seen + caution) / (expected + caution))
    return t - t.mean(3, keepdims=True), seen.sum(3, keepdims=True)


def additive_part(t, rows, rounds=15):
    """The closest table (weighted by rows) that is a sum of one value per category of each column."""
    a, b = np.zeros_like(t.sum(2, keepdims=True)), np.zeros_like(t.sum(1, keepdims=True))
    for _ in range(rounds):
        a = (rows * (t - b)).sum(2, keepdims=True) / np.maximum(rows.sum(2, keepdims=True), 1)
        b = (rows * (t - a)).sum(1, keepdims=True) / np.maximum(rows.sum(1, keepdims=True), 1)
    return a + b


def look_up(t, rows, codes, pair, groups, part):
    if part != "all":
        additive = additive_part(t, rows)
        t = additive if part == "additive" else t - additive
    return t[0 if groups is None else groups, codes[:, pair[0]], codes[:, pair[1]]].astype(np.float32)


def softmax(z):
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def fit_weights(E, k, columns, penalty, start=None):
    """Cross-entropy; the first `columns` weights are pulled towards 1, the others (pairs) towards 0. Convex, few weights:
    solved with Newton's method, halving a step that does not lower the loss."""
    n, m = E.shape[:2]
    hot = np.eye(3)[k]
    centre = np.r_[np.ones(columns), np.zeros(m - columns), 0, 0]
    strength = np.r_[np.full(columns, COLUMN_PENALTY), np.full(m - columns, penalty), 1e-9, 1e-9]
    F = np.concatenate([E, np.broadcast_to(np.eye(3, dtype=np.float32)[1:], (n, 2, 3))], axis=1).transpose(0, 2, 1).reshape(3 * n, m + 2)

    def loss(v):
        z = (F @ v.astype(np.float32)).reshape(n, 3).astype(float)
        z -= z.max(1, keepdims=True)
        log_p = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -(log_p * hot).sum() / n + (strength * (v - centre) ** 2).sum() / 2, np.exp(log_p)

    v = np.r_[centre[:m], np.log(hot.mean(0))[1:] - np.log(hot[:, 0].mean())] if start is None else start
    value, p = loss(v)
    for _ in range(50):
        gradient = ((p - hot) / n).ravel().astype(np.float32) @ F + strength * (v - centre)
        A = F * np.sqrt(p / n).ravel().astype(np.float32)[:, None]
        B = (F * (p / np.sqrt(n)).ravel().astype(np.float32)[:, None]).reshape(n, 3, m + 2).sum(1)
        step = np.linalg.solve((A.T @ A - B.T @ B).astype(float) + np.diag(strength + 1e-9), gradient)
        if gradient @ step < 2e-8:      # expected improvement of the loss: about half of this
            return v[:m], np.append(0, v[m:]), True
        size = 1.0
        while size > 1e-4:
            new_value, new_p = loss(v - size * step)
            if new_value < value:
                break
            size /= 2
        else:
            return v[:m], np.append(0, v[m:]), False
        v, value, p = v - size * step, new_value, new_p
    return v[:m], np.append(0, v[m:]), False


def scores_of(E, w, bias):
    return softmax(np.einsum("njk,j->nk", E, w, optimize=True) + bias)


def screen(codes, k, sizes, groups, residual, caution):
    """How strongly each pair's unseen evidence agrees with what the model without pairs got wrong (a z-value)."""
    z, usable = {}, [j for j in range(len(sizes)) if len(np.unique(codes[:, j])) > 1]
    for i in usable:
        for j in usable:
            if j < i:
                e = unseen_pair(codes, k, sizes, groups, (j, i), caution)
                g = (e * residual).sum(1)
                z[j, i] = g.sum() / np.sqrt((g ** 2).sum() + 1e-12)
    return z


def unseen_pair(codes, k, sizes, groups, pair, caution, part="all"):
    return look_up(*pair_tables(codes, k, sizes, pair, caution, groups), codes, pair, groups, part)


def prepare(X, y, cautions):
    """Everything about the training rows that does not depend on the number of pairs."""
    encoder, k = Categories(X, MERGE_BELOW), class_numbers(y)
    codes, splits = encoder(X), inner_splits(X, y)
    E = np.empty((*codes.shape, 3), dtype=np.float32)
    for a, b in splits:
        E[b] = column_evidence(codes[a], k[a], encoder.sizes, codes[b])
    groups = np.empty(len(k), dtype=int)
    for g, (_, b) in enumerate(splits):
        groups[b] = g
    w, bias, _ = fit_weights(E, k, E.shape[1], 0)
    residual = np.eye(3)[k] - scores_of(E, w, bias)
    data = {"encoder": encoder, "k": k, "codes": codes, "splits": splits, "groups": groups, "E": E, "w": w, "bias": bias, "screen": {}}
    for caution in cautions:
        z = screen(codes, k, encoder.sizes, groups, residual, caution)
        order = sorted(z, key=lambda q: -z[q])[:max(PAIRS)]
        data["screen"][caution] = (z, order)
    return data


def with_pairs(data, caution, new=None, pairs=None, part="all"):
    """Evidence of the columns followed by that of the pairs, best pair first."""
    codes, k, sizes = data["codes"], data["k"], data["encoder"].sizes
    order = data["screen"][caution][1][:pairs]
    if new is None:
        E = data["E"]
        parts = [unseen_pair(codes, k, sizes, data["groups"], q, caution, part) for q in order]
    else:
        E = column_evidence(codes, k, sizes, new)
        parts = [look_up(*pair_tables(codes, k, sizes, q, caution), new, q, None, part) for q in order]
    return np.concatenate([E, np.stack(parts, axis=1)], axis=1)


def fit(X_train, y_train):
    names, splits = np.array(CLASSES), inner_splits(X_train, y_train, 3)
    urgency, auc = np.zeros((2, len(CAUTION), len(PAIRS), len(PENALTIES)))
    without = np.zeros(2)
    for a, b in splits:
        data = prepare(X_train.iloc[a], y_train.iloc[a], CAUTION)
        k, y_b, m = data["k"], y_train.iloc[b], data["E"].shape[1]
        shares, new = np.bincount(k, minlength=3) / len(k), data["encoder"](X_train.iloc[b])

        def score(E, w, bias):
            p = scores_of(E, w, bias)
            return np.array([urgency_score(y_b, names[(p / shares).argmax(1)]), roc_auc_score(y_b == "<30", p[:, 2])]) / len(splits)

        for c, caution in enumerate(CAUTION):
            E, V = with_pairs(data, caution), with_pairs(data, caution, new)
            if c == 0:
                without += score(V[:, :m], data["w"], data["bias"])
            for i, n in enumerate(PAIRS):
                for j, penalty in enumerate(PENALTIES):
                    w, bias, _ = fit_weights(E[:, :m + n], k, m, penalty)
                    urgency[c, i, j], auc[c, i, j] = np.array([urgency[c, i, j], auc[c, i, j]]) + score(V[:, :m + n], w, bias)
    c, i, j = np.unravel_index(urgency.argmax(), urgency.shape)
    data = prepare(X_train, y_train, [CAUTION[c]])
    m = data["E"].shape[1]
    w, bias, success = fit_weights(with_pairs(data, CAUTION[c], pairs=PAIRS[i]), data["k"], m, PENALTIES[j])
    return {"data": data, "weights": w, "bias_": bias, "caution": CAUTION[c], "pairs": PAIRS[i], "penalty": PENALTIES[j],
            "converged": success, "shares": np.bincount(data["k"], minlength=3) / len(y_train),
            "inner urgency [caution][pairs][penalty]": urgency, "inner ROC-AUC <30 [caution][pairs][penalty]": auc,
            "inner urgency and ROC-AUC <30 without pairs": without}


def predict(model, X):
    E = with_pairs(model["data"], model["caution"], model["data"]["encoder"](X), model["pairs"])
    p = scores_of(E, model["weights"], model["bias_"])
    return np.array(CLASSES)[(p / model["shares"]).argmax(1)], p


def explain(folds):
    out = {}
    for f in folds:
        m, y, data = f.model, f.y_valid.to_numpy(), f.model["data"]
        columns, k, shares = data["encoder"].columns, data["k"], m["shares"]
        size = len(columns)
        V = with_pairs(data, m["caution"], data["encoder"](f.X_valid), m["pairs"])

        def score(p):
            s = all_scores(y, np.array(CLASSES)[(p / shares).argmax(1)], p)
            found = {q: s[q] for q in ("urgency", "recall <30", "precision <30", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30")}
            for a, b in ((2, 0), (2, 1), (1, 0)):
                rows = np.isin(y, [CLASSES[a], CLASSES[b]])
                found[f"{CLASSES[a]} against {CLASSES[b]}"] = roc_auc_score(
                    y[rows] == CLASSES[a], np.log(p[rows, a] + 1e-15) - np.log(p[rows, b] + 1e-15))
            return found

        found = {"chosen": {q: m[q] for q in ("caution", "pairs", "penalty", "converged")}, **{q: m[q] for q in m if q.startswith("inner")}}
        found["with pairs"] = score(f.class_scores)
        found["without pairs"] = score(scores_of(V[:, :size], data["w"], data["bias"]))

        # A pair's evidence can help in two ways: by correcting evidence that the two columns repeat, which a sum of one value per
        # category can also do, or by what only the combination says, which is the reason in the hypothesis. Same pairs, one part each.
        for part, label in (("additive", "pairs reduced to a sum of one value per category"), ("rest", "pairs without that sum")):
            w, bias, _ = fit_weights(with_pairs(data, m["caution"], pairs=m["pairs"], part=part), k, size, m["penalty"])
            found[label] = score(scores_of(with_pairs(data, m["caution"], data["encoder"](f.X_valid), m["pairs"], part), w, bias))

        # Do pairs stand out more than when only the columns matter? Draw classes from the model without pairs.
        z, order = data["screen"][m["caution"]]
        p = scores_of(data["E"], data["w"], data["bias"])
        rng = np.random.default_rng(SEED)
        standing_out = [("real classes", z)]
        for draw in range(DRAWS):
            drawn = (rng.random((len(k), 1)) > p.cumsum(1)[:, :2]).sum(1)
            E = np.empty_like(data["E"])
            for a, b in data["splits"]:
                E[b] = column_evidence(data["codes"][a], drawn[a], data["encoder"].sizes, data["codes"][b])
            w, bias, _ = fit_weights(E, drawn, size, 0)
            standing_out.append((f"classes drawn without pair effects, draw {draw + 1}", screen(
                data["codes"], drawn, data["encoder"].sizes, data["groups"], np.eye(3)[drawn] - scores_of(E, w, bias), m["caution"])))
        for label, values in standing_out:
            v = np.array(list(values.values()))
            found["pairs that stand out: " + label] = {"pairs": len(v), "z above 2": int((v > 2).sum()), "z above 3": int((v > 3).sum()),
                                                       "z above 4": int((v > 4).sum()), "largest z": v.max(), "mean z": v.mean()}
        found["strongest pairs: z, weight"] = {
            f"{columns[i]} & {columns[j]}": [z[i, j], m["weights"][size + q]] for q, (i, j) in enumerate(order[:min(20, m["pairs"])])}
        out[f"fold {f.number}"] = found
    return out
