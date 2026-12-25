"""The same pairs with the discharge destination, but every combination of two values gets fitted weights of its own instead of counted evidence with one weight per pair."""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.scores import urgency_score
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as counted

NAME = "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_plus_one_hot_combinations_of_values_with_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """pairs_of_values_that_networks_and_two_questions_model_get_wrong__found_one_by_one_and_checked_on_other_patients: 41 to 61 values and pairs of values deviate by more than 4 standard
errors, where chance gives about 8, but only two or three per fold pass a safe limit. So most of what the other models miss is spread over combinations that are each too weak to
trust. Counting the same pairs as naive Bayes, or fitting them as other models do, isolates whether the way of learning is the obstacle. Adding more pairs would not."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is lower than that of the model with counted evidence of the same pairs on every fold.
Why: logistic regression, like a network, shrinks every combination with one common penalty, so it must either silence the informative pairs of columns or fit the noise of the others.
Naive Bayes learns one trust per pair of columns from hundreds of combinations together, on patients not counted.
Wrong if: ROC-AUC of <30 is equal or higher on any fold. The reason is wrong if giving the combinations of each pair a strength in proportion to the trust naive Bayes has in that pair
does not close half of the gap on average, or if the same strengths dealt to the pairs at random close as much."""
COMPARE_TO = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_with_one_weight_per_column__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares"]
LECTURES = [2, 3, 4, 5]
MEMORY_GB = 6

PENALTIES = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4]    # per row, on the weights of the combinations; from strong to weak
CAUTION, TRUST_PENALTY = 10, 1e-3                   # only for the trust taken from naive Bayes in explain


class Combinations:
    """One column per combination of two values seen in training. Other combinations are zero."""

    def __init__(self, codes, sizes, pairs):
        self.sizes, self.pairs, self.known, self.owner, start = sizes, pairs, [], [], 0
        for n, q in enumerate(pairs):
            seen = np.unique(self.place(codes, q))
            table = np.full(sizes[q[0]] * sizes[q[1]], -1)
            table[seen] = np.arange(start, start + len(seen))
            self.known.append(table)
            self.owner += [n] * len(seen)
            start += len(seen)
        self.width, self.owner = start, np.array(self.owner)

    def place(self, codes, pair):
        return codes[:, pair[0]] * self.sizes[pair[1]] + codes[:, pair[1]]

    def __call__(self, codes, strength=None):
        """strength: a multiplier for all combinations of one pair of columns. Twice the size means a quarter of the penalty."""
        at = np.column_stack([t[self.place(codes, q)] for t, q in zip(self.known, self.pairs)])
        size = np.ones(at.shape) if strength is None else np.broadcast_to(strength, at.shape)
        rows, keep = np.repeat(np.arange(len(at)), at.shape[1]).reshape(at.shape), at >= 0
        return sp.csr_matrix((size[keep], (rows[keep], at[keep])), shape=(len(at), self.width))


def start_of(E, w, bias, width):
    return np.r_[w, bias[1:], np.zeros(3 * width)]


def train(E, A, k, penalty, start):
    """Cross-entropy with one weight per column of evidence (pulled weakly towards 1, as in the compared model) and three weights per combination.
    Every weight is rescaled by its approximate curvature, which changes the speed of L-BFGS but not the solution."""
    n, m, hot, T = len(k), E.shape[1], np.eye(3)[k], A.T.tocsr()
    F = E.transpose(0, 2, 1).reshape(3 * n, m)
    squares = np.asarray(A.multiply(A).sum(0)).ravel()
    size = 1 / np.sqrt(np.r_[0.2 * (F ** 2).sum(0) / n + bayes.COLUMN_PENALTY, 0.2, 0.2, np.repeat(0.2 * squares / n + penalty, 3)])

    def loss(u):
        v = u * size
        w, W = v[:m], v[m + 2:].reshape(-1, 3)
        z = (F @ w).reshape(n, 3) + np.r_[0, v[m:m + 2]] + A @ W
        z -= z.max(1, keepdims=True)
        log_p = z - np.log(np.exp(z).sum(1, keepdims=True))
        d = (np.exp(log_p) - hot) / n
        value = -(log_p * hot).sum() / n + bayes.COLUMN_PENALTY * ((w - 1) ** 2).sum() / 2 + penalty * (W ** 2).sum() / 2
        return value, size * np.r_[d.ravel() @ F + bayes.COLUMN_PENALTY * (w - 1), d.sum(0)[1:], (T @ d + penalty * W).ravel()]

    done = minimize(loss, start / size, jac=True, method="L-BFGS-B", options={"maxiter": 1000, "maxfun": 2000, "maxcor": 20, "ftol": 1e-8, "gtol": 1e-6})
    return done.x * size, bool(done.success)


def scores(E, A, v):
    m = E.shape[1]
    return bayes.softmax(np.einsum("njk,j->nk", E, v[:m], optimize=True) + np.r_[0, v[m:m + 2]] + A @ v[m + 2:].reshape(-1, 3))


def path(data, A, V, single):
    """Weights for every penalty, each starting at the one before, and the scores of the new rows."""
    v, out = start_of(data["E"], data["w"], data["bias"], A.shape[1]), {}
    for r in PENALTIES:
        v, success = train(data["E"].astype(float), A, data["k"], r, v)
        out[r] = (v, success, scores(single, V, v))
    return out


def ready(X, y):
    data = bayes.prepare(X, y, [])
    data["combinations"] = Combinations(data["codes"], data["encoder"].sizes, counted.pairs_with(data, counted.HUB))
    return data


def fit(X_train, y_train):
    names, y = np.array(CLASSES), y_train.to_numpy()
    urgency, unseen = dict.fromkeys(PENALTIES, 0.0), {r: np.zeros((len(y), 3)) for r in PENALTIES}
    splits = inner_splits(X_train, y_train, 3)
    for a, b in splits:
        data = ready(X_train.iloc[a], y_train.iloc[a])
        new, shares = data["encoder"](X_train.iloc[b]), np.bincount(data["k"], minlength=3) / len(a)
        single = bayes.column_evidence(data["codes"], data["k"], data["encoder"].sizes, new)
        for r, (_, _, p) in path(data, data["combinations"](data["codes"]), data["combinations"](new), single).items():
            unseen[r][b] = p
            urgency[r] += urgency_score(y[b], names[(p / shares).argmax(1)]) / len(splits)
    best = max(PENALTIES, key=urgency.get)
    factors, inner = bayes.choose_factors(y_train, unseen[best])
    data = ready(X_train, y_train)
    v, success = start_of(data["E"], data["w"], data["bias"], data["combinations"].width), None
    v, success = train(data["E"].astype(float), data["combinations"](data["codes"]), data["k"], best, v)
    return {"data": data, "weights": v, "penalty": best, "converged": success, "factors": factors, "inner urgency": urgency,
            "inner ROC-AUC <30": {r: counted.ranking(y, p)["ROC-AUC <30"] for r, p in unseen.items()}}


def predict(model, X):
    data = model["data"]
    new = data["encoder"](X)
    p = scores(bayes.column_evidence(data["codes"], data["k"], data["encoder"].sizes, new), data["combinations"](new), model["weights"])
    return np.array(CLASSES)[(p * model["factors"]).argmax(1)], p


def explain(folds):
    out, rng = {}, np.random.default_rng(SEED)
    for f in folds:
        m, y, data = f.model, f.y_valid.to_numpy(), f.model["data"]
        k, codes, sizes, cells, size = data["k"], data["codes"], data["encoder"].sizes, data["combinations"], data["E"].shape[1]
        new, away = data["encoder"](f.X_valid), (f.X_valid[counted.HUB] != "1").to_numpy()
        single = bayes.column_evidence(codes, k, sizes, new)
        data["screen"] = {CAUTION: (None, cells.pairs)}
        E, V = bayes.with_pairs(data, CAUTION), bayes.with_pairs(data, CAUTION, new)
        w, bias, _ = bayes.fit_weights(E, k, size, TRUST_PENALTY)
        trust = np.maximum(w[size:], 0)                      # a pair whose evidence did not hold on other patients gets none
        trust = trust / np.sqrt((trust ** 2)[cells.owner].mean())       # the average squared size of a combination stays 1, so the penalties stay comparable

        def both(p):
            return {**counted.ranking(y, p), "ROC-AUC <30, not sent home": counted.ranking(y[away], p[away])["ROC-AUC <30"]}

        found = {"chosen": {a: m[a] for a in ("penalty", "converged", "factors", "inner urgency", "inner ROC-AUC <30")}, "combinations": cells.width,
                 "no pairs": both(bayes.scores_of(single, data["w"], data["bias"])), "counted, one weight per pair": both(bayes.scores_of(V, w, bias).astype(float)),
                 "this model": both(f.class_scores.astype(float)), "this model, training rows": counted.ranking(f.y_train.to_numpy(), predict(m, f.X_train)[1])}
        for label, strength in (("one strength for all", None), ("strength = trust of naive Bayes in the pair", trust), ("the same strengths dealt at random", rng.permutation(trust))):
            tried = path(data, cells(codes, strength), cells(new, strength), single)
            found[label] = {str(r): {**both(p), "converged": success} for r, (_, success, p) in tried.items()}
        # Counted evidence, and on top of it a fitted weight for every combination: does this freedom help or harm?
        more = {**data, "E": E, "w": w, "bias": bias}
        found["counted evidence plus fitted combinations"] = {str(r): both(p) for r, (_, _, p) in path(more, cells(codes), cells(new), V).items()}
        found["pairs trusted most"] = {" & ".join(data["encoder"].columns[c] for c in cells.pairs[i]): trust[i] for i in np.argsort(-trust)[:8]}
        found["pairs with no trust"] = int((trust == 0).sum())
        out[f"fold {f.number}"] = found
    return out
