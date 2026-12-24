"""The best linear regression with products, trained with cross-entropy instead of squared error. Nothing else changes."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.stats import spearmanr
from sklearn.linear_model import lasso_path
from sklearn.metrics import roc_auc_score

from common.data import CLASSES, patients_of
from common.folds import SEED, inner_splits
from common.predictions import load
from common.scores import all_scores
from experiments.linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs import solve_path as squared_error_path
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors, cross_entropy, fast_urgency
from experiments.ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import FLOOR, targets
from experiments.ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Products, apply, equations, ranking

NAME = "logistic_regression__number_levels_plus_products_of_common_columns__cross_entropy_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: with cross-entropy instead of squared error, the urgency score of the model with products changes by less
than 0.005 on every fold.
Why: the two parts do not add up, because they are the same information. Both losses pick the same products, and the final class
only needs the order of the patients, which the products fix and the loss hardly touches. What cross-entropy does better is
the level of the probabilities, and the chosen cut-offs already repair that.
Wrong if: the urgency score differs by 0.005 or more on any fold. The reason is wrong if (a) under half of the <30 products chosen with
cross-entropy are also chosen with squared error at an equal number of products, (b) products gain less than
three quarters, or more than four thirds, as much ROC-AUC with cross-entropy as with squared error (then products and loss do interact), or
(c) the log loss of the squared error model, after its outputs are made into probabilities, is not worse."""
COMPARE_TO = ["linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 8

MAIN_PENALTIES = [100.0, 30.0]    # the additive logistic regression chose 100 (C = 0.01) or 33 (C = 0.03)
L1 = [float(v) for v in np.geomspace(1500, 30, 14)[[0, 5, 6, 7, 8, 9, 10, 11]]]    # the compared model's own values; 1500 = no products
KEYS = ("ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30", "<30 against >30")


def softmax(S):
    e = np.exp(S - S.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class Step:
    """Cross-entropy is replaced, around the current weights, by a parabola that lies above it. Its curvature is a multiple of X'X,
    so each step is the same LASSO as in the compared experiment, only with new right-hand sides."""
    def __init__(self, gram, n, main_penalty, curvature):
        self.n, self.c = n, curvature
        self.main = cho_factor(curvature * gram[:n, :n] + main_penalty * np.eye(n), lower=True)
        self.cross = curvature * gram[:n, n:]
        A = curvature * gram[n:, n:] - self.cross.T @ cho_solve(self.main, self.cross)
        self.A = np.asfortranarray((A + A.T) / 2 + np.eye(len(A)))    # the same tiny ridge (1) as in the compared experiment
        self.L = cholesky(self.A, lower=True)

    def solve(self, right, l1, start):
        n, size = self.n, len(self.A)
        b = right[n:] - self.cross.T @ cho_solve(self.main, right[:n])
        _, path, _ = lasso_path(self.L.T, solve_triangular(self.L, b, lower=True), alphas=[l1 / size], precompute=self.A,
                                Xy=b.copy(), coef_init=start[n:].copy(), max_iter=2000, tol=1e-6)
        w = path[:, 0]
        return np.concatenate([cho_solve(self.main, right[:n] - self.cross @ w), w])


def cross_entropy_path(Z, T, n, main_penalties, l1s, tolerance=2e-3):
    """{(main penalty, L1): (weights, intercept)}, and how exactly each was solved. Minimises
    sum of cross-entropy + main/2 |main weights|^2 + L1 |product weights|_1 (+ 1/2 |product weights|^2)."""
    gram, _, mean, share = equations(Z, T)
    gram, small = gram.astype(np.float64), mean.astype(np.float32)
    score = lambda W: (Z @ W.astype(np.float32) - small @ W.astype(np.float32)).astype(np.float64)
    found, record = {}, {}
    for main_penalty in main_penalties:
        half = Step(gram, n, main_penalty, 0.5)    # 1/2 is always enough for a softmax
        steps = [half, half, Step(gram, n, main_penalty, 0.25)] if T.shape[1] == 3 else [half, half]    # <30 is rare, so its real curvature is much lower
        W, b = np.zeros((Z.shape[1], T.shape[1])), np.log(share)
        S = np.tile(b, (len(Z), 1))
        def cost(W, S, l1):
            peak = S.max(axis=1)
            return (peak + np.log(np.exp(S - peak[:, None]).sum(axis=1)) - (S * T).sum(axis=1)).sum() + main_penalty / 2 * (W[:n] ** 2).sum() \
                + l1 * np.abs(W[n:]).sum() + (W[n:] ** 2).sum() / 2
        for l1 in l1s:
            old, t, now = (W, b, S), 1.0, cost(W, S, l1)
            for rounds in range(1, 201):
                t_next = (1 + np.sqrt(1 + 4 * t * t)) / 2
                m = (t - 1) / t_next
                V, bv, SV = W + m * (W - old[0]), b + m * (b - old[1]), S + m * (S - old[2])
                R = T - softmax(SV)
                right = (Z.T @ R.astype(np.float32)).astype(np.float64) - np.outer(mean, R.sum(axis=0))
                bent = gram @ V
                new = np.column_stack([steps[k].solve(right[:, k] + steps[k].c * bent[:, k], l1, W[:, k]) for k in range(T.shape[1])])
                bn = bv + R.sum(axis=0) / np.array([s.c for s in steps]) / len(Z)
                SN = score(new) + bn
                cost_new = cost(new, SN, l1)
                if cost_new > now + 1e-6 * abs(now):    # overshoot: first drop the momentum, then use the safe curvature
                    if m == 0:
                        steps = [half] * T.shape[1]
                    old, t = (W, b, S), 1.0
                    continue
                old, W, b, S, now, t = (W, b, S), new, bn, SN, cost_new, t_next
                if np.sqrt(((S - old[2]) ** 2).mean()) < tolerance:
                    break
            R = T - softmax(S)
            slope = (Z.T @ R.astype(np.float32)).astype(np.float64) - np.outer(mean, R.sum(axis=0))
            off = W[n:] == 0
            record[(main_penalty, l1)] = {"rounds": rounds, "largest slope of an unused product / L1": float(np.abs(slope[n:][off]).max() / l1),
                                          "largest slope left in the main columns / L1": float(np.abs(slope[:n] - main_penalty * W[:n]).max() / l1)}
            found[(main_penalty, l1)] = (W, b - mean @ W)
    return found, record


def probabilities(weights, Z):
    return softmax(apply(weights, Z).astype(np.float64))


def fit(X_train, y_train):
    T, held_out = targets(y_train), {}
    for train, held in inner_splits(X_train, y_train, 3):
        columns = Products().fit(X_train.iloc[train])
        path, _ = cross_entropy_path(columns.transform(X_train.iloc[train]), T[train], columns.n_main, MAIN_PENALTIES, L1)
        H = columns.transform(X_train.iloc[held])
        for k, w in path.items():
            held_out.setdefault(k, np.zeros((len(X_train), 3)))[held] = probabilities(w, H)
        del H
    tried = {}
    for k, p in held_out.items():
        factors, score = choose_factors(y_train, p)
        tried[k] = {"factors": factors, "urgency": score, "log loss": cross_entropy(y_train, p),
                    **{f"ROC-AUC {c}": roc_auc_score(y_train == c, p[:, i]) for i, c in enumerate(CLASSES)}}
    best = max(tried, key=lambda k: tried[k]["urgency"])
    columns = Products().fit(X_train)
    path, record = cross_entropy_path(columns.transform(X_train), T, columns.n_main, [best[0]], L1)
    return {"columns": columns, "path": path, "record": record, "weights": path[best], "penalties": best,
            "factors": tried[best]["factors"], "tried": tried}


def predict(model, X):
    p = probabilities(model["weights"], model["columns"].transform(X))
    return choose(p, model["factors"]), p


def as_probabilities(s):
    s = np.maximum(s, FLOOR)
    return s / s.sum(axis=1, keepdims=True)


def urgency_noise(X, y, guesses, repeats=500):
    """Spread of the urgency difference between two sets of predictions when whole patients are drawn again at random."""
    code = {c: i for i, c in enumerate(CLASSES)}
    real, one_hot = np.array([code[v] for v in y]), [np.eye(3)[[code[v] for v in g]] for g in guesses]
    _, patient = np.unique(patients_of(X), return_inverse=True)
    random, size, found = np.random.default_rng(SEED), patient.max() + 1, []
    for _ in range(repeats):
        times = np.bincount(random.integers(0, size, size), minlength=size)[patient]
        rows = np.repeat(np.arange(len(real)), times)
        a, b = (fast_urgency(real[rows], g[rows], np.ones(3)) for g in one_hot)
        found.append(a - b)
    return {"standard deviation": float(np.std(found)), "share above 0": float(np.mean(np.array(found) > 0))}


def explain(folds):
    squared = load(COMPARE_TO[0])
    out = {}
    for f in folds:
        m, p, y = f.model, f.class_scores, f.y_valid.to_numpy()
        columns, n = m["columns"], m["columns"].n_main
        theirs = squared.reindex(f.X_valid.index)
        s = theirs[[f"score {c}" for c in CLASSES]].to_numpy()
        Z, V = columns.transform(f.X_train), columns.transform(f.X_valid)
        q = probabilities(m["weights"], Z)
        used = lambda w: (w[0][n:] != 0)
        found = {"chosen penalties (main, L1)": m["penalties"], "chosen factors": m["factors"],
                 "tried": {str(k): t for k, t in m["tried"].items()}, "how exactly it was solved": {str(k): r for k, r in m["record"].items()},
                 "products used for NO, >30, <30": used(m["weights"]).sum(axis=0),
                 "training": {"urgency": all_scores(f.y_train, choose(q, m["factors"]))["urgency"], **ranking(f.y_train.to_numpy(), q)},
                 "ranking": ranking(y, p), "ranking squared error": ranking(y, s)}

        # (a) Do both losses choose the same products?
        other = squared_error_path(equations(Z, targets(f.y_train)), n)
        found["same products"] = {}
        for i, c in enumerate(CLASSES):
            mine = used(m["weights"])[:, i]
            # The squared error model with the most similar number of products.
            near = min(other.values(), key=lambda w: abs(used(w)[:, i].sum() - mine.sum()))
            both = mine & used(near)[:, i]
            found["same products"][c] = {"cross-entropy": mine.sum(), "squared error": used(near)[:, i].sum(), "both": both.sum(),
                                         "same sign": (np.sign(m["weights"][0][n:][both, i]) == np.sign(near[0][n:][both, i])).sum(),
                                         "in total": len(mine)}

        # (b) Gain of the products over the same model without products, along the path, for both losses.
        def gains(path, turn):
            path = list(path.items())
            none, rows = ranking(y, turn(path[0][1])), []
            for k, w in path:
                r = ranking(y, turn(w))
                rows.append([k[1] if isinstance(k, tuple) else k, *used(w).sum(axis=0), *[r[v] - none[v] for v in KEYS]])
            return {"without products": none, "L1, products for NO, >30, <30, gain in ROC-AUC NO, >30, <30, <30 against >30": rows}
        found["gain of products, cross-entropy"] = gains(m["path"], lambda w: probabilities(w, V))
        found["gain of products, squared error"] = gains(other, lambda w: apply(w, V))

        # Added after the first run: products raised ROC-AUC of <30 more with cross-entropy than with squared error.
        # New reason: in a softmax the products chosen for NO and >30 also move the probability of <30, while squared error fits <30
        # alone. Test: cross-entropy for <30 against all others. If its gain falls back to that of squared error, the
        # shared softmax is the reason; if it keeps the gain, the loss itself is. Two mirrored columns hold half of each weight,
        # so twice the main penalty gives the same penalty as for one column of weights.
        rare = targets(f.y_train)[:, 2]
        alone, _ = cross_entropy_path(Z, np.column_stack([1 - rare, rare]), n, [2 * m["penalties"][0]], L1)
        is_rare, rows = y == "<30", []
        for l1, mine, single in zip(L1, m["path"].values(), alone.values()):
            nearest = min(other, key=lambda k: abs(k - l1))
            rows.append([l1, *[int(used(w)[:, i].sum()) for w, i in ((mine, 2), (single, 1), (other[nearest], 2))],
                         *[roc_auc_score(is_rare, v) for v in (probabilities(mine, V)[:, 2], probabilities(single, V)[:, 1], apply(other[nearest], V)[:, 2])]])
        found["L1, products for <30 and ROC-AUC <30: softmax of 3 classes, <30 against the rest, squared error"] = rows
        # The other direction: take the products of NO and >30 out of the fitted softmax.
        bare = m["weights"][0].copy()
        bare[n:, :2] = 0
        found["ROC-AUC <30 without the products of NO and >30"] = roc_auc_score(is_rare, probabilities((bare, m["weights"][1]), V)[:, 2])
        # Added after the second run: is the comparison above fair to both? <30 varies little, so the same main penalty weighs about ten
        # times more on it with cross-entropy than with squared error. Test: both main penalties for both forms.
        few = [L1[0], L1[3], L1[4]]
        found["ROC-AUC <30 at L1 1500, 182, 135, by main penalty"] = both_forms = {}
        for a in MAIN_PENALTIES:
            shared, _ = cross_entropy_path(Z, targets(f.y_train), n, [a], few)
            single, _ = cross_entropy_path(Z, np.column_stack([1 - rare, rare]), n, [2 * a], few)
            both_forms[str(a)] = {"softmax of 3 classes": [roc_auc_score(is_rare, probabilities(w, V)[:, 2]) for w in shared.values()],
                                  "<30 against the rest": [roc_auc_score(is_rare, probabilities(w, V)[:, 1]) for w in single.values()]}
        # Why does the better ranking of <30 not raise the urgency score? Reason: it sits away from the cut-off. Test: the share of
        # <30 patients found when a fixed share of patients is flagged. The cut-offs flag about a fifth.
        found["share flagged, share of <30 found: cross-entropy, squared error"] = [
            [share, *[float(is_rare[np.argsort(-v)[:int(share * len(y))]].sum() / is_rare.sum()) for v in (p[:, 2], s[:, 2])]]
            for share in (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
        # (a) again with exactly equal numbers: the squared error products in the order in which they enter its path.
        for i, c in enumerate(CLASSES):
            entered = np.array([used(w)[:, i] for w in other.values()])
            first = np.where(entered.any(axis=0), entered.argmax(axis=0), len(entered))
            size = np.abs(np.array([w[0][n:, i] for w in other.values()] + [np.zeros(len(first))])[first, np.arange(len(first))])
            mine = used(m["weights"])[:, i]
            found["same products"][c]["both at an equal number"] = int(mine[np.lexsort((-size, first))[:mine.sum()]].sum())
        # Is the difference in urgency larger than chance, and is it the cut-offs?
        found["urgency difference when patients are drawn again"] = urgency_noise(f.X_valid, y, (f.predicted, theirs["predicted"].to_numpy()))
        found["urgency with the best cut-offs on this fold itself: cross-entropy, squared error"] = [
            choose_factors(y, v)[1] for v in (p, np.maximum(s, FLOOR))]

        # (c) Order against level of the outputs.
        found["log loss: cross-entropy, squared error"] = [cross_entropy(y, p), cross_entropy(y, as_probabilities(s))]
        found["share of squared error outputs below 0, NO, >30, <30"] = (s < 0).mean(axis=0)
        found["rank correlation of the outputs, NO, >30, <30"] = [spearmanr(p[:, i], s[:, i])[0] for i in range(3)]
        found["same prediction"] = (f.predicted == theirs["predicted"].to_numpy()).mean()
        group = np.minimum(np.digitize(p[:, 2], [0.05, 0.1, 0.2, 0.3]), 4)
        found["by probability of <30 (under 0.05, 0.1, 0.2, 0.3, above): rows, observed, cross-entropy, squared error"] = [
            [int((group == g).sum()), *[float(np.mean(v[group == g])) for v in (y == "<30", p[:, 2], s[:, 2])]] for g in range(5) if (group == g).any()]
        out[f"fold {f.number}"] = found
    return out
