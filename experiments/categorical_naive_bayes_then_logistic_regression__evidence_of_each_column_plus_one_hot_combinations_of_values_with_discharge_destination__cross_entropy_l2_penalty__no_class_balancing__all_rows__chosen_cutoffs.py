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


# ---- Added later, only for explain: three more reasons why fitted combinations fall behind counted evidence. ----
RARE = 100                                                  # training rows behind a combination
PULLS = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5]      # per row, as PENALTIES: how strongly a separately fitted combination is pulled towards 0


def places(cells, codes):
    """Rows x pairs: the number of the combination, or -1 if it was not seen in training."""
    return np.column_stack([t[cells.place(codes, q)] for t, q in zip(cells.known, cells.pairs)])


def contributions(W, at):
    """Rows x pairs x classes: what every combination adds to the scores. Unseen combinations add nothing."""
    return np.vstack([W, np.zeros(3)])[at].astype(np.float32)


def fitted_alone(at, width, offset, k, pull):
    """Each combination gets three weights fitted on its own rows, with the score of the single columns kept fixed and no other pair present.
    Combinations of one pair share no rows, so each is a small ridge problem, solved with Newton's method. Pull is the penalty times the rows."""
    W, hot, worst = np.zeros((width, 3)), np.eye(3)[k], 0.0
    for col in at.T:
        used, inside = np.unique(col[col >= 0], return_inverse=True)
        rows, m = np.flatnonzero(col >= 0), len(used)
        u, o, h = np.zeros((m, 3)), offset[rows], hot[rows]
        for step in range(30):
            p = bayes.softmax(o + u[inside])
            g = np.column_stack([np.bincount(inside, (p - h)[:, c], m) for c in range(3)]) + pull * u
            if np.abs(g).max() < 1e-3:
                break
            H = np.empty((m, 3, 3))
            for a in range(3):
                for b in range(3):
                    H[:, a, b] = np.bincount(inside, p[:, a] * ((a == b) - p[:, b]), m) + pull * (a == b)
            move = np.linalg.solve(H, g[:, :, None])[:, :, 0]
            u -= move * np.minimum(1, 1.5 / np.maximum(np.abs(move).max(1, keepdims=True), 1e-9))
        worst = max(worst, float(np.abs(g).max()))
        W[used] = u
    return W, worst


def without_group(data, g):
    """Evidence of the single columns for the rows outside group g, counted without group g and without each row's own group, and the weights learned on it.
    data["E"] must not be used here: it is counted with the classes of group g, so combinations fitted on top of it would already know, with the wrong sign, what they are tested on."""
    codes, k, groups, E = data["codes"], data["k"], data["groups"], np.zeros_like(data["E"])
    for h in range(groups.max() + 1):
        if h != g:
            rows, own = (groups != g) & (groups != h), groups == h
            E[own] = bayes.column_evidence(codes[rows], k[rows], data["encoder"].sizes, codes[own])
    rest = groups != g
    w, bias, _ = bayes.fit_weights(E[rest], k[rest], E.shape[1], 0)
    return E.astype(float), w, bias


def more_reasons(f, both, E, V, single, trust_penalty):
    """Criteria, written before the run. Gap = ROC-AUC of <30 of counted evidence minus that of this model.
    (a) Together or separately: rejected unless weights fitted separately beat weights fitted together by at least half of the gap, when both then get one learned weight per pair.
        The step from this model to 'fitted together, then one weight per pair' shows what a learned trust adds without any other change.
    (b) Classes tied by one weight per pair: rejected unless three weights per pair (one per class) lose at least half of the gap.
    (c) The penalty silences rare combinations, which counting keeps: rejected unless the gap falls by at least half when combinations with under 100 rows are taken from both models."""
    m, y, data = f.model, f.y_valid.to_numpy(), f.model["data"]
    cells, k, groups, codes, size, penalty = data["combinations"], data["k"], data["groups"], data["codes"], data["E"].shape[1], m["penalty"]
    at, new = places(cells, codes), places(cells, data["encoder"](f.X_valid))
    A, N, D = cells(codes), cells(data["encoder"](f.X_valid)), data["E"].astype(float)
    late = f.y_train.to_numpy()

    def weigh(pairs_train, pairs_new):
        """One weight per pair, learned on evidence of patients that were not used for it, exactly as for counted evidence."""
        e = np.concatenate([data["E"], pairs_train], axis=1).astype(np.float32)
        w, bias, success = bayes.fit_weights(e, k, size, trust_penalty)
        p = bayes.scores_of(np.concatenate([single, pairs_new], axis=1).astype(np.float32), w, bias).astype(float)
        return {**both(p), "converged": success, "training rows, evidence of other patients": counted.ranking(late, bayes.scores_of(e, w, bias).astype(float))["ROC-AUC <30"],
                "average weight of a pair": float(w[size:size + len(cells.pairs)].mean())}

    found = {}
    # (a) Fitted together, then trusted per pair; and fitted separately, then trusted per pair.
    unseen, ok, apart = np.zeros((*at.shape, 3), dtype=np.float32), [], [without_group(data, g) for g in range(groups.max() + 1)]
    for g in range(groups.max() + 1):
        rest = groups != g
        own, w, bias = apart[g]
        v, success = train(own[rest], A[rest], k[rest], penalty, start_of(None, w, bias, cells.width))
        unseen[~rest] = contributions(v[size + 2:].reshape(-1, 3), at[~rest])
        ok.append(success)
    found["fitted together, then one weight per pair"] = {**weigh(unseen, contributions(m["weights"][size + 2:].reshape(-1, 3), new)), "fits converged": all(ok)}
    offset, separate = np.einsum("njk,j->nk", D, data["w"]) + data["bias"], {}
    for pull in PULLS:
        worst = []
        for g in range(groups.max() + 1):
            rest = groups != g
            own, w, bias = apart[g]
            W, bad = fitted_alone(at[rest], cells.width, np.einsum("njk,j->nk", own[rest], w) + bias, k[rest], pull * rest.sum())
            unseen[~rest] = contributions(W, at[~rest])
            worst.append(bad)
        W, bad = fitted_alone(at, cells.width, offset, k, pull * len(k))
        separate[str(pull)] = {**weigh(unseen, contributions(W, new)), "largest gradient left": max(*worst, bad)}
        separate[str(pull)]["without a weight per pair, simply added"] = both(bayes.softmax(np.einsum("njk,j->nk", single, data["w"]) + data["bias"] + contributions(W, new).sum(1)).astype(float))["ROC-AUC <30"]
    found["fitted separately, then one weight per pair"] = separate
    best = max(separate, key=lambda r: separate[r]["training rows, evidence of other patients"])
    found["fitted separately, pull chosen on the training rows"] = {"pull": best, **separate[best]}
    # (b) Counted evidence with one weight per pair and class.
    split = lambda M: (M[:, size:, :, None] * np.eye(3, dtype=np.float32)).reshape(len(M), -1, 3)
    found["counted, three weights per pair"] = weigh(split(E), split(V))
    # (c) Without the rare combinations, and with only them.
    rows = np.asarray(A.sum(0)).ravel()
    many, many_new = np.append(rows, 0)[at] >= RARE, np.append(rows, 0)[new] >= RARE
    found["share of entries with a rare combination"] = float(1 - many_new.mean())
    for label, keep, i, j in (("without rare combinations", rows >= RARE, many, many_new), ("only rare combinations", rows < RARE, ~many, ~many_new)):
        v, success = train(D, A[:, keep], k, penalty, start_of(None, data["w"], data["bias"], int(keep.sum())))
        found[label] = {"counted": weigh(E[:, size:] * i[:, :, None], V[:, size:] * j[:, :, None]), "fitted": {**both(scores(single, N[:, keep], v)), "converged": success}}
    return found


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
        found["three more reasons"] = more_reasons(f, both, E, V, single, TRUST_PENALTY)
        out[f"fold {f.number}"] = found
    return out
