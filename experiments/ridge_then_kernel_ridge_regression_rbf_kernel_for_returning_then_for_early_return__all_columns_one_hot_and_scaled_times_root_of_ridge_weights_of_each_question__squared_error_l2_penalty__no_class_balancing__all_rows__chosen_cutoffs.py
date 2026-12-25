"""Two RBF kernels: one for whether a patient returns, one for when. Each measures similarity by the columns that matter for its own question."""
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    DEVICE, NAMES, OneDistance, by_group, distances, encoder, gpu, groups_of, line, solve, squared_error, targets, times, typical_distance, weight_sizes)

NAME = "ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
COMPARE_TO = ["ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MOTIVATED_BY = """The kernel with a same-destination part changed almost nothing (+0.0004 ROC-AUC of <30, folds disagree). Its table of inner scores
showed another fault of one general similarity: the penalty that is best for NO (3) is too small for <30, which is ranked best at 10. One similarity and one
smoothness serve two questions that LEARNED.md says are different. Giving the destination its own column weights was the alternative, but the
destination had just proved to be worth little to the kernel."""
MODE = "BROAD"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than that of the general kernel.
Why: (1) whether and when depend on different columns, so patients who are alike for one question are not alike for the other. (2) When is a weaker
signal seen on fewer rows, so it needs a smoother function than whether.
Wrong if: ROC-AUC of <30 is not higher on every fold. Reason 1 is wrong if exchanging the column weights of the two questions, with all else the same, does not
lower ROC-AUC of <30 against >30 for the kernel of when on every fold. Reason 2 is wrong if when does not choose a larger penalty or width than whether
on every fold."""
LECTURES = [1, 2, 5, 6]
MEMORY_GB = 8
GPU = True

WIDTHS = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0]    # the first run started at 0.5, which won everywhere, so it was run again with narrower widths
PENALTIES = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0]


class GivenWeights(OneDistance):
    """The same distance, with column weights learned from another target than the one the kernel predicts."""

    def __init__(self, source_X, source_T):
        self.source = source_X, source_T

    def fit(self, X, T):
        self.encoder = encoder(self.source[0]).fit(self.source[0])
        self.weights = np.sqrt(weight_sizes(self.encoder.transform(self.source[0]), self.source[1]))
        self.typical = typical_distance(gpu(self.encoder.transform(X) * self.weights))
        return self


def question(X, y, name):
    """Rows and 0/1 target of one question."""
    y = np.asarray(y)
    if name == "whether":
        return X, (y != "NO").astype(float)[:, None]
    back = y != "NO"
    return X[back], (y[back] == "<30").astype(float)[:, None]


def solved(X, t, settings, penalties, tolerance, make=OneDistance):
    sim, share = make().fit(X, t), t.mean()
    a = sim.transform(X)
    x, step, left = {}, 0, 0.0
    for j in range(0, len(settings), 5):
        found, k, e = solve(sim, a, gpu(t - share), settings[j:j + 5], penalties, tolerance)
        x, step, left = {**x, **found}, max(step, k), max(left, e)
    return {"sim": sim, "rows": a, "alpha": x, "share": share, "steps": [step, left]}


def scores(part, X):
    """{setting: rows x penalties}"""
    a = {k: v.to(DEVICE) for k, v in part["rows"].items()}
    x = {s: v.to(DEVICE) for s, v in part["alpha"].items()}
    return {s: v.cpu().numpy() + part["share"] for s, v in times(part["sim"], part["sim"].transform(X), a, x).items()}


def on_cpu(part):
    return {**part, "rows": {k: v.cpu() for k, v in part["rows"].items()}, "alpha": {s: v.cpu() for s, v in part["alpha"].items()}}


def join(back, early):
    back, early = np.clip(back, 0.01, 0.99), np.clip(early, 0.01, 0.99)
    return np.column_stack([1 - back, back * (1 - early), back * early])


def fit(X_train, y_train):
    y, settings = y_train.to_numpy(), [(w,) for w in WIDTHS]
    returned = y != "NO"
    chosen, held_out, tried, steps = {}, {}, {}, []
    splits = inner_splits(X_train, y_train, 3)
    for q in ("whether", "when"):
        out = {(s, p): np.zeros(len(y)) for s in settings for p in PENALTIES}
        for a, b in splits:
            part = solved(*question(X_train.iloc[a], y[a], q), settings, PENALTIES, 2e-3)
            steps.append(part["steps"])
            for s, v in scores(part, X_train.iloc[b]).items():
                for j, p in enumerate(PENALTIES):
                    out[s, p][b] = v[:, j]
            del part
            torch.cuda.empty_cache()
        use, t = (np.ones(len(y), bool), returned) if q == "whether" else (returned, y == "<30")
        tried[q] = {k: {"squared error": squared_error(t[use, None].astype(float), v[use, None]), "ROC-AUC": roc_auc_score(t[use], v[use])}
                    for k, v in out.items()}
        chosen[q] = min(out, key=lambda k: tried[q][k]["squared error"])
        held_out[q] = out[chosen[q]]
    p = join(held_out["whether"], held_out["when"])
    factors, inner = choose_factors(y_train, p)
    parts = {q: on_cpu(solved(*question(X_train, y, q), [chosen[q][0]], [chosen[q][1]], 3e-4)) for q in chosen}
    return {"parts": parts, "chosen": chosen, "factors": factors, "inner urgency": inner, "tried by question": tried, "inner steps": steps,
            "shares": targets(y).mean(0)}


def answer(part, X):
    return next(iter(scores(part, X).values()))[:, 0]


def probabilities(model, X):
    return join(answer(model["parts"]["whether"], X), answer(model["parts"]["when"], X))


def predict(model, X):
    p = probabilities(model, X)
    return NAMES[(p * model["factors"]).argmax(axis=1)], p


def explain(folds):
    general, out = load(COMPARE_TO[0]), {}
    for f in folds:
        m, y, V = f.model, f.y_valid.to_numpy(), f.X_valid
        old = general.loc[V.index, [f"score {c}" for c in CLASSES]].to_numpy()
        returned, shares = y != "NO", m["shares"]
        found = {"chosen": m["chosen"], "factors": m["factors"], "steps": [p["steps"] for p in m["parts"].values()], "inner steps": m["inner steps"],
                 "tried by question": {q: {str(k): v for k, v in t.items()} for q, t in m["tried by question"].items()},
                 "ranking": line(y, f.class_scores, shares), "general kernel: ranking": line(y, old, shares),
                 "within groups": by_group(y, f.class_scores, groups_of(V)), "general kernel: within groups": by_group(y, old, groups_of(V)),
                 "training": line(f.y_train, probabilities(m, f.X_train), shares)}
        back, early = answer(m["parts"]["whether"], V), answer(m["parts"]["when"], V)

        def judged(b, e):
            return {"whether": roc_auc_score(returned, b), "when": roc_auc_score(y[returned] == "<30", e[returned]),
                    "whether, unexplained": squared_error(returned[:, None].astype(float), b[:, None]),
                    "when, unexplained": squared_error((y[returned] == "<30")[:, None].astype(float), e[returned, None]),
                    "<30": roc_auc_score(y == "<30", join(b, e)[:, 2])}

        # The general kernel gives a chance of returning, and of returning early given a return, too. Which of the two improves?
        old_back, old_early = 1 - old[:, 0], old[:, 2] / np.clip(old[:, 1] + old[:, 2], 0.05, None)
        found["both questions from this model"] = judged(back, early)
        found["both from the general kernel"] = judged(old_back, old_early)
        found["whether from this, when from the general kernel"] = judged(back, old_early)
        found["whether from the general kernel, when from this"] = judged(old_back, early)

        # Reason 1: each question with other column weights, everything else unchanged.
        def other(q, source_X, source_T):
            s, p = m["chosen"][q]
            return answer(solved(*question(f.X_train, f.y_train, q), [s], [p], 3e-4, lambda: GivenWeights(source_X, source_T)), V)

        a, b = question(f.X_train, f.y_train, "whether"), question(f.X_train, f.y_train, "when")
        found["column weights exchanged"] = judged(other("whether", *b), other("when", *a))
        common = f.X_train, targets(f.y_train)
        found["both with the common column weights of the general kernel"] = judged(other("whether", *common), other("when", *common))

        # Do these questions need curves and combinations at all? Ridge regression on the same rows and columns.
        def straight(q):
            X, t = question(f.X_train, f.y_train, q)
            e = encoder(X).fit(X)
            return Ridge(alpha=300.0 if q == "when" else 100.0).fit(e.transform(X), t[:, 0]).predict(e.transform(V))

        found["ridge regression for each question"] = judged(straight("whether"), straight("when"))

        # How different are the two ideas of similarity?
        w, n = {q: p["sim"].weights ** 2 for q, p in m["parts"].items()}, {q: list(p["sim"].encoder.get_feature_names_out()) for q, p in m["parts"].items()}
        shared = [c for c in n["whether"] if c in set(n["when"])]
        u, v = (np.array([w[q][n[q].index(c)] for c in shared]) for q in ("whether", "when"))
        found["rank correlation of the column weights of the two questions"] = spearmanr(u, v)[0]
        rows = V.sample(min(1000, len(V)), random_state=0)
        d = []
        for q in ("whether", "when"):
            Z = m["parts"][q]["sim"].transform(rows)["Z"]
            D = distances(Z, Z).cpu().numpy()
            np.fill_diagonal(D, np.inf)
            d.append(D)
        near = [set(zip(*np.nonzero(D <= np.partition(D, 20, axis=1)[:, 19:20]))) for D in d]
        found["share of the 20 nearest of 1,000 patients that both questions agree on"] = len(near[0] & near[1]) / len(near[0])
        off = np.isfinite(d[0])
        found["rank correlation of distances between patients"] = spearmanr(d[0][off], d[1][off])[0]
        out[f"fold {f.number}"] = found
    return out
