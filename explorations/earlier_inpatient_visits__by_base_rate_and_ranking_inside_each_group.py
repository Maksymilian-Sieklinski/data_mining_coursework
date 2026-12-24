"""Are <30 patients without earlier inpatient visits missed because they are rarer in their group, or because they are ranked worse?"""
import numpy as np
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.predictions import load
from common.scores import all_scores

NAME = "earlier_inpatient_visits__by_base_rate_and_ranking_inside_each_group"
QUESTION = """Models find far fewer of the <30 patients without an earlier inpatient visit. Is this the lower share of <30 in that group (one
cut-off rarely reaches them) or a worse ranking inside it? Three checks that can disagree: ROC-AUC inside each group, which ignores
the share; recall when the same part of every group is called <30; and recall when the odds of <30 of the group are multiplied so
that its share equals that of the other patients. Do different models find different patients of this group, and how much of
the urgency score depends on them?"""
USES = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs",
        "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share",
        "multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class"]
MEMORY_GB = 3
SHORT = ["logistic regression", "products", "naive Bayes with pairs", "kernel", "network"]
SCORES = [f"score {c}" for c in CLASSES]
GROUPS = {"0": lambda n: n == 0, "1": lambda n: n == 1, "2": lambda n: n == 2, "3 or more": lambda n: n >= 3, "1 or more": lambda n: n >= 1}


def top(score, part):
    """The rows with the highest scores."""
    chosen = np.zeros(len(score), bool)
    chosen[np.argsort(-score, kind="stable")[:int(round(part * len(score)))]] = True
    return chosen


def describe(real, said, score):
    """Everything about one group in one fold."""
    is_ = real == "<30"
    flagged = said == "<30"
    out = {"rows": len(real), "real <30": is_.sum(), "share <30": is_.mean(), "recall <30": flagged[is_].mean(),
           "called <30": flagged.mean(), "precision <30": is_[flagged].mean() if flagged.any() else 0.0,
           "ROC-AUC <30": roc_auc_score(is_, score), "ROC-AUC <30 against >30": roc_auc_score(is_[real != "NO"], score[real != "NO"]),
           "ROC-AUC <30 against NO": roc_auc_score(is_[real != ">30"], score[real != ">30"])}
    for part in (0.05, 0.1, 0.2, 0.4):
        t = top(score, part)
        out[f"recall if the top {part:.0%} of the group is called"] = t[is_].mean()
        out[f"times the group's share, top {part:.0%}"] = is_[t].mean() / is_.mean()
    return out


def average(folds):
    return {k: [float(np.mean([f[k] for f in folds])), [round(float(f[k]), 4) for f in folds]] for k in folds[0]}


def factors_from(p, said):
    """Not stored with the predictions: recovers the factors of >30 and <30 that give the saved classes."""
    k = np.array([CLASSES.index(c) for c in said])
    logs = np.log(p + 1e-12)
    # said = argmax(log p + a) gives a lower and an upper limit for every difference of two factors.
    low = lambda i, j: (logs[k == i, j] - logs[k == i, i]).max()     # a_i - a_j is at least this
    out = [0.0]
    for i in (1, 2):
        out.append((low(i, 0) - low(0, i)) / 2)
    return np.exp(out)


def explore(X, y):
    visits = X["number_inpatient"].to_numpy()
    real = y.to_numpy()
    tables = {s: load(n).loc[X.index] for s, n in zip(SHORT, USES)}
    fold = tables[SHORT[0]]["fold"].to_numpy()
    numbers = sorted(set(fold))
    out = {}
    for name, t in tables.items():
        said, s = t["predicted"].to_numpy(), t[SCORES].to_numpy(float)
        found = {g: average([describe(real[r], said[r], s[r, 2]) for r in [(fold == f) & inside(visits) for f in numbers]])
                 for g, inside in GROUPS.items()}

        # ROC-AUC of all patients is an average over pairs of a <30 patient and another one. Which pairs does it come from?
        def pairs(f):
            row = {}
            for a, la in ((True, "none"), (False, "some")):
                for b, lb in ((True, "none"), (False, "some")):
                    P = s[(fold == f) & (real == "<30") & ((visits == 0) == a), 2]
                    N = np.sort(s[(fold == f) & (real != "<30") & ((visits == 0) == b), 2])
                    wins = (np.searchsorted(N, P, "left") + np.searchsorted(N, P, "right")) / 2 / len(N)
                    row[f"<30 with {la}, other with {lb}: ROC-AUC"] = wins.mean()
                    row[f"<30 with {la}, other with {lb}: part of all pairs"] = (
                        len(P) * len(N) / ((fold == f) & (real == "<30")).sum() / ((fold == f) & (real != "<30")).sum())
            return row
        found["where the ROC-AUC comes from (earlier visits: none or some)"] = average([pairs(f) for f in numbers])

        # What is this group worth? Its <30 calls are replaced by the better of the other two classes.
        def worth(f):
            r = fold == f
            k = np.array([CLASSES.index(c) for c in said])
            # Weight of >30 against NO, recovered from the rows that got one of the two.
            q = np.log(np.maximum(s, 1e-6))
            two = r & (k < 2)
            line = q[two, 1] - q[two, 0]
            limit = (line[k[two] == 1].min() + line[k[two] == 0].max()) / 2
            other = np.where(q[:, 1] - q[:, 0] > limit, ">30", "NO")
            row = {"urgency": all_scores(real[r], said[r])["urgency"]}
            for g, inside in (("none", visits == 0), ("some", visits > 0)):
                changed = np.where(inside & (said == "<30"), other, said)
                perfect = np.where(inside & (real == "<30"), "<30", np.where(inside & (said == "<30"), other, said))
                row[f"urgency if no patient with {g} is called <30"] = all_scores(real[r], changed[r])["urgency"]
                row[f"urgency if exactly the real <30 with {g} are called <30"] = all_scores(real[r], perfect[r])["urgency"]
                row[f"urgency inside the group with {g}"] = all_scores(real[r & inside], said[r & inside])["urgency"]
            return row
        found["what the group is worth"] = average([worth(f) for f in numbers])

        if name in ("logistic regression", "naive Bayes with pairs"):
            def moved(f):
                """The odds of <30 multiplied so that the group has the share of the other patients; the rule stays the same."""
                r = fold == f
                factors = factors_from(s[r], said[r])
                again = np.array(CLASSES)[(s[r] * factors).argmax(1)]
                share = {g: (real[r & i] == "<30").mean() for g, i in (("none", visits == 0), ("some", visits > 0))}
                odds = {g: v / (1 - v) for g, v in share.items()}
                row = {"same class with the recovered factors": (again == said[r]).mean()}
                for g, i, to in (("none", visits == 0, "some"), ("some", visits > 0, "none")):
                    q = s[r & i].copy()
                    q[:, 2] *= odds[to] / odds[g]
                    now = np.array(CLASSES)[(q * factors).argmax(1)] == "<30"
                    is_ = real[r & i] == "<30"
                    row[f"{g}: recall now"] = (said[r & i][is_] == "<30").mean()
                    row[f"{g}: recall with the share of the others"] = now[is_].mean()
                    row[f"{g}: called with the share of the others, not <30"] = now[~is_].mean()
                    row[f"{g}: false alarm rate now"] = (said[r & i][~is_] == "<30").mean()
                return row
            found["if both groups had the same share of <30"] = average([moved(f) for f in numbers])
            # Are the probabilities right inside the group, also at the top?
            r = visits == 0
            order = np.argsort(s[r, 2])
            found["no earlier visit, 20 equal parts by probability: predicted, observed <30, observed >30"] = [
                [float(s[r, 2][part].mean()), float((real[r][part] == "<30").mean()), float((real[r][part] == ">30").mean())]
                for part in np.array_split(order, 20)]
        out[name] = found

    # Do the models find the same patients of the group? The top 20% of the group for each model.
    r = visits == 0
    chosen, ranks = {}, {}
    for name, t in tables.items():
        s, c, k = t["score <30"].to_numpy(float), np.zeros(len(real), bool), np.zeros(len(real))
        for f in numbers:
            rows = np.flatnonzero(r & (fold == f))
            c[rows] = top(s[rows], 0.2)
            k[rows] = s[rows].argsort().argsort() / len(rows)
        chosen[name], ranks[name] = c, k
    hit = r & (real == "<30")
    count = sum(c.astype(int) for c in chosen.values())
    out["agreement on patients without earlier visits"] = {
        "same top 20%: overlap of each pair of models": {f"{a} and {b}": float((chosen[a] & chosen[b])[r].sum() / chosen[a][r].sum())
                                                          for i, a in enumerate(SHORT) for b in SHORT[:i]},
        "part of real <30 in the top 20% of 0, 1, ..., 5 models": np.bincount(count[hit], minlength=6) / hit.sum(),
        "part of the others in the top 20% of 0, 1, ..., 5 models": np.bincount(count[r & ~hit], minlength=6) / (r & ~hit).sum(),
        "share of <30 by number of models": [float((real[r & (count == i)] == "<30").mean()) for i in range(6)],
        "ROC-AUC of the average rank of all models": [float(roc_auc_score(real[r & (fold == f)] == "<30",
                                                      sum(ranks.values())[r & (fold == f)])) for f in numbers]}
    return out
