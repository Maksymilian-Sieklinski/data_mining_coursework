"""Do the strongest models already know what the product of two chances knows about whether patients return?"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.folds import outer_folds
from common.predictions import load

NAME = "chance_of_returning_as_a_product__by_what_it_adds_to_networks_to_naive_bayes_with_pairs_and_to_their_join"
MOTIVATED_BY = """product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs:
the product is the best model of whether that needs no hidden layer (log loss 0.6181 against 0.6202 for corrections by destination), and chance_of_staying_within_reach__against_simpler_shapes_and_by_patients_known_to_have_died_inside_age_groups
found that a network with only two hidden units reaches 91% of its gain. So a full network may contain the product already. This decides whether the direction can help the best
model, which matters more now than adding corrections to the product, whose small gain was already seen in the explanation."""
MODE = "FOCUS"
QUESTION = """On whether patients return, does the product add knowledge to a network, to naive Bayes with pairs, or to the join of three models? It adds something only if the
held-out log loss of whether falls on every fold, and by at least twice as much as when the model with corrections by destination is added in its place (which the join already contains). It is only less
noise if the gain over one network at least halves over the average of 16 networks. Expected: it adds little to networks and more to naive Bayes, which has no such shape."""
USES = ["product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs__other_learning_rate_falls_to_almost_zero_at_the_end",
        "multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def explore(X, y):
    label = y.to_numpy()
    back, part = label != "NO", np.zeros(len(X), int)
    for k, (_, held) in enumerate(outer_folds(X, y)):
        part[held] = k
    short = ["product", "corrections", "one logistic regression", "one network", "16 networks", "naive Bayes with pairs", "join of three models"]
    saved = {n: load(u).loc[X.index, ["score NO", "score >30", "score <30"]].to_numpy(float) for n, u in zip(short, USES)}
    odds = {n: logit(1 - p[:, 0] / p.sum(axis=1)) for n, p in saved.items()}
    join = saved["join of three models"]
    early = join[:, 2] / (join[:, 1] + join[:, 2])

    def joined(names):
        """Weights of the models are learned on the held-out predictions of the other 4 folds."""
        Z, p, w = np.column_stack([odds[n] for n in names]), np.zeros(len(X)), []
        for k in range(5):
            model = LogisticRegression(C=1000, max_iter=5000).fit(Z[part != k], back[part != k])
            p[part == k] = model.predict_proba(Z[part == k])[:, 1]
            w.append(model.coef_[0].tolist())
        return p, w

    def loss(p, k):
        use = part == k
        return float(-np.log(np.where(back[use], p[use], 1 - p[use])).mean())
    out = {"whether: alone and joined": {}, "gain in log loss of whether from adding a model: average, folds": {}, "correlation of log-odds with the product": {n: float(np.corrcoef(odds["product"], o)[0, 1]) for n, o in odds.items()}}

    def record(names):
        key = " + ".join(names)
        if key not in out["whether: alone and joined"]:
            p, w = joined(names)
            l = [loss(p, k) for k in range(5)]
            out["whether: alone and joined"][key] = {"log loss, average": float(np.mean(l)), "log loss, folds": l, "ROC-AUC of returning, average": float(np.mean([roc_auc_score(back[part == k], p[part == k]) for k in range(5)])),
                "ROC-AUC <30 with when from the join, folds": [roc_auc_score(label[part == k] == "<30", (p * early)[part == k]) for k in range(5)], "weights, average": np.mean(w, axis=0).tolist()}
        return np.array(out["whether: alone and joined"][key]["log loss, folds"])
    for base in (["one logistic regression"], ["one network"], ["16 networks"], ["naive Bayes with pairs"], ["join of three models"], ["16 networks", "naive Bayes with pairs"]):
        for extra in ("product", "corrections", "one network", "one logistic regression"):
            if extra not in base:
                gain = record(base) - record(base + [extra])
                out["gain in log loss of whether from adding a model: average, folds"][" + ".join(base) + ", adding " + extra] = [float(gain.mean()), gain.tolist()]
    for n in ("product", "corrections"):
        record([n])
    return out
