"""Do the strongest models already know what the hidden route of early returns knows about when patients return?"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.folds import outer_folds
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors, fast_urgency
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import kind_of

NAME = "route_of_early_returns__by_what_it_adds_to_networks_naive_bayes_two_questions_and_their_join"
MOTIVATED_BY = """logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs:
the route depends on the patient, beats a second set of weights for transferred patients, and is carried more by recording columns than by medical ones. The best single models already use combinations of the
destination with recording columns, so they may contain it. This decides whether the direction can help the best model, before any more work on the shape of the route."""
MODE = "FOCUS"
QUESTION = """On when patients return, does the route model add knowledge to a network, to 16 networks, to naive Bayes with pairs, to the two questions model with corrections and administrative products, or to the join of three
models? It adds something only if ROC-AUC of <30 rises on every fold and by at least twice as much as when the two questions model without a route is added in its place, which holds the same columns and only lends less noise.
Expected: it adds to networks, whose timing is weak, and nearly nothing to the two questions model with corrections, and so nothing to the join."""
USES = ["logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled_with_only_destination_in_route__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs__other_learning_rate_falls_to_almost_zero_at_the_end",
        "multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
SHORT = ["route", "route of destination only", "no route", "corrections and products", "one network", "16 networks", "naive Bayes with pairs", "join"]


def explore(X, y):
    label, places = y.to_numpy(), kind_of(X)
    code = np.select([label == "NO", label == ">30"], [0, 1], 2)
    back, soon, part = code > 0, code == 2, np.zeros(len(X), int)
    for k, (_, held) in enumerate(outer_folds(X, y)):
        part[held] = k
    saved = {n: np.maximum(load(u).loc[X.index, ["score NO", "score >30", "score <30"]].to_numpy(float), 1e-4) for n, u in zip(SHORT, USES)}
    odds = {n: {"whether": np.log((p[:, 1] + p[:, 2]) / p[:, 0]), "when": np.log(p[:, 2] / p[:, 1])} for n, p in saved.items()}
    folds = np.unique(part)

    def answer(names, q):
        """Weights are learned on the held-out predictions of the other folds."""
        Z, p, w = np.column_stack([odds[n][q] for n in names]), np.zeros(len(X)), []
        target, asked = (back, np.ones(len(X), bool)) if q == "whether" else (soon, back)
        for k in folds:
            use = (part != k) & asked
            m = LogisticRegression(C=1000, max_iter=5000).fit(Z[use], target[use])
            p[part == k] = m.predict_proba(Z[part == k])[:, 1]
            w.append(m.coef_[0])
        return p, np.mean(w, axis=0).tolist()

    def score(names):
        (r, wr), (e, we) = answer(names, "whether"), answer(names, "when")
        p = np.column_stack([1 - r, r * (1 - e), r * e])
        rows = {"log loss of when": [], "ROC-AUC <30": [], "<30 against >30": [], "ROC-AUC NO": [], "urgency": []}
        for k in folds:
            h = part == k
            rows["log loss of when"].append(float(-np.log(np.where(soon, e, 1 - e))[h & back].mean()))
            rows["ROC-AUC <30"].append(float(roc_auc_score(soon[h], p[h, 2])))
            rows["<30 against >30"].append(float(roc_auc_score(soon[h & back], e[h & back])))
            rows["ROC-AUC NO"].append(float(roc_auc_score(~back[h], 1 - r[h])))
            rows["urgency"].append(float(fast_urgency(code[h], p[h], choose_factors(label[~h], p[~h])[0])))
        inside = {d: float(roc_auc_score(soon[places == d], p[places == d, 2])) for d in np.unique(places)}
        return rows, {"whether": wr, "when": we}, inside
    out = {"alone or joined: averages": {}, "gain from adding a model: average, folds": {}, "weights": {}, "ROC-AUC <30 inside each destination": {},
           "correlation of log-odds of when with the route": {n: float(np.corrcoef(odds["route"]["when"], o["when"])[0, 1]) for n, o in odds.items()}}
    memory = {}

    def record(names):
        key = " + ".join(names)
        if key not in memory:
            memory[key], out["weights"][key], out["ROC-AUC <30 inside each destination"][key] = score(names)
            out["alone or joined: averages"][key] = {s: float(np.mean(v)) for s, v in memory[key].items()}
        return memory[key]
    for base in ("no route", "one network", "16 networks", "naive Bayes with pairs", "corrections and products", "join"):
        for extra in ("route", "route of destination only", "no route", "corrections and products"):
            if extra != base:
                a, b = record([base]), record([base, extra])
                out["gain from adding a model: average, folds"][f"{base}, adding {extra}"] = {s: [float(np.mean(np.subtract(b[s], a[s]))), np.subtract(b[s], a[s]).round(5).tolist()] for s in a}
    record(["route"])
    # The join's own three parts with weights learned here, and the same with the route in the place of the two questions model, or beside it.
    three = ["naive Bayes with pairs", "16 networks", "corrections and products"]
    for title, names in {"route in the place of corrections and products": [*three[:2], "route"], "route beside them": [*three, "route"]}.items():
        a, b = record(three), record(names)
        out["gain from adding a model: average, folds"][f"three parts, {title}"] = {s: [float(np.mean(np.subtract(b[s], a[s]))), np.subtract(b[s], a[s]).round(5).tolist()] for s in a}
    return out
