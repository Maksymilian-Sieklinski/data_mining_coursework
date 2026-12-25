"""Do the repairs of the preprocessing survive in the best joined model?"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from common.folds import outer_folds
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors, fast_urgency

NAME = "repaired_preprocessing__by_what_it_adds_to_the_best_joined_model_and_in_the_place_of_its_parts"
SHORT = ["naive Bayes", "naive Bayes with summaries", "networks", "two questions", "two questions with logarithms for whether", "additive with logarithms for whether", "additive", "best join"]
USES = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_summaries_of_drugs_visits_and_care_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regressions_for_returning_then_for_early_return__corrections_by_destination_and_administrative_products_with_numbers_as_logarithms_for_returning__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_numbers_as_logarithms_for_returning_and_as_they_are_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MOTIVATED_BY = """logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_numbers_as_logarithms_for_returning_and_as_they_are_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs:
a separate shape of the numbers for each question is the only repair so far that raises urgency on every fold (+0.001), in an additive model. A repair is only worth keeping if the best joined model gains from it, and saved predictions answer that in a minute.
Training the whole join again was the alternative, but only makes sense if this answer is yes."""
MODE = "FOCUS"
QUESTION = """Does the best joined model gain on every fold when its two questions model gets logarithms for whether, when its naive Bayes gets summaries, or when patients who died are set to never return?
Expected: no clear gain anywhere, because naive Bayes cuts numbers into ranges and networks bend lines, so the join already knows the curve."""


def explore(X, y):
    label = y.to_numpy()
    code = np.select([label == "NO", label == ">30"], [0, 1], 2)
    back, soon, part = code > 0, code == 2, np.zeros(len(X), int)
    for k, (_, held) in enumerate(outer_folds(X, y)):
        part[held] = k
    folds = np.unique(part)
    saved = {n: np.maximum(load(u).loc[X.index, ["score NO", "score >30", "score <30"]].to_numpy(float), 1e-6) for n, u in zip(SHORT, USES)}
    odds = {n: {"whether": np.log((p[:, 1] + p[:, 2]) / p[:, 0]), "when": np.log(p[:, 2] / p[:, 1])} for n, p in saved.items()}
    died = X["discharge_disposition_id"].isin(["11", "19", "20", "21"]).to_numpy()
    asked = {"whether": (np.ones(len(X), bool), back), "when": (back, soon)}

    def join(names):
        """Weights are learned on the held-out predictions of the other folds."""
        p = {}
        for q, (use, target) in asked.items():
            Z, p[q] = np.column_stack([odds[n][q] for n in names]), np.zeros(len(X))
            for k in folds:
                t = (part != k) & use
                p[q][part == k] = LogisticRegression(C=1000, max_iter=5000).fit(Z[t], target[t]).predict_proba(Z[part == k])[:, 1]
        return p

    def score(p):
        r, e = p["whether"], p["when"]
        q, rows = np.column_stack([1 - r, r * (1 - e), r * e]), {}
        for k in folds:
            h = part == k
            new = {**{f"ROC-AUC {c}": roc_auc_score(code[h] == i, q[h, i]) for i, c in enumerate(("NO", ">30", "<30"))},
                   "<30 against >30": roc_auc_score(soon[h & back], e[h & back]), "log loss of whether": log_loss(back[h], np.clip(r[h], 1e-9, 1 - 1e-9)),
                   "urgency": fast_urgency(code[h], q[h], choose_factors(label[~h], q[~h])[0])}
            for s, v in new.items():
                rows.setdefault(s, []).append(float(v))
        return rows

    never = lambda p: {**p, "whether": np.where(died, 1e-6, p["whether"])}
    usual = ["naive Bayes", "networks", "two questions"]
    p = join(usual)
    variants = {"usual three parts": p, "usual three parts, patients who died never return": never(p),
                "logarithms for whether in the two questions model": join([usual[0], usual[1], SHORT[4]]),
                "summaries in naive Bayes": join([SHORT[1], *usual[1:]]),
                "both repairs and patients who died never return": never(join([SHORT[1], usual[1], SHORT[4]])),
                "without the two questions model": join(usual[:2])}
    found = {n: score(q) for n, q in variants.items()}
    alone = {n: score(join([n])) for n in SHORT}
    more = {f"best join, adding {n}": (score(join(["best join", n])), alone["best join"]) for n in (SHORT[1], SHORT[4], SHORT[5], SHORT[6])}
    more.update({f"{n}, instead of the usual three parts": (v, found["usual three parts"]) for n, v in found.items() if n != "usual three parts"})
    # How different do the two versions of a part look to the join?
    pairs = {"two questions": (SHORT[3], SHORT[4]), "naive Bayes": (SHORT[0], SHORT[1]), "additive": (SHORT[6], SHORT[5])}
    more.update({f"{n}, repaired instead of usual, alone": (alone[b], alone[a]) for n, (a, b) in pairs.items()})
    visits, out = np.minimum(X["number_inpatient"].to_numpy(), 6), {}
    out["averages"] = {n: {s: float(np.mean(v)) for s, v in r.items()} for n, r in {**alone, **found}.items()}
    out["gain: average, folds"] = {n: {s: [round(float(np.mean(np.subtract(a[s], b[s]))), 5), np.subtract(a[s], b[s]).round(5).tolist()] for s in a} for n, (a, b) in more.items()}
    out["correlation of log-odds of the usual and the repaired part: whether, when"] = {n: [float(np.corrcoef(odds[a][q], odds[b][q])[0, 1]) for q in asked] for n, (a, b) in pairs.items()}
    out["expected minus observed returns per 100, inpatient visits 0 to 5 and 6 or more"] = {
        n: [round(100 * float((q[visits == v] - back[visits == v]).mean()), 2) for v in range(7)]
        for n, q in {**{n: 1 - saved[n][:, 0] / saved[n].sum(1) for n in SHORT}, "usual three parts": p["whether"]}.items()}
    return out
