"""The best model so far (three models joined with weights for each question), where naive Bayes and the two questions model know which diagnosis codes are similar. The similarity is learned from the visits, without labels."""
import numpy as np
import scipy.sparse as sp
import torch

import experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
import experiments.multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as network
import experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs as joined
from common.folds import SEED, inner_splits
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_kmeans_groups_of_diagnosis_codes_with_similar_patients_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Groups
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import neutral_smoothing
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose
from experiments.pca_then_logistic_regression__all_columns_one_hot_and_scaled_plus_components_of_diagnosis_codes_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Illness
from experiments.pca_then_logistic_regressions_for_returning_and_for_early_return__corrections_by_destination_administrative_products_and_components_of_diagnosis_codes_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Parent, questions
from explorations.averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge import C_WHEN, C_WHETHER, FREEDOM, NETWORK, STARTS, WHEN, WHETHER
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import codes, final, ranking
from sklearn.linear_model import LogisticRegression

NAME = "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`pca_then_logistic_regressions_for_returning_and_for_early_return__corrections_by_destination_administrative_products_and_components_of_diagnosis_codes_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`:
put in the place of the two questions model, the model with scales of codes raised ROC-AUC of <30 of the joined predictions on every fold (+0.0016), and together with learned groups in naive Bayes by 0.0020, with urgency +0.0021. There
the joining weights were learned on saved predictions of other folds, whose models had seen the patients of the scored fold. Only a run in which everything is learned inside the training folds can be compared with the best model.
Learning the similarity in other ways was the alternative, but it matters only if the best model gains from it at all."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the best model so far on every fold; urgency is higher on average.
Why: no part of the best model can relate one diagnosis code to another, so joining them cannot supply it. The knowledge is about when a patient returns, which is the weak side of the best model.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if the same model with codes that swap places at random gains half as much or more, or if the log loss of whether falls as much as that of when."""
COMPARE_TO = ["naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs",
              "pca_then_logistic_regressions_for_returning_and_for_early_return__corrections_by_destination_administrative_products_and_components_of_diagnosis_codes_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 4, 5, 7, 8, 9]
MEMORY_GB = 9
GPU = True
KEEP_MODELS = True

SPLITS = 3                                                    # as in the compared model
CHOSEN = {"whether": (*WHETHER, C_WHETHER), "when": (*WHEN, C_WHEN), "freedom": FREEDOM}    # fixed settings of the compared model
SCALE = {"whether": 0.3, "when": 1.0}                         # chosen in all 5 folds of the two questions model with scales


class Bayes:
    """Naive Bayes with pairs, settings of the compared model. similar: learned groups of codes; swapped: the same groups with codes dealt at random; none: as in the compared model."""

    def __init__(self, X, y, codes_are):
        self.groups = None if codes_are == "none" else Groups(X, deal=0 if codes_are == "swapped" else None)
        with neutral_smoothing():
            self.data = bayes.prepare(X if self.groups is None else self.groups(X), y, [10])
            self.w, self.bias, _ = bayes.fit_weights(bayes.with_pairs(self.data, 10), self.data["k"], self.data["E"].shape[1], 1e-3)

    def __call__(self, X):
        X = X if self.groups is None else self.groups(X)
        with neutral_smoothing():
            return bayes.scores_of(bayes.with_pairs(self.data, 10, self.data["encoder"](X)), self.w, self.bias).astype(float)


class Networks:
    def __init__(self, X, y, codes_are):
        torch.cuda.empty_cache()
        self.columns = network.encoder(X).fit(X)
        self.nets = network.train(network.dense(self.columns, X), network.codes(y), NETWORK["hidden"], network.starts(NETWORK, range(SEED, SEED + STARTS)), NETWORK["epochs"])

    def __call__(self, X):
        return network.probabilities(self.nets, network.dense(self.columns, X)).mean(axis=0)


class Questions:
    """The two questions model, with the scales of codes by destination unless codes_are is none."""

    def __init__(self, X, y, codes_are):
        t = y.to_numpy()
        self.inputs, self.models = Parent(X, y, CHOSEN), {}
        self.extra = None if codes_are == "none" else Illness(X, deal=0 if codes_are == "swapped" else None)
        Z = self.columns(X)
        for q, target, rows in (("whether", t != "NO", np.ones(len(t), bool)), ("when", t == "<30", t != "NO")):
            self.models[q] = LogisticRegression(C=CHOSEN[q][2], max_iter=3000).fit(Z[q][rows], target[rows])

    def columns(self, X):
        P = self.inputs(X)
        if self.extra is not None:
            E = self.extra(X)
            P = {q: sp.hstack([A, E * SCALE[q]], format="csr") for q, A in P.items()}
        return P

    def __call__(self, X):
        Z = self.columns(X)
        return questions.combine(*(questions.chance(self.models[q], Z[q]) for q in ("whether", "when")))


PARTS = {"naive Bayes": Bayes, "networks": Networks, "two questions": Questions}


def train_part(kind, X, y, codes_are):
    """The part trained on all rows, and what it says about patients it did not see."""
    held = np.zeros((len(X), 3))
    for a, b in inner_splits(X, y, SPLITS):
        held[b] = PARTS[kind](X.iloc[a], y.iloc[a], codes_are)(X.iloc[b])
    return PARTS[kind](X, y, codes_are), held


def fit(X_train, y_train):
    parts = {k: train_part(k, X_train, y_train, "similar") for k in PARTS}
    return {"full": {k: v[0] for k, v in parts.items()}, "held out": {k: v[1] for k, v in parts.items()}, "top": joined.fit_weights(X_train, y_train, [v[1] for v in parts.values()])}


def predict(model, X):
    p = joined.join(model["top"]["models"], [part(X) for part in model["full"].values()])
    return choose(p, model["top"]["factors"]), p


def explain(folds):
    out = {}
    for f in folds:
        m, t = f.model, codes(f.y_valid)
        held, there = {("similar", k): v for k, v in m["held out"].items()}, {("similar", k): part(f.X_valid) for k, part in m["full"].items()}
        for codes_are in ("none", "swapped"):
            for k in ("naive Bayes", "two questions"):
                part, held[codes_are, k] = train_part(k, f.X_train, f.y_train, codes_are)
                there[codes_are, k] = part(f.X_valid)
        found, models = {}, {"no part knows (the compared model)": ("none", "none"), "both know": ("similar", "similar"), "only naive Bayes knows": ("similar", "none"),
                             "only two questions knows": ("none", "similar"), "codes swapped at random in both": ("swapped", "swapped")}
        weights, scores = {}, {}
        for name, (a, b) in models.items():
            keys = [(a, "naive Bayes"), ("similar", "networks"), (b, "two questions")]      # the networks are the same in all
            top = joined.fit_weights(f.X_train, f.y_train, [held[k] for k in keys])
            p = joined.join(top["models"], [there[k] for k in keys])
            found[name] = {**ranking(t, p), **final(t, p, top["factors"])}
            weights[name] = {q: joined.part_weights(c).tolist() for q, c in top["models"].items()}
            scores[name] = p
        # Who gains: by rows of the first diagnosis, and by destination.
        loss = {k: -np.log(np.maximum(p[np.arange(len(t)), t], 1e-9)) for k, p in scores.items()}
        gain = 1000 * (loss["no part knows (the compared model)"] - loss["both know"])
        rows, home = f.X_valid["diag_1"].map(f.X_train["diag_1"].value_counts()).fillna(0).to_numpy(), f.X_valid["discharge_disposition_id"].to_numpy()
        who = {"first diagnosis under 200 rows": rows < 200, "200 to 1,000": (rows >= 200) & (rows < 1000), "over 1,000": rows >= 1000, "home": home == "1", "home with care": home == "6", "nursing facility": home == "3",
               "rehabilitation": home == "22", "another hospital": home == "2", "elsewhere": ~np.isin(home, ["1", "2", "3", "6", "22"])}
        out[f"fold {f.number}"] = {"same settings": found, "weights": weights, "factors": m["top"]["factors"], "C": m["top"]["C"], "inner urgency": m["top"]["inner urgency"],
                                   "thousandths of log loss saved per patient: rows, saved": {k: [int(u.sum()), float(gain[u].mean()) if u.any() else None] for k, u in who.items()}}
    return out
