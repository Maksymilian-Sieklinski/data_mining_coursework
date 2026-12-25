"""The best single model, two kernels, sees two different diagnosis codes as equally far apart, whatever they are. Here the kernel for when gets a graded distance: codes with similar average patients are closer."""
import numpy as np
import torch

import experiments.naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as parent
from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.pca_then_logistic_regression__all_columns_one_hot_and_scaled_plus_components_of_diagnosis_codes_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Illness
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import DEVICE, NAMES, typical_distance
from experiments.ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import answer, join, on_cpu, question, scores, solved
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import codes, final, ranking, show
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import join as join_tables

NAME = "pca_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__one_hot_and_evidence_of_pairs_with_destination_and_components_of_diagnosis_codes_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`similar_diagnosis_codes_after_a_transfer__by_codes_whose_outcomes_there_were_hidden_and_by_who_gains_in_the_best_model`: the scales predict when patients return even for codes whose outcomes at a destination were hidden (ROC-AUC
0.68 to 0.76 at another hospital), so illnesses really share how a destination works. An RBF kernel lets the destination change every column by itself, but with one-hot codes two different illnesses are always equally far apart, so it
cannot share anything between them. It is the best single model and half of the other joined model that ties for best. Giving the similarity to the networks was the alternative, but they carry little weight in the question when."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same two kernels without the graded distance on every fold.
Why: with the graded distance, patients with similar illnesses at the same destination count as near, which one-hot codes cannot express; no product with the destination has to be built, because the kernel multiplies over columns.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if codes with swapped places gain half as much or more, or if the gain in <30 against >30 is not larger among patients sent to another hospital than among
those sent home."""
COMPARE_TO = ["naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
USES = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_kmeans_groups_of_diagnosis_codes_with_similar_patients_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 4, 5, 6, 8]
MEMORY_GB = 10
GPU = True
SHARES = [0.0, 0.05, 0.1, 0.2, 0.4]      # share of the typical squared distance that comes from the scales of the codes; 0 = the compared kernel
PENALTIES = [1.0, 3.0, 10.0, 30.0]
READY = {}


class Graded(parent.EvidenceFrom):
    """The distance of the compared kernel for when, plus the distance between the places of the diagnoses."""

    def __init__(self, source_X, source_y, illness, share):
        super().__init__(source_X, source_y)
        self.illness, self.share, self.size = illness, share, None

    def places(self, X):
        return torch.as_tensor(self.illness(X).toarray(), dtype=torch.float32, device=DEVICE)

    def transform(self, X):
        out = super().transform(X)
        return out if self.size is None else {**out, "Z": torch.cat([out["Z"], (self.places(X) * self.size).to(out["Z"].dtype)], dim=1)}

    def fit(self, X, T):
        self.size = None
        # The part that does not depend on the scales is the same for every share: counted once for each set of training rows, then copied.
        key = (tuple(self.source[0].index[:50]), len(self.source[0]), len(X))
        if READY.get("key") != key:
            super().fit(X, T)
            if not hasattr(self, "own"):
                self.evidence(X)
            READY.clear()
            READY.update(key=key, state={k: v for k, v in self.__dict__.items() if k not in ("illness", "share", "size")})
        self.__dict__.update(READY["state"])
        if self.share > 0:
            ratio = float(self.typical) / float(typical_distance(self.places(X)))
            self.size = float(np.sqrt(self.share / (1 - self.share) * ratio))
            self.typical = typical_distance(self.transform(X)["Z"])
        return self


def places_of(X, deal=None):
    return Illness(X, by_place=False, deal=deal)


def fit(X_train, y_train):
    base, y = parent.fit(X_train, y_train), y_train.to_numpy()      # the compared model: its kernel for whether and its widths stay as they are
    back, chosen = y != "NO", base["chosen"]
    whether, when = np.zeros(len(y)), {(s, p): np.zeros(len(y)) for s in SHARES for p in PENALTIES}
    for a, b in inner_splits(X_train, y_train, 3):
        A, B = X_train.iloc[a], X_train.iloc[b]
        part = solved(*question(A, y[a], "whether"), [chosen["whether"][0]], [chosen["whether"][1]], 2e-3, parent.makers(A, y[a])["whether"])
        whether[b] = answer(part, B)
        illness = places_of(A)
        for s in SHARES:
            part = solved(*question(A, y[a], "when"), [chosen["when"][0]], PENALTIES, 2e-3, lambda: Graded(A, y[a], illness, s))
            v = next(iter(scores(part, B).values()))
            for j, p in enumerate(PENALTIES):
                when[s, p][b] = v[:, j]
            del part
            torch.cuda.empty_cache()
    error = {k: float(((v[back] - (y[back] == "<30")) ** 2).mean()) for k, v in when.items()}
    share, penalty = min(error, key=error.get)
    factors, inner = choose_factors(y_train, join(whether, when[share, penalty]))
    model = {"whether": base["parts"]["whether"], "width": chosen["when"][0], "share": share, "penalty": penalty, "error": error, "factors": factors, "inner urgency": inner, "chosen before": chosen, "when before": base["parts"]["when"]}
    model["when"] = kernel_for_when(model, X_train, y, places_of(X_train), share, penalty)
    return model


def kernel_for_when(model, X, y, illness, share, penalty):
    torch.cuda.empty_cache()
    return on_cpu(solved(*question(X, y, "when"), [model["width"]], [penalty], 3e-4, lambda: Graded(X, y, illness, share)))


def predict(model, X):
    p = join(answer(model["whether"], X), answer(model["when"], X))
    return NAMES[(p * model["factors"]).argmax(axis=1)], p


def explain(folds):
    out, old, new = {}, [], []
    for f in folds:
        m, X, t = f.model, f.X_train, codes(f.y_valid)
        y, back, V = f.y_train.to_numpy(), answer(m["whether"], f.X_valid), f.X_valid
        share, real = m["share"] or 0.1, places_of(X)
        when = {"without graded distance": answer(kernel_for_when(m, X, y, real, 0.0, m["penalty"]), V)}
        for s in SHARES[1:]:
            when[f"graded distance, share {s}"] = answer(kernel_for_when(m, X, y, real, s, m["penalty"]), V)
        for d in range(2):
            when[f"codes swapped at random {d}"] = answer(kernel_for_when(m, X, y, places_of(X, d), share, m["penalty"]), V)
        p = {k: join(back, v) for k, v in when.items()}
        place, mine = V["discharge_disposition_id"].to_numpy(), f"graded distance, share {share}"
        within = {}
        for name, u in {"home": place == "1", "home with care": place == "6", "nursing facility": place == "3", "another hospital": place == "2", "elsewhere": ~np.isin(place, ["1", "2", "3", "6"])}.items():
            if len(np.unique(t[u])) == 3:
                a, b = (ranking(t[u], p[k][u])["ROC-AUC <30 against >30"] for k in ("without graded distance", mine))
                within[name] = [int(u.sum()), float(a), float(b - a)]
        out[f"fold {f.number}"] = {"chosen": {k: m[k] for k in ("width", "share", "penalty", "factors")}, "chosen before": str(m["chosen before"]), "inner squared error": {str(k): v for k, v in m["error"].items()},
                                   "same settings": {k: ranking(t, q) for k, q in p.items()}, "<30 against >30 inside destinations: rows, without, gain": within}
        old.append(join(back, answer(m["when before"], V)))
        new.append(f.class_scores.astype(float))

    # Joined with naive Bayes, and with the best model that knows the similarity: from predictions, weights and cut-offs learned on the other folds.
    index, y = np.concatenate([f.X_valid.index for f in folds]), np.concatenate([f.y_valid.to_numpy() for f in folds])
    t, ends = codes(y), np.cumsum([0, *(len(f.y_valid) for f in folds)])
    take = lambda n: load(n).loc[index][[f"score {c}" for c in CLASSES]].to_numpy(float)
    parts = {"kernels": np.vstack(old), "graded kernels": np.vstack(new), "naive Bayes": take(USES[0]), "naive Bayes with groups": take(USES[1]), "best model told which codes are alike": take(USES[2])}

    def joined(names):
        rows = []
        for a, b in zip(ends, ends[1:]):
            v, rest = np.arange(a, b), np.setdiff1d(np.arange(len(t)), np.arange(a, b))
            p, _ = join_tables([parts[n] for n in names], t, rest, v)
            rows.append({**final(t[v], p[v], choose_factors(y[rest], p[rest])[0]), **ranking(t[v], p[v])})
        return rows
    first = joined(["naive Bayes", "kernels"])
    out["join of naive Bayes and kernels"] = show(first)
    for names in (["naive Bayes", "graded kernels"], ["naive Bayes with groups", "kernels"], ["naive Bayes with groups", "graded kernels"]):
        out["joined " + " + ".join(names) + " minus join of naive Bayes and kernels"] = show(joined(names), first)
    told = ["best model told which codes are alike"]
    alone = joined(told)
    out["joined told model alone"] = show(alone)
    for k in ("kernels", "graded kernels"):
        out[f"joined told model + {k} minus told model"] = show(joined([*told, k]), alone)
    return out
