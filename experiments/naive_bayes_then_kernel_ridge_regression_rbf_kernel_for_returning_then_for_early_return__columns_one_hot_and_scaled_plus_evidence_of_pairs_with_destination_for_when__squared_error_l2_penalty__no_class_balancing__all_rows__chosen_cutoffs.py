"""One RBF kernel for whether a patient returns and one for when. Only the second also compares the evidence of pairs with the discharge destination."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    aucs, by_group, gpu, groups_of, line, squared_error, targets, typical_distance)
from experiments.ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    GivenWeights, answer, join, on_cpu, predict, probabilities, question, scores, solved)
from experiments.naive_bayes_then_kernel_ridge_regression_rbf_kernel__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import WithEvidence

NAME = "naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
COMPARE_TO = ["ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "naive_bayes_then_kernel_ridge_regression_rbf_kernel__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MOTIVATED_BY = """The evidence of pairs with the destination helped the kernel to tell <30 from >30 and hurt NO on every fold. The two kernels for whether and when gained only from
their own smoothness, and ranked better with the column weights of the common model than with their own. So each finding points to where it belongs: common weights,
two kernels, and the evidence only in the kernel for when. Repairing the evidence for NO was the alternative, but whether depends mostly on other pairs."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than that of the two kernels without evidence.
Why: (1) the evidence of these pairs is about when: in the kernel for when it raises ROC-AUC of <30 against >30 among returning patients on every fold. (2) In the
kernel for whether it would do harm, because there the evidence of a training patient is counted on fewer patients than that of a new one, and a strong model of whether
learns this difference.
Wrong if: ROC-AUC of <30 is not higher on every fold. Reason 1 is wrong if the kernel for when, with all else unchanged, does not tell <30 from >30 better on every fold with the
evidence than without. Reason 2 is wrong if the evidence lowers the ranking of whether by as much or more when it is counted on one half of the training patients and the
kernel is trained on the other half, which removes the difference."""
LECTURES = [1, 2, 4, 5, 6]
MEMORY_GB = 10
GPU = True

WIDTHS = [0.25, 0.5, 1.0, 2.0]
PENALTIES = [1.0, 3.0, 10.0, 30.0, 100.0]


class EvidenceFrom(WithEvidence):
    """Column weights and evidence are learned from the given rows, with all three classes. The kernel may be trained on some of them, or on others."""

    def __init__(self, source_X, source_y):
        self.source = source_X, targets(source_y)

    def fit(self, X, T):
        super().fit(*self.source)
        self.typical = typical_distance(self.transform(X)["Z"])
        return self

    def evidence(self, X):
        place = self.trained_on.get_indexer(X.index) if hasattr(self, "trained_on") else None
        if (place >= 0).all():    # training patients: evidence that was counted without their own inner part
            if not hasattr(self, "own"):
                self.own = super().evidence(self.source[0])
            return self.own[place]
        return super().evidence(X)


class ShuffledEvidence(EvidenceFrom):
    """Added after the first run: every patient gets the evidence of another one, with the weights and the spread of the true evidence."""

    def transform(self, X):
        Z = super().transform(X)["Z"]
        other = torch.as_tensor(np.random.default_rng(len(X)).permutation(len(X)), device=Z.device)
        added = torch.as_tensor(self.added, device=Z.device)
        return {"Z": torch.where(added, Z[other], Z)}


class WeakEvidence(EvidenceFrom):
    """Added after the first run: evidence counts for a tenth of its squared distance."""

    def fit(self, X, T):
        super().fit(X, T)
        self.weights = np.where(self.added, np.sqrt(0.1), 1) * self.weights
        self.typical = typical_distance(self.transform(X)["Z"])
        return self


def makers(X, y):
    return {"whether": lambda: GivenWeights(X, targets(y)), "when": lambda: EvidenceFrom(X, y)}


def fit(X_train, y_train):
    y, settings = y_train.to_numpy(), [(w,) for w in WIDTHS]
    returned, splits = y != "NO", inner_splits(X_train, y_train, 3)
    out = {q: {(s, p): np.zeros(len(y)) for s in settings for p in PENALTIES} for q in ("whether", "when")}
    steps = []
    for a, b in splits:
        make = makers(X_train.iloc[a], y[a])
        for q in out:
            part = solved(*question(X_train.iloc[a], y[a], q), settings, PENALTIES, 2e-3, make[q])
            steps.append(part["steps"])
            for s, v in scores(part, X_train.iloc[b]).items():
                for j, p in enumerate(PENALTIES):
                    out[q][s, p][b] = v[:, j]
            del part
            torch.cuda.empty_cache()
    chosen, tried = {}, {}
    for q, use, t in (("whether", np.ones(len(y), bool), returned), ("when", returned, y == "<30")):
        tried[q] = {k: {"squared error": squared_error(t[use, None].astype(float), v[use, None]), "ROC-AUC": roc_auc_score(t[use], v[use])}
                    for k, v in out[q].items()}
        chosen[q] = min(tried[q], key=lambda k: tried[q][k]["squared error"])
    factors, inner = choose_factors(y_train, join(out["whether"][chosen["whether"]], out["when"][chosen["when"]]))
    make = makers(X_train, y)
    parts = {q: on_cpu(solved(*question(X_train, y, q), [chosen[q][0]], [chosen[q][1]], 3e-4, make[q])) for q in chosen}
    return {"parts": parts, "chosen": chosen, "factors": factors, "inner urgency": inner, "tried by question": tried, "inner steps": steps,
            "shares": targets(y).mean(0)}


def explain(folds):
    columns, saved, out = [f"score {c}" for c in CLASSES], {n: load(full) for n, full in zip(("two kernels", "evidence for all", "general kernel"), COMPARE_TO)}, {}
    for f in folds:
        m, y, V, X, t = f.model, f.y_valid.to_numpy(), f.X_valid, f.X_train, f.y_train.to_numpy()
        returned, shares = y != "NO", m["shares"]
        found = {"chosen": m["chosen"], "factors": m["factors"], "steps": [p["steps"] for p in m["parts"].values()], "inner steps": m["inner steps"],
                 "tried by question": {q: {str(k): v for k, v in d.items()} for q, d in m["tried by question"].items()},
                 "ranking": line(y, f.class_scores, shares), "within groups": by_group(y, f.class_scores, groups_of(V)),
                 "training": line(t, probabilities(m, X), shares)}
        for n, table in saved.items():
            z = table.loc[V.index, columns].to_numpy()
            found[f"{n}: ranking"], found[f"{n}: within groups"] = line(y, z, shares), by_group(y, z, groups_of(V))

        def judge(q, z):
            return roc_auc_score(returned, z) if q == "whether" else roc_auc_score(y[returned] == "<30", z[returned])

        def other(q, make, rows=None):
            s, p = m["chosen"][q]
            rows = np.ones(len(X), bool) if rows is None else rows
            return answer(solved(*question(X[rows], t[rows], q), [s], [p], 3e-4, make), V)

        # Reason 1: each question with and without the evidence, at the same width and penalty.
        plain, with_evidence = lambda: GivenWeights(X, targets(t)), lambda: EvidenceFrom(X, t)
        back, early = answer(m["parts"]["whether"], V), answer(m["parts"]["when"], V)
        no_early, more_back = other("when", plain), other("whether", with_evidence)
        found["when: without evidence, with"] = [judge("when", no_early), judge("when", early)]
        found["whether: without evidence, with"] = [judge("whether", back), judge("whether", more_back)]
        found["<30: no evidence, only when (this model), only whether, both"] = [
            roc_auc_score(y == "<30", join(a, b)[:, 2]) for a, b in ((back, no_early), (back, early), (more_back, no_early), (more_back, early))]

        # Added after the first run, which rejected reason 2: does evidence harm whether because it takes up distance that other columns need?
        for q in ("whether", "when"):
            found[f"{q}: evidence of other patients, evidence at a tenth of its weight"] = [
                judge(q, other(q, lambda: ShuffledEvidence(X, t))), judge(q, other(q, lambda: WeakEvidence(X, t)))]
        sim = m["parts"]["when"]["sim"]
        Z = m["parts"]["when"]["rows"]["Z"].numpy()
        found["share of squared distance that comes from evidence, when"] = float(Z[:, sim.added].var(axis=0).sum() / Z.var(axis=0).sum())

        # Reason 2: evidence counted on one half of the patients, kernels trained on the other. Column weights come from the first half in both.
        a, b = inner_splits(X, f.y_train, 2)[0]
        rows = np.zeros(len(X), bool)
        rows[b] = True
        for q in ("whether", "when"):
            found[f"{q}, counted on one half and trained on the other: without evidence, with"] = [
                judge(q, other(q, lambda: GivenWeights(X.iloc[a], targets(t[a])), rows)), judge(q, other(q, lambda: EvidenceFrom(X.iloc[a], t[a]), rows))]
            # The same size of training set, but evidence counted in the usual way on the training half itself.
            found[f"{q}, counted and trained on the same half: without evidence, with"] = [
                judge(q, other(q, lambda: GivenWeights(X.iloc[b], targets(t[b])), rows)), judge(q, other(q, lambda: EvidenceFrom(X.iloc[b], t[b]), rows))]
        out[f"fold {f.number}"] = found
    return out
