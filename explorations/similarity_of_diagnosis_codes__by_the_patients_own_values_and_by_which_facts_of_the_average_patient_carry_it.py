"""Scales of diagnosis codes help because they describe each code by its average patient. Is this knowledge about the illness, or a detour to the patient's own values? And which facts of the average patient carry it?"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from common.folds import SEED, outer_folds
from experiments.pca_then_logistic_regression__all_columns_one_hot_and_scaled_plus_components_of_diagnosis_codes_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import PLACES, kind_of
from experiments.pca_then_logistic_regressions_for_returning_and_for_early_return__corrections_by_destination_administrative_products_and_components_of_diagnosis_codes_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Parent, questions
from explorations.averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge import C_WHEN, C_WHETHER, FREEDOM, WHEN, WHETHER
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import codes, ranking, show
from explorations.diagnoses__by_variance_explained_beyond_other_columns_in_each_representation import DIAGNOSES

NAME = "similarity_of_diagnosis_codes__by_the_patients_own_values_and_by_which_facts_of_the_average_patient_carry_it"
MOTIVATED_BY = """`pca_then_logistic_regressions_for_returning_and_for_early_return__corrections_by_destination_administrative_products_and_components_of_diagnosis_codes_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`:
scales of codes by destination raised ROC-AUC of <30 by 0.0024, separate codes in the same place by at most 0.0002, and the profile of the average patient alone gave 0.0024. But the question when of that model corrects only administrative
columns by destination on 4 of 5 folds, and a code's average patient resembles the patient himself (age, procedures, history). So the scales could be a detour to corrections of the patient's own columns, not knowledge about
illnesses. This decides how the main finding of the direction must be read, so it comes before looking for other uses of the similarity."""
MODE = "FOCUS"
QUESTION = """(1) If the patient's own place on the same axes (from his other columns) is given by destination instead of the place of his diagnoses, is the gain the same? Do the diagnoses still add when both are there?
Fixed before running: the similarity is knowledge about illnesses if the scales of the diagnoses still raise ROC-AUC of <30 on all 5 folds, by at least half of their gain, when the patient's own place is already there.
(2) Which facts of the average patient carry it: a profile made from one family of columns only, and from all but that family."""
MEMORY_GB = 8
LEAST, SIZE = 20, 15
CHOSEN = {"whether": (*WHETHER, C_WHETHER), "when": (*WHEN, C_WHEN), "freedom": FREEDOM}    # typical settings of the two questions model
SCALE = {"whether": 0.3, "when": 1.0}                                                          # chosen in all 5 folds of the experiment above
FAMILIES = {"where discharged to": ["discharge_disposition_id"], "how admitted": ["admission_type_id", "admission_source_id"], "medical specialty": ["medical_specialty"], "payer and weight recorded": ["payer_code", "weight"],
            "care during the stay": ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications"], "earlier visits and number of diagnoses": ["number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"],
            "age, sex and race": ["age", "gender", "race"]}


class Axes:
    """PCA of the average patients of the codes, and places of codes and of single patients on the same axes."""

    def __init__(self, X, columns):
        counts = pd.Series(X[DIAGNOSES].to_numpy().ravel()).value_counts().drop("?", errors="ignore")
        self.names = counts.index[counts >= LEAST].to_numpy()
        self.number, self.columns = {c: i for i, c in enumerate(self.names)}, columns
        dummies = [pd.get_dummies(X[c].astype(str), prefix=c, dtype=np.float32) for c in columns]
        D = pd.concat([d.loc[:, d.sum() >= 50] for d in dummies], axis=1)
        self.wanted, self.mean, self.std = D.columns, D.to_numpy().mean(0), np.maximum(D.to_numpy().std(0), 1e-2)
        S, L, n = (D.to_numpy() - self.mean) / self.std, self.listed(X), len(self.names)
        H = sp.csr_matrix((np.ones(L.size, np.float32), (np.repeat(np.arange(len(X)), 3), L.ravel())), shape=(len(X), n + 1)).minimum(1)[:, :n]
        seen = np.asarray(H.sum(0)).ravel()
        P = (H.T @ S) / np.maximum(seen, 1)[:, None] * (seen / (seen + 20))[:, None]
        self.pca = PCA(min(SIZE, P.shape[1], n - 1), random_state=SEED).fit(P)
        Z, own = self.pca.transform(P), self.pca.transform(S)
        self.code = np.vstack([Z / np.sqrt((Z ** 2).sum(1).mean()), np.zeros(Z.shape[1])])
        self.own_size = np.sqrt((own ** 2).sum(1).mean())

    def listed(self, X):
        return np.column_stack([X[c].map(self.number).fillna(len(self.names)).to_numpy(int) for c in DIAGNOSES])

    def of_diagnoses(self, X):
        L = self.listed(X)
        return np.column_stack([self.code[L[:, 0]], self.code[L[:, 1]] + self.code[L[:, 2]]])

    def of_patient(self, X):
        D = pd.concat([pd.get_dummies(X[c].astype(str), prefix=c, dtype=np.float32) for c in self.columns], axis=1).reindex(columns=self.wanted, fill_value=0).to_numpy()
        return self.pca.transform((D - self.mean) / self.std) / self.own_size


def by_place(V, X):
    n, w, place = *V.shape, kind_of(X)
    return sp.csr_matrix((V.ravel(), (np.repeat(np.arange(n), w), (place[:, None] * w + np.arange(w)).ravel())), shape=(n, w * len(PLACES)))


def explore(X, y):
    found, where, meaning = {}, {}, {}
    everything = [c for c in X if c not in DIAGNOSES]
    for a, b in outer_folds(X, y):
        A, B, t, real = X.iloc[a], X.iloc[b], y.iloc[a].to_numpy(), codes(y.iloc[b])
        inputs = Parent(A, y.iloc[a], CHOSEN)
        P, Q = inputs(A), inputs(B)

        def score(name, extras):
            answers = []
            for q, target, rows in (("whether", t != "NO", np.ones(len(t), bool)), ("when", t == "<30", t != "NO")):
                U, V = (sp.hstack([base[q], *(e[i] * SCALE[q] for e in extras)], format="csr") for i, base in enumerate((P, Q)))
                answers.append(questions.chance(LogisticRegression(C=CHOSEN[q][2], max_iter=3000).fit(U[rows], target[rows]), V))
            p = questions.combine(*answers)
            found.setdefault(name, []).append(ranking(real, p))
            return p
        axes = Axes(A, everything)
        diagnoses, own = ([by_place(f(M), M) for M in (A, B)] for f in (axes.of_diagnoses, axes.of_patient))
        # The patient's own values by destination as strongly as the diagnoses, and with three times the freedom of the penalty scale.
        free = [e * 3 for e in own]
        old = score("nothing added", [])
        new = score("diagnoses on the axes", [diagnoses])
        for name, e in (("patient on the axes", own), ("patient on the axes, weaker penalty", free)):
            score(name, [e])
            score(name + ", and diagnoses", [e, diagnoses])
        for family, columns in FAMILIES.items():
            for name, use in ((f"only {family}", columns), (f"all but {family}", [c for c in everything if c not in columns])):
                other = Axes(A, use)
                score(name, [[by_place(other.of_diagnoses(M), M) for M in (A, B)]])
        saved = 1000 * (-np.log(np.maximum(old[np.arange(len(real)), real], 1e-9)) + np.log(np.maximum(new[np.arange(len(real)), real], 1e-9)))
        kinds = kind_of(B)
        for i, d in enumerate(PLACES):
            where.setdefault(d, []).append([int((kinds == i).sum()), float(saved[kinds == i].sum() / len(B))])
        # What the first axes mean: the columns with the largest weights, and the codes at both ends.
        if not meaning:
            large = np.bincount(axes.listed(A).ravel(), minlength=len(axes.names) + 1)[:-1] >= 300
            for i, w in enumerate(axes.pca.components_[:5]):
                order = [j for j in np.argsort(axes.code[:-1, i]) if large[j]]
                meaning[f"axis {i + 1}, {axes.pca.explained_variance_ratio_[i]:.2f} of the variance"] = {
                    "columns": {axes.wanted[j]: round(float(w[j]), 2) for j in np.argsort(-np.abs(w))[:8]}, "codes, high end": [axes.names[j] for j in order[::-1][:10]], "codes, low end": [axes.names[j] for j in order[:10]]}
    base = found["nothing added"]
    return {"nothing added": show(base), "gain: average, folds": {k: show(v, base) for k, v in found.items() if k != "nothing added"},
            "diagnoses, when the patient is already there": {k: show(found[k + ", and diagnoses"], found[k]) for k in ("patient on the axes", "patient on the axes, weaker penalty")},
            "gain of the diagnoses by destination: rows, share of the log loss saved per patient of the fold, thousandths": where, "axes in the first fold": meaning}
