"""Diagnosis codes keep their own weights, but also share the weights of their ICD-9 section and chapter. Later diagnosis scripts reuse its parts."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from common.data import CLASSES, patients_of
from common.folds import SEED
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    brief, choose, choose_factors, cross_entropy, in_order, inner_probabilities, make_columns, new_classifier, pairs)
from explorations.diagnoses__by_variance_explained_beyond_other_columns_in_each_representation import CHAPTERS, DIAGNOSES, SECTIONS, group

NAME = "logistic_regression__all_columns_one_hot_and_scaled_plus_diagnosis_sections_and_chapters__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same logistic regression with codes only on every fold.
Why: the codes hold information of their own about <30, but about 70% of what one-hot codes fit is noise, because each code must
learn its weight from its own few rows. Codes of one ICD-9 section behave partly alike (sections hold about 70% of the information of
the codes with less than half of the columns). With section and chapter columns the penalty shrinks a rare code towards its section
instead of towards 0, so codes borrow rows from their relatives.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if sections and chapters with the codes dealt out at random
gain half as much or more, or if the gain is not larger with a quarter of the training patients than with all."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4

PENALTIES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]    # C, the inverse of the strength; the compared model chose 0.01 or 0.03


class WithExtra:
    """The columns of the compared model, plus one-hot columns of derived categories. `extra` turns X into a table of texts."""
    def __init__(self, extra, base=lambda X: X):
        self.extra, self.base = extra, base

    def fit_transform(self, X):
        self.main = make_columns(self.base(X))
        self.more = OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist")
        return sp.hstack([self.main.fit_transform(self.base(X)), self.more.fit_transform(self.extra(X))], format="csr")

    def transform(self, X):
        return sp.hstack([self.main.transform(self.base(X)), self.more.transform(self.extra(X))], format="csr")


def groups_of(X, kinds=(SECTIONS, CHAPTERS), deal=None):
    """Section and chapter of each of the three diagnoses. `deal` replaces each code by another before it is looked up."""
    table = {}
    for k, starts in enumerate(kinds):
        for c in DIAGNOSES:
            look = {v: group((deal or {}).get(v, v), starts) for v in X[c].unique()}
            table[f"{c} level {k}"] = X[c].map(look)
    return pd.DataFrame(table, index=X.index)


def without_codes(X):
    return X.drop(columns=DIAGNOSES)


def fit_with(X, y, new_columns, penalties=PENALTIES):
    """Same selection as in the compared experiment: C and factors with the best inner urgency score."""
    tried = {}
    for C, p in inner_probabilities(X, y, new_columns, new_classifier, penalties).items():
        factors, score = choose_factors(y, p)
        tried[C] = {"factors": factors, "urgency": score, "log loss": cross_entropy(y, p), "ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2])}
    C = max(tried, key=lambda c: tried[c]["urgency"])
    columns = new_columns(X)
    classifier = new_classifier().set_params(C=C).fit(columns.fit_transform(X), y)
    return {"columns": columns, "classifier": classifier, "factors": tried[C]["factors"], "C": C, "tried": tried}


def fit(X_train, y_train):
    return fit_with(X_train, y_train, lambda X: WithExtra(groups_of))


def predict(model, X):
    p = in_order(model["classifier"], model["columns"].transform(X))
    return choose(p, model["factors"]), p


def ranking(y, p):
    y = np.asarray(y)
    return {**{f"ROC-AUC {c}": roc_auc_score(y == c, p[:, i]) for i, c in enumerate(CLASSES)}, **pairs(y, p), "log loss": cross_entropy(y, p)}


def refit(X, y, V, columns, C):
    """Probabilities for V of a model with these columns and this penalty."""
    return in_order(new_classifier().set_params(C=C).fit(columns.fit_transform(X), y), columns.transform(V))


def selection(f):
    m = f.model
    q = in_order(m["classifier"], m["columns"].transform(f.X_train))
    return {"chosen C": m["C"], "chosen factors": m["factors"], "tried": {str(c): t for c, t in m["tried"].items()},
            "columns": m["classifier"].coef_.shape[1], "ranking": ranking(f.y_valid, f.class_scores),
            "training": {**brief(f.y_train, choose(q, m["factors"])), **ranking(f.y_train, q)}}


def explain(folds):
    saved, out = load(COMPARE_TO[0]), {}
    every = pd.unique(pd.concat([pd.concat([f.X_train, f.X_valid])[DIAGNOSES] for f in folds]).to_numpy().ravel())
    random = np.random.default_rng(SEED)
    deals = [dict(zip(every, random.permutation(every))) for _ in range(2)]
    for f in folds:
        y, C = f.y_valid.to_numpy(), f.model["C"]
        found = {**selection(f), "ranking of the compared model": ranking(y, saved.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy())}
        run = lambda columns, X=f.X_train, t=f.y_train, C=C: refit(X, t, f.X_valid, columns, C)
        plain = run(make_columns(f.X_train))
        found["same C: codes only"] = ranking(y, plain)
        # Do real relatives matter, or only more columns?
        found["same C: codes dealt out at random to the groups"] = [ranking(y, run(WithExtra(lambda X, d=d: groups_of(X, deal=d)))) for d in deals]
        # What do the diagnoses add at all, and at which level?
        found["same C: no diagnoses"] = ranking(y, refit(
            without_codes(f.X_train), f.y_train, without_codes(f.X_valid), make_columns(without_codes(f.X_train)), C))
        for name, kinds in (("chapters", (CHAPTERS,)), ("sections", (SECTIONS,)), ("sections and chapters", (SECTIONS, CHAPTERS))):
            found[f"same C: {name} instead of codes"] = ranking(y, run(WithExtra(lambda X, k=kinds: groups_of(X, k), without_codes)))
        # Where is the gain: patients with a rare code?
        counts = {c: f.X_train[c].value_counts() for c in DIAGNOSES}
        rare = np.any([f.X_valid[c].map(counts[c]).fillna(0).to_numpy() < 200 for c in DIAGNOSES], axis=0)
        found["patients with and without a code under 200 rows: rows, ROC-AUC <30 codes only, with groups"] = {
            name: [int(g.sum()), roc_auc_score(y[g] == "<30", plain[g, 2]), roc_auc_score(y[g] == "<30", f.class_scores[g, 2])]
            for name, g in (("with", rare), ("without", ~rare)) if len(np.unique(y[g])) == 3}
        # Borrowing should help more when rows are scarce. Each number of patients with several penalties.
        patients = patients_of(f.X_train)
        unique = np.random.default_rng(SEED).permutation(np.unique(patients))
        keep = np.isin(patients, unique[:len(unique) // 4])
        A, t = f.X_train[keep], f.y_train[keep]
        found["a quarter of the patients, by C: codes only, with groups, no diagnoses"] = {
            str(c): [ranking(y, run(make_columns(A), A, t, c)), ranking(y, run(WithExtra(groups_of), A, t, c)),
                     ranking(y, refit(without_codes(A), t, without_codes(f.X_valid), make_columns(without_codes(A)), c))] for c in (0.01, 0.03, 0.1)}
        # Added after the first run, because the groups did not help although they are real (random groups are worse).
        # Second reason: the extra columns loosen the penalty on the diagnoses. Then a common, stricter scale should bring the gain.
        found["same C: codes and groups multiplied by"] = {
            f"{a}, {b}": ranking(y, run(Scaled(a, b))) for a, b in ((0.7, 0), (1.4, 0), (0.7, 0.7), (0.5, 0.5), (1, 0.3), (0.5, 1))}
        # Third reason: codes of one section are not alike enough beyond what other columns say. Weights learned on two separate halves
        # of the patients: does a code agree with itself, and with the average of its relatives in the other half?
        first = np.isin(patients, unique[:len(unique) // 2])
        found["agreement of code weights between halves of the patients"] = alike(
            *[code_weights(f.X_train[h], f.y_train[h]) for h in (first, ~first)])
        out[f"fold {f.number}"] = found
    return out


class Scaled(WithExtra):
    """Codes times a and groups times b: a smaller column is penalised more."""
    def __init__(self, a, b):
        super().__init__(groups_of)
        self.a, self.b = a, b

    def fit_transform(self, X):
        Z = super().fit_transform(X)
        names = self.main.get_feature_names_out()
        self.scale = sp.diags(np.concatenate([np.where(["__diag_" in n for n in names], self.a, 1.0), np.full(Z.shape[1] - len(names), float(self.b))]))
        return Z @ self.scale

    def transform(self, X):
        return super().transform(X) @ self.scale


def code_weights(X, y, C=0.1):
    """Weight of <30 minus the average of the other two classes, for every diagnosis code, and the rows that have it."""
    columns = make_columns(X)
    model = new_classifier().set_params(C=C).fit(columns.fit_transform(X), y)
    w = dict(zip(model.classes_, model.coef_))
    w = dict(zip(columns.get_feature_names_out(), w["<30"] - (w["NO"] + w[">30"]) / 2))
    rows = [(c, v, w[f"onehotencoder__{c}_{v}"], n) for c in DIAGNOSES for v, n in X[c].value_counts().items() if f"onehotencoder__{c}_{v}" in w and v != "?"]
    return pd.DataFrame(rows, columns=["column", "code", "weight", "rows"]).set_index(["column", "code"])


def alike(A, B):
    T = A.join(B, lsuffix="_a", rsuffix="_b", how="inner").reset_index()
    out = {}
    def agreement(u, v, n):
        return float(np.cov(u, v, aweights=n)[0, 1] / np.sqrt(np.cov(u, aweights=n) * np.cov(v, aweights=n)))
    for name, starts in (("section", SECTIONS), ("chapter", CHAPTERS)):
        place = T["column"] + [group(c, starts) for c in T["code"]]
        total = T["rows_b"].groupby(place).transform("sum") - T["rows_b"]
        mean = ((T["weight_b"] * T["rows_b"]).groupby(place).transform("sum") - T["weight_b"] * T["rows_b"]) / total.where(total > 0)
        use = (total > 0).to_numpy()
        if use.sum() > 5:
            out[f"codes with relatives in the same {name}; agreement with itself; with its relatives"] = [
                int(use.sum()), agreement(T["weight_a"][use], T["weight_b"][use], T["rows_a"][use]), agreement(T["weight_a"][use], mean[use], T["rows_a"][use])]
    return out
