"""How much does each choice of the shared preprocessing matter when a model is trained again with another choice?"""
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.data import CLASSES
from common.folds import inner_splits, outer_folds
from common.scores import all_scores
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors, cross_entropy, in_order

NAME = "preprocessing_choices__each_changed_alone_in_logistic_regression_by_scores_and_by_patients_whose_class_changes"
MOTIVATED_BY = """what_the_shared_preprocessing_loses__by_value_errors_contradictions_and_what_repairs_add_to_two_models found few faults, but it only added columns to finished predictions. It cannot show what happens when
a choice is replaced: a higher limit for merging rare values, empty fields filled in instead of kept, age as a number, extreme values cut off. The limit of 50 rows and the own category for '?' were never
questioned for this model. This comes before a repaired flexible model, because it says which choices are worth repairing there."""
MODE = "BROAD"
QUESTION = """Which preprocessing choices change the scores of the plain logistic regression by more than training on other patients does, and is any alternative better on every fold?
Expected: cutting or ranking extreme counts helps NO and >30 a little; filling in empty fields hurts, because the empty field itself says how a visit was recorded; the merging limit hardly matters
between 10 and 200 and hurts at 1,000, because rare destinations and specialties are lost."""
MEMORY_GB = 4
PENALTIES = [0.01, 0.03]
DIAGNOSES = ["diag_1", "diag_2", "diag_3"]


class Prepared:
    """The shared preprocessing with one choice changed. Everything is learned from the rows given to `learn`."""

    def __init__(self, limit=50, limit_diagnoses=None, numbers="as they are", age_number=False, fill=False, drop_rare_drugs=False):
        self.o = dict(limit=limit, limit_diagnoses=limit_diagnoses or limit, numbers=numbers, age_number=age_number, fill=fill, drop=drop_rare_drugs)

    def number_table(self, X):
        N = X[self.numbers].to_numpy(float)
        kind = self.o["numbers"]
        if kind == "logarithm":
            N = np.log1p(N)
        elif kind == "cut at the 99th percentile":
            N = np.minimum(N, self.top)
        elif kind == "ranks":
            N = np.column_stack([(np.searchsorted(s, v, "left") + np.searchsorted(s, v, "right")) / 2 / len(s) for s, v in zip(self.sorted, N.T)])
        if self.o["age_number"]:
            N = np.column_stack([N, X["age"].str.extract(r"(\d+)")[0].astype(float)])
        return N

    def text_table(self, X):
        T = X[self.texts]
        return T.mask(T == "?").fillna(self.common) if self.o["fill"] else T

    def learn(self, X):
        self.numbers, self.texts = [c for c in X if X[c].dtype != object], [c for c in X if X[c].dtype == object and not (c == "age" and self.o["age_number"])]
        if self.o["drop"]:
            self.texts = [c for c in self.texts if X[c].value_counts(normalize=True).iloc[0] < 0.99]
        N = X[self.numbers].to_numpy(float)
        self.top, self.sorted = np.percentile(N, 99, axis=0), np.sort(N, axis=0).T
        self.top = np.maximum(self.top, 1)
        # The most common value that is not empty; a column that is empty everywhere stays empty.
        self.common = {c: next((v for v in X[c].value_counts().index if v != "?"), "?") for c in self.texts}
        self.scaler = StandardScaler().fit(self.number_table(X))
        T = self.text_table(X)
        self.encoders = [(columns, OneHotEncoder(min_frequency=limit, handle_unknown="infrequent_if_exist").fit(T[columns])) for columns, limit in
                         (([c for c in self.texts if c not in DIAGNOSES], self.o["limit"]), (DIAGNOSES, self.o["limit_diagnoses"]))]
        return self

    def __call__(self, X):
        T = self.text_table(X)
        return hstack([csr_matrix(self.scaler.transform(self.number_table(X))), *[e.transform(T[c]) for c, e in self.encoders]]).tocsr()


CHOICES = {
    "usual": {}, "usual, trained on 90% of the patients": {},
    "values merged under 10 rows": {"limit": 10}, "values merged under 200 rows": {"limit": 200}, "values merged under 1,000 rows": {"limit": 1000},
    "only diagnoses merged under 1,000 rows": {"limit_diagnoses": 1000},
    "numbers as logarithms": {"numbers": "logarithm"}, "numbers cut at the 99th percentile": {"numbers": "cut at the 99th percentile"}, "numbers as ranks": {"numbers": "ranks"},
    "age as one number": {"age_number": True}, "empty fields filled with the most common value": {"fill": True},
    "columns with one value in 99% of rows dropped": {"drop_rare_drugs": True}}


def train_and_predict(X, y, V, options):
    held_out = {C: np.zeros((len(X), 3)) for C in PENALTIES}
    for train, held in inner_splits(X, y, 3):
        prepared = Prepared(**options).learn(X.iloc[train])
        Z, H = prepared(X.iloc[train]), prepared(X.iloc[held])
        m = LogisticRegression(max_iter=3000, warm_start=True)
        for C in PENALTIES:
            held_out[C][held] = in_order(m.set_params(C=C).fit(Z, y.iloc[train]), H)
    chosen = {C: choose_factors(y, p) for C, p in held_out.items()}
    C = max(chosen, key=lambda c: chosen[c][1])
    prepared = Prepared(**options).learn(X)
    Z = prepared(X)
    p = in_order(LogisticRegression(C=C, max_iter=3000).fit(Z, y), prepared(V))
    return p, choose(p, chosen[C][0]), C, Z.shape[1]


def explore(X, y):
    rows, guesses, columns, chosen = {c: [] for c in CHOICES}, {c: np.empty(len(X), dtype=object) for c in CHOICES}, {}, {}
    for train, held in outer_folds(X, y):
        A, a, V, v = X.iloc[train], y.iloc[train], X.iloc[held], y.iloc[held].to_numpy()
        for name, options in CHOICES.items():
            B, b = A, a
            if "90%" in name:    # one of ten patient-wise parts left out
                keep = inner_splits(A, a, 10)[0][0]
                B, b = A.iloc[keep], a.iloc[keep]
            p, guess, C, n = train_and_predict(B, b, V, options)
            s, back = all_scores(v, guess, p), v != "NO"
            rows[name].append({"urgency": s["urgency"], **{f"ROC-AUC {c}": s[f"ROC-AUC {c}"] for c in CLASSES}, "log loss": cross_entropy(v, p),
                               "<30 against >30": roc_auc_score(v[back] == "<30", np.log(p[back, 2] / p[back, 1]))})
            guesses[name][held] = guess
            columns.setdefault(name, []).append(n)
            chosen.setdefault(name, []).append(C)
    out = {}
    for name in CHOICES:
        d = {k: np.array([r[k] - u[k] for r, u in zip(rows[name], rows["usual"])]) for k in rows[name][0]}
        out[name] = {"columns": float(np.mean(columns[name])), "penalties": chosen[name], "average": {k: float(np.mean([r[k] for r in rows[name]])) for k in d},
                     "minus usual: average, folds": {k: [round(float(v.mean()), 5), v.round(5).tolist()] for k, v in d.items()},
                     "patients of 100 whose predicted class changes": 100 * float((guesses[name] != guesses["usual"]).mean())}
    return out
