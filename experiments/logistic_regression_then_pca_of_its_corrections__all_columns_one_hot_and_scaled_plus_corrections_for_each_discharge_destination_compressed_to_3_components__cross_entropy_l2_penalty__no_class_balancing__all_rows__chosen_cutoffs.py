"""What would every destination change for a patient? These answers are compressed to three themes with PCA, and only the themes are used as corrections."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from common.data import CLASSES
from common.folds import SEED, inner_splits
from experiments import logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as corrections
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import brief, choose, choose_factors, make_columns
from experiments.logistic_regression_for_dying_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chance_of_dying_with_a_weight_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import simple
from explorations.surprise_of_the_discharge_destination__by_outcome_and_what_it_adds_to_a_finished_model import ADMINISTRATIVE, KINDS as NINE, log_chances

NAME = "logistic_regression_then_pca_of_its_corrections__all_columns_one_hot_and_scaled_plus_corrections_for_each_discharge_destination_compressed_to_3_components__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """logistic_regressions_for_destination_and_readmission_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_risk_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs:
11 numbers per patient carry as much as about 4,000 corrections, but nine principal components of the patients carried only half, and with a quarter of the patients the
corrections were not worse, so they are not mostly noise. Then the corrections themselves should follow a few themes. Finding these themes shows what it is about
resembling another destination that matters, which adding more hand-made numbers would not. Ordinary PCA keeps what varies most between patients; here
it is applied to what the destination changes, so that variance means importance."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: with only three themes, ROC-AUC of <30 is higher on every fold than that of the plain logistic regression, and on average at least 75% of the gain of
the full corrections remains.
Why: (1) a destination changes the meaning of the columns along a few shared themes, not column by column. (2) These themes are mostly how much a patient resembles
those sent to other destinations, more than how high the usual risk is or what varies most between patients.
Wrong if: ROC-AUC of <30 is equal or lower on any fold, or less than 75% of the gain remains. Reason 1 is wrong if three random directions keep as much, if corrections
for destinations shuffled between patients have three themes as strong, or if the themes of different folds do not agree more than those of shuffled destinations. Reason 2 is wrong if
corrections allowed only along the nine chances of destination keep less than half of the gain, or not more than those along the two log-odds of the plain model, four simple columns, or nine
principal components of the patients."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5, 8]
MEMORY_GB = 6

THEMES, K = 3, len(corrections.KINDS)
KINDS = list(corrections.KINDS)


class Themes:
    """Splits a fitted model with corrections into common weights and corrections, and finds the principal components of the corrections."""
    def __init__(self, classifier, Z, kinds, freedom):
        n = Z.shape[1]
        W = classifier.coef_[[list(classifier.classes_).index(c) for c in CLASSES]]
        self.b = classifier.intercept_[[list(classifier.classes_).index(c) for c in CLASSES]]
        self.common = W[:, :n].T
        B = np.stack([W[:, n * (k + 1):n * (k + 2)] * np.sqrt(freedom) for k in range(K)])    # destination, class, column
        B = B - B.mean(1, keepdims=True)    # the same number for all classes changes no probability
        self.share = np.sqrt(np.array([(kinds == k).mean() for k in KINDS])).repeat(3)    # destinations count by their patients
        self.B = B.reshape(K * 3, n).T * self.share
        P = np.asarray(Z @ self.B)
        self.mean = P.mean(0)
        self.pca = PCA(K * 2).fit(P)
        self.V = self.pca.components_.T

    def profile(self, Z):
        """What every destination would change for each patient, minus what it changes on average."""
        return np.asarray(Z @ self.B) - self.mean

    def probabilities(self, Z, kinds, P):
        """The common model, plus the corrections in P for the real destination. The average correction of each destination always stays."""
        own = ((P + self.mean) / self.share).reshape(len(P), K, 3)[np.arange(len(P)), [KINDS.index(k) for k in kinds]]
        s = np.asarray(Z @ self.common) + self.b + own
        e = np.exp(s - s.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def compressed(self, Z, kinds, V):
        return self.probabilities(Z, kinds, self.profile(Z) @ V @ V.T)


def fit(X_train, y_train):
    X, y = X_train, y_train
    full = corrections.fit(X, y)    # exactly the compared model, with the same chosen settings
    (C, r), kinds, p = full["chosen"], corrections.kind_of(X), np.zeros((len(X), 3))
    for a, b in inner_splits(X, y, 3):
        columns = make_columns(X)
        Z, H = columns.fit_transform(X.iloc[a]), columns.transform(X.iloc[b])
        t = Themes(corrections.new_classifier(C).fit(corrections.with_corrections(Z, kinds[a], r), y.iloc[a]), Z, kinds[a], r)
        p[b] = t.compressed(H, kinds[b], t.V[:, :THEMES])
    factors, score = choose_factors(y, p)
    return {"full": full, "columns": full["columns"], "factors": factors, "inner urgency": score,
            "themes": Themes(full["classifier"], full["columns"].transform(X), kinds, r)}


def predict(model, X):
    t = model["themes"]
    p = t.compressed(model["columns"].transform(X), corrections.kind_of(X), t.V[:, :THEMES])
    return choose(p, model["factors"]), p


def agreement(A, B):
    """Average canonical correlation of two sets of numbers for the same patients. 1: they say the same."""
    qa, qb = (np.linalg.qr(M - M.mean(0))[0] for M in (A, B))
    return float(np.linalg.svd(qa.T @ qb, compute_uv=False).mean())


def explain(folds):
    out, shuffled_themes = {}, []
    for f in folds:
        m, t, y, random = f.model, f.model["themes"], f.y_valid.to_numpy(), np.random.default_rng(SEED)
        kinds, there, (C, r) = corrections.kind_of(f.X_train), corrections.kind_of(f.X_valid), m["full"]["chosen"]
        Z, V = m["columns"].transform(f.X_train), m["columns"].transform(f.X_valid)
        rank = lambda p: corrections.ranking(y, p)
        found = {"chosen C and freedom": [C, r], "factors": m["factors"], "inner urgency": m["inner urgency"], "variance of each theme": t.pca.explained_variance_,
                 "ranking by number of themes": {str(n): rank(t.compressed(V, there, t.V[:, :n])) for n in range(K * 2 + 1)},
                 "within each destination, 0, 3 and all themes": {str(n): corrections.within_kinds(y, t.compressed(V, there, t.V[:, :n]), there) for n in (0, THEMES, K * 2)}}

        # Reason 1: random directions, and corrections learned for shuffled destinations.
        draws = [t.V @ np.linalg.qr(random.normal(size=(K * 2, THEMES)))[0] for _ in range(10)]
        found["three random directions"] = [rank(t.compressed(V, there, D))["ROC-AUC <30"] for D in draws]
        mixed = random.permutation(kinds)
        s = Themes(corrections.new_classifier(C).fit(corrections.with_corrections(Z, mixed, r), f.y_train), Z, mixed, r)
        shuffled_themes.append(s)
        found["shuffled destinations: variance of each theme"] = s.pca.explained_variance_

        # Reason 2: corrections allowed only along other numbers.
        everything = [c for c in f.X_train if c != "discharge_disposition_id"]
        plain = LogisticRegression(C=0.03, max_iter=3000).fit(Z, f.y_train)
        odds = lambda M: (lambda s: s[:, 1:] - s[:, :1])(plain.decision_function(M))
        D, E = (np.asarray(M.todense() if hasattr(M, "todense") else M, dtype=np.float32) for M in (Z, V))
        patients = PCA(len(NINE), random_state=SEED).fit(D)
        along = {"nine chances": tuple(log_chances(f.X_train, M, 0.3, everything) for M in (f.X_train, f.X_valid)), "two log-odds": (odds(Z), odds(V)),
                 "four simple columns": (simple(f.X_train), simple(f.X_valid)), "nine components of the patients": (patients.transform(D), patients.transform(E))}
        along["chances and log-odds"] = tuple(np.hstack([a, b]) for a, b in zip(along["nine chances"], along["two log-odds"]))
        T, P = t.profile(Z), t.profile(V)
        found["corrections only along"], found["share of each of the first three themes explained by"] = {}, {}
        for n, (a, b) in along.items():
            mean, sd = a.mean(0), a.std(0) + 1e-9
            A, B = np.column_stack([np.ones(len(a)), (a - mean) / sd]), np.column_stack([np.ones(len(b)), (b - mean) / sd])
            w = np.linalg.lstsq(A, T, rcond=None)[0]
            found["corrections only along"][n] = rank(t.probabilities(V, there, B @ w))
            left = (P - B @ w) @ t.V[:, :THEMES]
            found["share of each of the first three themes explained by"][n] = 1 - left.var(0) / (P @ t.V[:, :THEMES]).var(0)

        # What the themes are: the columns they are made of, what they correlate with, and what they do in each destination.
        names = m["columns"].get_feature_names_out()
        source = np.array([max((c for c in f.X_train if n.split("__", 1)[1] == c or n.split("__", 1)[1].startswith(c + "_")), key=len) for n in names])
        S = P @ t.V[:, :THEMES]
        L = along["nine chances"][1]
        for j in range(THEMES):
            w = t.B @ t.V[:, j]
            part = {c: float(np.cov(np.asarray(V[:, np.flatnonzero(source == c)] @ w[source == c]).ravel(), S[:, j])[0, 1] / S[:, j].var()) for c in np.unique(source)}
            spread = w * np.sqrt(np.asarray(D.var(0)))
            top = np.argsort(-np.abs(spread))[:12]
            effect = (t.V[:, j] / t.share).reshape(K, 3) * S[:, j].std()
            found[f"theme {j + 1}"] = {"share made of": dict(sorted(part.items(), key=lambda v: -v[1])[:10]), "administrative share": sum(v for c, v in part.items() if c in ADMINISTRATIVE),
                "largest single columns": {names[i]: spread[i] for i in top}, "correlation with chance of": {k: np.corrcoef(L[:, i], S[:, j])[0, 1] for i, k in enumerate(NINE)},
                "correlation with log-odds of >30 and <30": [np.corrcoef(along["two log-odds"][1][:, i], S[:, j])[0, 1] for i in (0, 1)],
                "one standard deviation more changes the log-odds of <30 against NO and of <30 against >30 by": {k: [effect[i, 2] - effect[i, 0], effect[i, 2] - effect[i, 1]] for i, k in enumerate(KINDS)}}
        found["training"] = {**brief(f.y_train, choose(t.compressed(Z, kinds, t.V[:, :THEMES]), m["factors"])), **corrections.ranking(f.y_train.to_numpy(), t.compressed(Z, kinds, t.V[:, :THEMES]))}
        out[f"fold {f.number}"] = found

    # Do the models of different folds find the same themes? All score the same patients.
    X = folds[0].X_valid
    real, mixed = ([t.profile(f.model["columns"].transform(X)) @ t.V[:, :THEMES] for f, t in zip(folds, ts)] for ts in ([f.model["themes"] for f in folds], shuffled_themes))
    pairs = [(i, j) for i in range(len(folds)) for j in range(i)]
    out["agreement of the three themes between folds"] = {"real destinations": [agreement(real[i], real[j]) for i, j in pairs], "shuffled destinations": [agreement(mixed[i], mixed[j]) for i, j in pairs]}
    return out
