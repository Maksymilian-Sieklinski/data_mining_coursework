"""Every diagnosis code gets a place on a few scales, learned by PCA without labels from its patients and companion illnesses. Logistic regression lets each scale count differently for each kind of discharge destination."""
import numpy as np
from scipy import sparse
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_kmeans_groups_of_diagnosis_codes_with_similar_patients_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Groups, added_to_best
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors, cross_entropy, in_order, make_columns, new_classifier
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import codes, ranking
from explorations.diagnoses__by_variance_explained_beyond_other_columns_in_each_representation import CHAPTERS, DIAGNOSES, group
from explorations.diagnosis_codes__by_which_codes_carry_information_beyond_other_columns_and_which_codes_are_alike import KINDS

NAME = "pca_then_logistic_regression__all_columns_one_hot_and_scaled_plus_components_of_diagnosis_codes_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_kmeans_groups_of_diagnosis_codes_with_similar_patients_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`:
with equal settings, learned groups raised ROC-AUC of <30 on every fold (+0.0008), random groups did not, and the gain came mainly from pairs with the destination. But 20 or 60 groups, by patients or by companions, gave
similar gains, so the borders between groups look arbitrary, and each of the three positions was counted apart. A place on smooth scales needs no borders, and the second and third diagnosis can share it. Shrinking codes towards their group
in naive Bayes is the alternative, but it would keep the borders."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than with a weight for every chapter of the first diagnosis at every destination, on every fold.
Why: (1) how an illness changes the meaning of the destination follows from what its patients and companion illnesses are like, and this varies smoothly between codes, so scales describe it better than groups with borders. (2) Codes with few
rows borrow from similar ones, so patients with a rare first diagnosis gain at least as much as others.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason 1 is wrong if codes that swap places at random gain half as much or more, or if k-means groups or chapters in exactly the same place in the model gain as much. Reason 2 is
wrong if the log loss saved per patient is smaller for first diagnoses under 200 training rows than for the others."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled_plus_chapter_of_first_diagnosis_by_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
USES = ["naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5, 8]
MEMORY_GB = 8
PENALTIES = [0.003, 0.01, 0.03, 0.1, 0.3]    # C
SCALES = [0.3, 1.0, 3.0]                     # the new columns are multiplied by this: larger means a weaker penalty for them
PLACES = sorted(set(KINDS.values())) + ["the rest"]


def kind_of(X):
    return X["discharge_disposition_id"].map(KINDS).fillna("the rest").map({k: i for i, k in enumerate(PLACES)}).to_numpy(int)


class Illness:
    """Each patient: the scales of the first diagnosis, then the sum of those of the second and third. By default one copy per kind of destination."""

    def __init__(self, X, how="components", by_place=True, positions=(0, 1), deal=None):
        self.by_place, self.positions = by_place, positions
        g = Groups(X)
        if how == "components":
            P = g.profiles["both"]
        elif how == "groups":
            P = np.eye(g.group.max() + 1)[g.group]
        else:
            named = np.unique([group(c, CHAPTERS) for c in g.names], return_inverse=True)[1]
            P = np.eye(named.max() + 1)[named]
        if deal is not None:
            P = np.random.default_rng(deal).permutation(P)
        self.names, self.seen, self.width = g.names, g.seen, P.shape[1]
        self.number = {c: i for i, c in enumerate(g.names)}
        self.P = np.vstack([P, np.zeros(self.width)]).astype(np.float32)    # last row: missing or rarer than 20 rows

    def __call__(self, X):
        L = [X[c].map(self.number).fillna(len(self.names)).to_numpy(int) for c in DIAGNOSES]
        V = np.column_stack([(self.P[L[0]], self.P[L[1]] + self.P[L[2]])[i] for i in self.positions])
        place = kind_of(X) if self.by_place else np.zeros(len(X), int)
        n, w = V.shape
        blocks = (len(PLACES) if self.by_place else 1) * w
        return sparse.csr_matrix((V.ravel(), (np.repeat(np.arange(n), w), (place[:, None] * w + np.arange(w)).ravel())), shape=(n, blocks))


def design(columns, extra, X, scale):
    Z = columns.transform(X)
    return sparse.csr_matrix(Z) if extra is None else sparse.hstack([sparse.csr_matrix(Z), extra(X) * scale], format="csr")


def fit(X_train, y_train):
    held = {(s, C): np.zeros((len(X_train), 3)) for s in SCALES for C in PENALTIES}
    for a, b in inner_splits(X_train, y_train, 3):
        A, B, t = X_train.iloc[a], X_train.iloc[b], y_train.iloc[a]
        columns, extra = make_columns(A).fit(A), Illness(A)
        for s in SCALES:
            Z, H, classifier = design(columns, extra, A, s), design(columns, extra, B, s), new_classifier()
            for C in PENALTIES:
                held[s, C][b] = in_order(classifier.set_params(C=C).fit(Z, t), H)
    tried = {}
    for k, p in held.items():
        factors, score = choose_factors(y_train, p)
        tried[k] = {"urgency": score, "log loss": cross_entropy(y_train, p), "ROC-AUC <30": roc_auc_score(y_train == "<30", p[:, 2]), "factors": factors}
    s, C = max(tried, key=lambda k: tried[k]["urgency"])
    columns, extra = make_columns(X_train).fit(X_train), Illness(X_train)
    classifier = new_classifier().set_params(C=C).fit(design(columns, extra, X_train, s), y_train)
    return {"columns": columns, "extra": extra, "classifier": classifier, "factors": tried[s, C]["factors"], "scale": s, "C": C, "tried": tried}


def predict(model, X):
    p = in_order(model["classifier"], design(model["columns"], model["extra"], X, model["scale"]))
    return choose(p, model["factors"]), p


def explain(folds):
    out, tables, saved = {}, {"without the new columns": [], "components by destination": [], "chapters by destination": []}, {}
    effect = {}
    for f in folds:
        m, X, t = f.model, f.X_train, codes(f.y_valid)
        kinds = {"without the new columns": None, "components by destination": m["extra"], "components, no destination": Illness(X, by_place=False),
                 "first diagnosis only": Illness(X, positions=(0,)), "second and third only": Illness(X, positions=(1,)),
                 "k-means groups by destination": Illness(X, "groups"), "chapters by destination": Illness(X, "chapters"),
                 **{f"codes swapped at random {d}": Illness(X, deal=d) for d in range(3)}}
        p = {}
        for k, extra in kinds.items():
            c = new_classifier().set_params(C=m["C"]).fit(design(m["columns"], extra, X, m["scale"]), f.y_train)
            p[k] = in_order(c, design(m["columns"], extra, f.X_valid, m["scale"]))
        loss = {k: -np.log(np.maximum(q[np.arange(len(t)), t], 1e-9)) for k, q in p.items()}
        rows = f.X_valid["diag_1"].map(X["diag_1"].value_counts()).fillna(0).to_numpy()
        for band, use in {"under 200 rows": rows < 200, "200 to 1,000": (rows >= 200) & (rows < 1000), "over 1,000": rows >= 1000}.items():
            for k in ("components by destination", "chapters by destination", "k-means groups by destination"):
                saved.setdefault(f"{k}: first diagnosis {band}", []).append([int(use.sum()), float(1000 * (loss["without the new columns"] - loss[k])[use].mean())])
        out[f"fold {f.number}"] = {"chosen": {k: m[k] for k in ("scale", "C", "factors")}, "tried": {str(k): v for k, v in m["tried"].items()}, "same settings": {k: ranking(t, q) for k, q in p.items()}}
        for k in tables:
            tables[k].append(p[k])
        # What the scales say about a code: <30 against >30 as first diagnosis, at each destination compared with home.
        w = m["classifier"].coef_[:, -len(PLACES) * 2 * m["extra"].width:] * m["scale"]
        w = (w[list(m["classifier"].classes_).index("<30")] - w[list(m["classifier"].classes_).index(">30")]).reshape(len(PLACES), 2, -1)[:, 0]
        for c, v in zip(m["extra"].names, m["extra"].P[:-1] @ w.T):
            effect.setdefault(c, []).append(v)
    out["thousandths of log loss saved per patient, by rows of the first diagnosis: [rows, saved] per fold"] = saved
    counts = dict(zip(folds[0].model["extra"].names, folds[0].model["extra"].seen))
    big = [c for c, v in effect.items() if len(v) == len(folds) and counts.get(c, 0) >= 300]
    E = np.array([effect[c] for c in big])    # codes x folds x destinations
    if len(big):
        for i, d in enumerate(PLACES):
            change = E[:, :, i] - (0 if d == "home" else E[:, :, PLACES.index("home")])
            order = np.argsort(change.mean(1))
            out[f"log odds of <30 against >30 given by the scales of the first diagnosis, {d}{'' if d == 'home' else ' minus home'}: average, spread over folds"] = {
                "earlier": {big[j]: [round(float(change[j].mean()), 2), round(float(change[j].std()), 2)] for j in order[::-1][:12]}, "later": {big[j]: [round(float(change[j].mean()), 2), round(float(change[j].std()), 2)] for j in order[:12]}}
    out["joined with the best model"] = added_to_best(folds, {k: np.vstack(v) for k, v in tables.items()})
    return out
