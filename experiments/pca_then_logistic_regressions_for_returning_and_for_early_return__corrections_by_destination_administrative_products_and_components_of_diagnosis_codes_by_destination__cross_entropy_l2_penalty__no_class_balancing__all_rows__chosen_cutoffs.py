"""The two questions model, one of the three parts of the best model, also gets the scales of the diagnosis codes, with weights for each kind of discharge destination."""
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments import logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as questions
from experiments.pca_then_logistic_regression__all_columns_one_hot_and_scaled_plus_components_of_diagnosis_codes_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Illness
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import codes, final, join, ranking, show

NAME = "pca_then_logistic_regressions_for_returning_and_for_early_return__corrections_by_destination_administrative_products_and_components_of_diagnosis_codes_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`pca_then_logistic_regression__all_columns_one_hot_and_scaled_plus_components_of_diagnosis_codes_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`:
scales of codes by destination raised ROC-AUC of <30 by 0.0061 over the additive model, codes that swapped places by 0.0004 at equal settings, and patients with a rare first diagnosis gained most. But that model had no other combinations. The two questions
model corrects every column, also every code with 50 rows, for each destination. If the scales still help there, they know something that separate weights for codes cannot learn; if not, they were only a compact form of what the project
already has. Combining the scales with further columns was the alternative, but the first exploration of this direction saw agreement among relatives almost only for the destination."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same two questions model without the scales on every fold.
Why: (1) its corrections learn each code at each destination from that code's rows only, so the penalty silences most of them; the scales let similar codes learn together. (2) This concerns when, not whether, because similar codes agreed most
about when at a destination.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason 1 is wrong if codes that swap places at random gain half as much or more, or if the gain is not larger for first diagnoses under 200 training rows than over 1,000.
Reason 2 is wrong if the scales in the question whether alone save as much log loss as in the question when alone."""
COMPARE_TO = ["logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "pca_then_logistic_regression__all_columns_one_hot_and_scaled_plus_components_of_diagnosis_codes_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
USES = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_kmeans_groups_of_diagnosis_codes_with_similar_patients_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5, 8]
MEMORY_GB = 7
SCALES = [0.0, 0.3, 1.0, 3.0]      # the new columns are multiplied by this; 0 = not used


class Parent:
    """The inputs of the compared model for both questions, with its settings already chosen."""

    def __init__(self, X, y, chosen):
        self.chosen, kinds = chosen, questions.kind_of(X)
        self.columns = questions.make_columns(X)
        Z = sp.csr_matrix(self.columns.fit_transform(X))
        self.products = questions.pairs_of(self.columns, Z, (y != "NO").to_numpy() & questions.transferred(kinds))

    def __call__(self, X):
        kinds, Z = questions.kind_of(X), sp.csr_matrix(self.columns.transform(X))
        add = lambda q: questions.before.add(self.columns, Z, kinds, self.chosen[q][:2])
        return {"whether": add("whether"), "when": questions.with_products(add("when"), self.columns, Z, self.products, questions.transferred(kinds), self.chosen["freedom"])}


def answer(A, B, extra, extra_new, y, q, C, scale):
    """Chance of the answer yes to one question for the rows of B."""
    rows, target = (np.ones(len(y), bool), y != "NO") if q == "whether" else (y != "NO", y == "<30")
    if scale > 0:
        A, B = sp.hstack([A, extra * scale], format="csr"), sp.hstack([B, extra_new * scale], format="csr")
    return questions.chance(LogisticRegression(C=C, max_iter=3000).fit(A[rows], target[rows]), B)


def fit(X_train, y_train):
    parent, y = questions.fit(X_train, y_train), y_train.to_numpy()      # the compared model: its choices stay as they are
    best = parent["base"]["best"]
    chosen = {"whether": best["whether"], "when": (*best["when"][:2], parent["C"]), "freedom": parent["freedom"]}
    held = {(q, s): np.zeros(len(y)) for q in ("whether", "when") for s in SCALES}
    for a, b in inner_splits(X_train, y_train, 3):
        A, B = X_train.iloc[a], X_train.iloc[b]
        inputs, extra = Parent(A, y_train.iloc[a], chosen), Illness(A)
        P, Q, E, F = inputs(A), inputs(B), extra(A), extra(B)
        for q, s in held:
            held[q, s][b] = answer(P[q], Q[q], E, F, y[a], q, chosen[q][2], s)
    back = y != "NO"
    loss = {(q, s): questions.binary_loss(*((back, p) if q == "whether" else (y[back] == "<30", p[back]))) for (q, s), p in held.items()}
    scale = {q: min(SCALES, key=lambda s: loss[q, s]) for q in ("whether", "when")}
    factors, inner = questions.choose_factors(y, questions.combine(*(held[q, scale[q]] for q in ("whether", "when"))))
    inputs, extra = Parent(X_train, y_train, chosen), Illness(X_train)
    return {"chosen": chosen, "scale": scale, "loss": loss, "factors": factors, "inner urgency": inner, "inputs": inputs, "extra": extra, "train": (inputs(X_train), extra(X_train), y)}


def two_answers(model, X, extra=None, scale=None):
    P, E, y = model["train"]
    Q, scale = model["inputs"](X), scale or model["scale"]
    if extra is not None:
        E = extra[0]
    F = model["extra"](X) if extra is None else extra[1]
    return [answer(P[q], Q[q], E, F, y, q, model["chosen"][q][2], scale[q]) for q in ("whether", "when")]


def predict(model, X):
    p = questions.combine(*two_answers(model, X))
    return questions.choose(p, model["factors"]), p


def explain(folds):
    out, saved, new, old = {}, {}, [], []
    for f in folds:
        m, X, t = f.model, f.X_train, codes(f.y_valid)
        # Where the inner splits chose 0, the checks use 1, so that every kind of scale is really compared.
        s = {q: v or 1.0 for q, v in m["scale"].items()}
        off = {"whether": 0.0, "when": 0.0}
        used = {q: v for q, v in s.items()}
        w0, t0 = two_answers(m, f.X_valid, scale=off)
        w1, t1 = two_answers(m, f.X_valid, scale=used)
        p = {"without the scales": questions.combine(w0, t0), "scales by destination": questions.combine(w1, t1), "scales only in whether": questions.combine(w1, t0), "scales only in when": questions.combine(w0, t1)}
        others = {"scales, no destination": dict(by_place=False), "k-means groups by destination": dict(how="groups"), "chapters by destination": dict(how="chapters"),
                  **{f"codes swapped at random {d}": dict(deal=d) for d in range(3)}}
        for k, options in others.items():
            e = Illness(X, **options)
            p[k] = questions.combine(*two_answers(m, f.X_valid, (e(X), e(f.X_valid)), used))
        # Added after the first run: the question when of the compared model corrects only administrative columns by destination, so any pairing of codes with destinations could have helped.
        # Separate codes (no similarity) in exactly the same place, with four strengths of their own; and each of the two profiles alone.
        def with_places(P):
            e = Illness(X)
            e.width, e.P = P.shape[1], np.vstack([P, np.zeros(P.shape[1])]).astype(np.float32)
            return e(X), e(f.X_valid)
        for v in (0.3, 1.0, 3.0, 10.0):
            p[f"separate codes by destination, scale {v}"] = questions.combine(*two_answers(m, f.X_valid, with_places(np.eye(len(m["extra"].names))), {"whether": v, "when": v}))
        P = m["extra"].P[:-1]
        half = P.shape[1] // 2
        p["average patient only"] = questions.combine(*two_answers(m, f.X_valid, with_places(P[:, :half]), used))
        p["companion illnesses only"] = questions.combine(*two_answers(m, f.X_valid, with_places(P[:, half:]), used))
        both = [sp.hstack([a, b], format="csr") for a, b in zip((m["train"][1], m["extra"](f.X_valid)), with_places(np.eye(len(m["extra"].names))))]
        p["scales and separate codes"] = questions.combine(*two_answers(m, f.X_valid, both, used))
        loss = {k: -np.log(np.maximum(q[np.arange(len(t)), t], 1e-9)) for k, q in p.items()}
        rows = f.X_valid["diag_1"].map(X["diag_1"].value_counts()).fillna(0).to_numpy()
        for band, use in {"under 200 rows": rows < 200, "200 to 1,000": (rows >= 200) & (rows < 1000), "over 1,000": rows >= 1000}.items():
            if use.any():
                saved.setdefault(band, []).append([int(use.sum()), float(1000 * (loss["without the scales"] - loss["scales by destination"])[use].mean())])
        out[f"fold {f.number}"] = {"chosen": {**{k: str(v) for k, v in m["chosen"].items()}, "scale": m["scale"], "factors": m["factors"]}, "inner loss": {str(k): v for k, v in m["loss"].items()},
                                   "same settings": {k: ranking(t, q) for k, q in p.items()}}
        new.append(p["scales by destination"])
        old.append(p["without the scales"])
    out["thousandths of log loss saved per patient, by rows of the first diagnosis: [rows, saved] per fold"] = saved

    # Does the changed part make the joined model better? The three parts joined from their predictions, weights and cut-offs learned on the other folds.
    index = np.concatenate([f.X_valid.index for f in folds])
    y = np.concatenate([f.y_valid.to_numpy() for f in folds])
    t, ends = codes(y), np.cumsum([0, *(len(f.y_valid) for f in folds)])
    take = lambda n: load(n).loc[index][[f"score {c}" for c in CLASSES]].to_numpy(float)
    parts = {"naive Bayes": take(USES[0]), "networks": take(USES[1]), "two questions": np.vstack(old), "two questions with scales": np.vstack(new), "naive Bayes with groups": take(USES[2])}

    def joined(names):
        rows = []
        for a, b in zip(ends, ends[1:]):
            v, rest = np.arange(a, b), np.setdiff1d(np.arange(len(t)), np.arange(a, b))
            p, _ = join([parts[n] for n in names], t, rest, v)
            rows.append({**final(t[v], p[v], questions.choose_factors(y[rest], p[rest])[0]), **ranking(t[v], p[v])})
        return rows
    three = joined(["naive Bayes", "networks", "two questions"])
    out["join of three parts"] = show(three)
    for names in (["naive Bayes", "networks", "two questions with scales"], ["naive Bayes with groups", "networks", "two questions"], ["naive Bayes with groups", "networks", "two questions with scales"], ["naive Bayes", "networks"]):
        out["joined " + " + ".join(names) + " minus join of three parts"] = {"difference": show(joined(names), three)}["difference"]
    return out
