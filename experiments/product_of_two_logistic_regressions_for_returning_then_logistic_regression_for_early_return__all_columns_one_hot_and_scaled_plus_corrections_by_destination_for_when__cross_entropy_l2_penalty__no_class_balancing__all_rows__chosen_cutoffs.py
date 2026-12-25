"""Whether a patient returns is a product of two hidden chances; when is a logistic regression whose weights are corrected for each kind of destination."""
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import experiments.logistic_regression_for_staying_within_reach_times_logistic_regression_for_relapse_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as earlier
from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import brief, choose, choose_factors, make_columns
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import flagged, kind_of
from experiments.logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import OPTIONS, PENALTIES, add
from explorations.ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination import compare_slopes, readable

NAME = "product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """logistic_regression_for_staying_within_reach_times_logistic_regression_for_relapse_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs:
the product of two chances is the better model of whether patients return (log loss 0.6184 against 0.6202 for corrections by destination) but explains nothing about when, while
corrections by destination are the better model of when (0.5321 against 0.5352). Whether both can be used together is the open question of the direction, and it comes before asking what the
hidden part is, because a part that adds nothing to the best model of when would matter less."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than that of both compared models: the product with an uncorrected model of when, and corrections by destination for both questions.
Why: (1) the two repairs concern separate questions, so they do not compete: together they keep at least 80% of the sum of what each gains alone in ROC-AUC of <30.
(2) For whether, corrections by destination are a noisy copy of the product: hundreds of weights for what two chances say with one extra weight per column. So corrections have little to add once the product is there.
Wrong if: ROC-AUC of <30 is equal or lower than one of the two on any fold. Reason 1 is wrong if less than 80% of the sum is kept on average.
Reason 2 is wrong if adding the corrections to both parts of the product lowers the held-out log loss of whether by half or more of what they gain over one logistic regression."""
COMPARE_TO = ["logistic_regression_for_staying_within_reach_times_logistic_regression_for_relapse_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5, 9]
MEMORY_GB = 4
PRODUCT_C = [0.01, 0.03, 0.1, 0.3]     # 0.1 was at the edge of the earlier experiment in 3 folds
PLAIN_C = [0.03, 0.1]                  # one logistic regression for whether, only used in explain


def loss_of(target, p):
    return float(-np.log(np.where(target, p, 1 - p) + 1e-15).mean())


def early_model(C):
    return LogisticRegression(C=C, max_iter=3000, warm_start=True)


def fit(X_train, y_train):
    """Each question chooses by its own inner log loss. The options for when are those of the compared model with corrections, so that only whether differs from it."""
    y, kinds = y_train.to_numpy(), kind_of(X_train)
    back, soon = y != "NO", y == "<30"
    held_out = {q: {} for q in ("whether", "plain whether", "when")}
    for train, held in inner_splits(X_train, y_train, 3):
        columns = make_columns(X_train)
        Z, H = sp.csr_matrix(columns.fit_transform(X_train.iloc[train])), sp.csr_matrix(columns.transform(X_train.iloc[held]))
        only = back[train]
        for C in PRODUCT_C:
            held_out["whether"].setdefault(C, np.zeros(len(y)))[held] = earlier.product(earlier.fit_product(Z, only, C), H)
        for C in PLAIN_C:
            held_out["plain whether"].setdefault(C, np.zeros(len(y)))[held] = early_model(C).fit(Z, only).predict_proba(H)[:, 1]
        for option in OPTIONS:
            A, B, model = add(columns, Z, kinds[train], option)[only], add(columns, H, kinds[held], option), early_model(1)
            for C in PENALTIES["when"]:
                held_out["when"].setdefault((*option, C), np.zeros(len(y)))[held] = model.set_params(C=C).fit(A, soon[train][only]).predict_proba(B)[:, 1]
    loss = {q: {o: loss_of(soon[back], p[back]) if q == "when" else loss_of(back, p) for o, p in t.items()} for q, t in held_out.items()}
    best = {q: min(t, key=t.get) for q, t in loss.items()}
    best["when, no corrections"] = min((o for o in loss["when"] if o[0] == "none"), key=loss["when"].get)
    factors, score = choose_factors(y, earlier.combine(held_out["whether"][best["whether"]], held_out["when"][best["when"]]))
    columns = make_columns(X_train)
    Z = sp.csr_matrix(columns.fit_transform(X_train))
    return {"columns": columns, "whether": earlier.fit_product(Z, back, best["whether"]), "when": fit_when(columns, Z, kinds, back, soon, best["when"]), "best": best,
            "loss": loss, "factors": factors, "inner urgency": score}


def fit_when(columns, Z, kinds, back, soon, option):
    return early_model(option[2]).fit(add(columns, Z, kinds, option[:2])[back], soon[back])


def chance_early(columns, classifier, Z, kinds, option):
    return classifier.predict_proba(add(columns, Z, kinds, option[:2]))[:, 1]


def probabilities(model, X):
    Z = sp.csr_matrix(model["columns"].transform(X))
    return earlier.combine(earlier.product(model["whether"], Z), chance_early(model["columns"], model["when"], Z, kind_of(X), model["best"]["when"]))


def predict(model, X):
    p = probabilities(model, X)
    return choose(p, model["factors"]), p


def converged(call):
    """Runs an earlier function and notes whether its optimiser really finished."""
    old, seen = earlier.minimize, []

    def watched(*a, **k):
        done = old(*a, **k)
        seen.append([bool(done.success), int(done.nit), float(np.abs(done.jac).max())])
        return done
    earlier.minimize = watched
    try:
        return call(), seen[-1]
    finally:
        earlier.minimize = old


def explain(folds):
    import pandas as pd
    scores, out, pooled = [f"score {c}" for c in CLASSES], {}, {}
    saved = {"saved: product, when uncorrected": load(COMPARE_TO[0]), "saved: corrections for both": load(COMPARE_TO[1])}
    for f in folds:
        m, y, y0, best = f.model, f.y_valid.to_numpy(), f.y_train.to_numpy(), f.model["best"]
        back, soon, kinds, there, columns = y0 != "NO", y0 == "<30", kind_of(f.X_train), kind_of(f.X_valid), m["columns"]
        Z, H = sp.csr_matrix(columns.transform(f.X_train)), sp.csr_matrix(columns.transform(f.X_valid))
        found = {"chosen": {q: str(o) for q, o in best.items()}, "factors": m["factors"], "inner urgency": m["inner urgency"], "inner log loss": {q: {str(o): v for o, v in t.items()} for q, t in m["loss"].items()}}

        # Reason 1: each repair alone, both and neither, all chosen by the same inner log loss.
        whether = {"product": earlier.product(m["whether"], H), "one part": early_model(best["plain whether"]).fit(Z, back).predict_proba(H)[:, 1]}
        o = best["when, no corrections"]
        when = {"corrected": chance_early(columns, m["when"], H, there, best["when"]), "uncorrected": chance_early(columns, fit_when(columns, Z, kinds, back, soon, o), H, there, o)}
        answers = {f"{a}, when {b}": earlier.combine(whether[a], when[b]) for a in whether for b in when}
        answers.update({n: s.loc[f.X_valid.index, scores].to_numpy(float) for n, s in saved.items()})

        # Reason 2: corrections of every column, added to one part and to the product, at the freedom the compared model chose most often.
        wide, there_wide = add(columns, Z, kinds, ("everything", 0.1)), add(columns, H, there, ("everything", 0.1))
        answers["one part with corrections, when corrected"] = earlier.combine(early_model(best["plain whether"]).fit(wide, back).predict_proba(there_wide)[:, 1], when["corrected"])
        for C in (best["whether"], best["whether"] / 3):
            fitted, state = converged(lambda: earlier.fit_product(wide, back, C))
            answers[f"product with corrections, C {'chosen' if C == best['whether'] else 'a third'}, when corrected"] = earlier.combine(earlier.product(fitted, there_wide), when["corrected"])
            found[f"product with corrections, C {C:.3f}: finished, steps, largest gradient"] = state
        # Added after the first run: the product answers whether better, but ranks <30 no better than corrections do. Two reasons are tested.
        # (a) It loses after transfers what it gains at home: whether is taken from one model at home and from the other elsewhere.
        # (b) What it lacks is how the way of recording changes its meaning by destination: only those columns, or only all others, are corrected in both parts.
        fixed, at_home = 1 - answers["saved: corrections for both"][:, 0], there == "home"
        answers["whether: product at home, corrections elsewhere"] = earlier.combine(np.where(at_home, whether["product"], fixed), when["corrected"])
        answers["whether: corrections at home, product elsewhere"] = earlier.combine(np.where(at_home, fixed, whether["product"]), when["corrected"])
        for s in ("administrative", "all others"):
            fitted, state = converged(lambda: earlier.fit_product(add(columns, Z, kinds, (s, 0.1)), back, best["whether"] / 3))
            answers[f"product with corrections of {s}, C a third, when corrected"] = earlier.combine(earlier.product(fitted, add(columns, H, there, (s, 0.1))), when["corrected"])
            found[f"product with corrections of {s}: finished, steps, largest gradient"] = state
        answers["product, C a third, when corrected"] = earlier.combine(earlier.product(earlier.fit_product(Z, back, best["whether"] / 3), H), when["corrected"])
        found["ranking"] = {n: earlier.ranking(y, p) for n, p in answers.items()}
        r = {n: v["ROC-AUC <30"] for n, v in found["ranking"].items()}
        base = r["one part, when uncorrected"]
        found["gain in ROC-AUC <30 over neither: product, corrections for when, both"] = [r[n] - base for n in ("product, when uncorrected", "one part, when corrected", "product, when corrected")]

        # Who is found at equally many alarms, beside the compared model with corrections?
        n, first = int((f.predicted == "<30").sum()), (f.X_valid["number_inpatient"] == 0).to_numpy()
        early, home = y == "<30", there == "home"
        found["equally many alarms, recall: corrections for both, product, this model; real <30"] = {k: [*(float(flagged(answers[a], n)[g & early].mean()) for a in ("saved: corrections for both", "saved: product, when uncorrected", "product, when corrected")), int((g & early).sum())]
            for k, g in (("home, first", home & first), ("home, earlier inpatient visit", home & ~first), ("elsewhere, first", ~home & first), ("elsewhere, earlier inpatient visit", ~home & ~first))}
        t = probabilities(m, f.X_train)
        found["training"] = {**brief(f.y_train, choose(t, m["factors"])), **earlier.ranking(y0, t)}

        # The earlier experiment did not check that fit_reduced finished. The same five fits, with its C, are watched here.
        names = [q.split("__", 1)[1] for q in columns.get_feature_names_out()]
        C, watched = {1: 0.1, 2: 0.03, 3: 0.03, 4: 0.1, 5: 0.1}[f.number], {}
        for k, start in {"destination": ("discharge_",), "age": ("age_",), "earlier visits": ("number_inpatient", "number_emergency", "number_outpatient"),
                         "way of recording": ("payer_", "medical_specialty", "admission_"), "diagnoses": ("diag_", "number_diagnoses")}.items():
            keep = np.array([not q.startswith(start) for q in names], float)
            fitted, state = converged(lambda: earlier.fit_reduced(Z, back, C, keep))
            watched[k] = [*state, loss_of(y != "NO", earlier.product(fitted, H))]
        found["earlier fit_reduced: finished, steps, largest gradient, held-out log loss of whether"] = watched
        out[f"fold {f.number}"] = found
        for k, p in answers.items():
            pooled.setdefault(k, []).append(p)
    X, label = pd.concat([f.X_valid for f in folds]), np.concatenate([f.y_valid.to_numpy() for f in folds])
    pooled, kinds = {n: np.concatenate(p) for n, p in pooled.items()}, kind_of(X)
    out["by destination: ROC-AUC <30, log loss of whether, log loss of when"] = {k: {n: [roc_auc_score(label[kinds == k] == "<30", p[kinds == k, 2]), *(earlier.ranking(label[kinds == k], p[kinds == k])[q] for q in ("log loss of whether", "log loss of when"))]
        for n, p in pooled.items()} for k in np.unique(kinds)}
    A, names = readable(X)
    real = np.column_stack([label == c for c in CLASSES]).astype(float)
    out["slopes reproduced"], _ = compare_slopes(A, names, kinds, real, pooled)
    return out
