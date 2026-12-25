"""Two questions, two preparations: numbers as logarithms for whether a patient returns, as they are for when."""
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from common.data import CLASSES
from common.folds import inner_splits
from common.scores import all_scores
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import PENALTIES, choose, choose_factors
from experiments.logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import binary_loss, chance, combine, new_classifier

NAME = "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_numbers_as_logarithms_for_returning_and_as_they_are_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """preprocessing_choices__each_changed_alone_in_logistic_regression_by_scores_and_by_patients_whose_class_changes: of eleven changed choices none was better in urgency on every fold, but one pulled in two directions.
Logarithms of the numbers raise ROC-AUC of NO on every fold (+0.002) and lower <30 against >30 on every fold (-0.002); ranks do the same more strongly. So one preparation for both questions is a
compromise, and a model with two questions can avoid it. Repairing the numbers inside a network was the alternative, but it would not show which question needs which shape."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than when both questions get the numbers as they are, by 0.0005 to 0.003, and so is ROC-AUC of NO.
Why: the chance of returning rises fast with the first earlier visits and then flattens, which a logarithm follows. Among patients who return, the share of early returns keeps rising with every further
inpatient visit, which only the plain count follows.
Wrong if: ROC-AUC of <30 is not higher on some fold. The reason is wrong if logarithms do not rank <30 against >30 worse than plain numbers on every fold, or if giving back only the plain number of inpatient visits to a
model of when with logarithms repairs less than half of that loss."""
COMPARE_TO = ["logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4


def prepare(X, logarithms):
    """The shared preprocessing, with log(1 + number) for the named columns."""
    numbers, texts = [c for c in X if X[c].dtype != object], [c for c in X if X[c].dtype == object]
    curved, plain = [c for c in numbers if c in logarithms], [c for c in numbers if c not in logarithms]
    return make_column_transformer((make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), curved), (StandardScaler(), plain),
                                   (OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist"), texts))


def numbers_of(X):
    return [c for c in X if X[c].dtype != object]


def fit(X_train, y_train):
    y, curved = y_train.to_numpy(), numbers_of(X_train)
    back, soon = y != "NO", y == "<30"
    first, second = {C: np.zeros(len(y)) for C in PENALTIES}, {C: np.zeros(len(y)) for C in PENALTIES}
    for train, held in inner_splits(X_train, y_train, 3):
        A, B, only = X_train.iloc[train], X_train.iloc[held], back[train]
        logs, plain = prepare(A, curved).fit(A), prepare(A, []).fit(A)
        Z, H, U, W = logs.transform(A), logs.transform(B), plain.transform(A)[only], plain.transform(B)
        one, two = new_classifier(), new_classifier()
        for C in PENALTIES:
            first[C][held] = chance(one.set_params(C=C).fit(Z, back[train]), H)
            second[C][held] = chance(two.set_params(C=C).fit(U, soon[train][only]), W)
    # Exactly the selection of the compared model.
    tried = {f"{a} then {b}": (*choose_factors(y, combine(first[a], second[b])), a, b) for a in PENALTIES for b in PENALTIES}
    factors, score, C1, C2 = max(tried.values(), key=lambda t: t[1])
    logs, plain = prepare(X_train, curved).fit(X_train), prepare(X_train, []).fit(X_train)
    return {"logs": logs, "plain": plain, "one": new_classifier().set_params(C=C1).fit(logs.transform(X_train), back),
            "two": new_classifier().set_params(C=C2).fit(plain.transform(X_train)[back], soon[back]), "factors": factors, "C": (C1, C2), "score": score,
            "loss 1": {str(C): binary_loss(back, first[C]) for C in PENALTIES}, "loss 2": {str(C): binary_loss(soon[back], second[C][back]) for C in PENALTIES}}


def predict(model, X):
    p = combine(chance(model["one"], model["logs"].transform(X)), chance(model["two"], model["plain"].transform(X)))
    return choose(p, model["factors"]), p


def explain(folds):
    out = {}
    for f in folds:
        m, X, V, y = f.model, f.X_train, f.X_valid, f.y_valid.to_numpy()
        back, soon, numbers = (f.y_train != "NO").to_numpy(), (f.y_train == "<30").to_numpy(), numbers_of(f.X_train)
        real, early = y != "NO", y == "<30"
        found = {"C": m["C"], "factors": m["factors"], "inner urgency": m["score"], "loss of question 1": m["loss 1"], "loss of question 2": m["loss 2"]}

        def whether(curved):
            c = prepare(X, curved).fit(X)
            return chance(LogisticRegression(C=m["C"][0], max_iter=3000).fit(c.transform(X), back), c.transform(V))

        def when(curved):
            c = prepare(X, curved).fit(X)
            return chance(LogisticRegression(C=m["C"][1], max_iter=3000).fit(c.transform(X)[back], soon[back]), c.transform(V))

        one = {"plain": whether([]), "logarithms": whether(numbers)}
        two = {"plain": when([]), "logarithms": when(numbers)}
        found["whether, when: scores"] = {}
        for a in one:
            for b in two:
                p = combine(one[a], two[b])
                s = all_scores(y, choose(p, m["factors"]), p)
                found["whether, when: scores"][f"{a}, {b}"] = {"urgency with this model's factors": s["urgency"], **{k: s[k] for k in s if k.startswith("ROC")}}
        found["ROC-AUC of when"] = {k: roc_auc_score(early[real], v[real]) for k, v in two.items()}
        found["ROC-AUC of whether"] = {k: roc_auc_score(real, v) for k, v in one.items()}
        found["ROC-AUC of when, logarithms except one plain number"] = {c: roc_auc_score(early[real], when([n for n in numbers if n != c])[real]) for c in numbers}
        found["ROC-AUC of whether, plain except one logarithm"] = {c: roc_auc_score(real, whether([c])) for c in numbers}
        # The shapes themselves: observed and expected chances by number of earlier inpatient visits.
        visits = np.minimum(V["number_inpatient"].to_numpy(), 8)
        found["by inpatient visits: rows, returns observed, expected plain, expected logarithms; early share observed, plain, logarithms"] = {}
        for low, high in ((0, 0), (1, 1), (2, 2), (3, 3), (4, 5), (6, 8)):
            r = (visits >= low) & (visits <= high)
            t = r & real
            found["by inpatient visits: rows, returns observed, expected plain, expected logarithms; early share observed, plain, logarithms"][f"{low} to {high}"] = [
                float(r.sum()), *[float(v[r].mean()) for v in (real, one["plain"], one["logarithms"])], *[float(v[t].mean()) for v in (early, two["plain"], two["logarithms"])]]
        # Added after the first run: a better chance of returning did not rank <30 better. The chance of <30 is returning x early, so it is compared with NO and >30 apart.
        few = V["number_inpatient"].to_numpy() <= 3
        found["score of <30 with plain when: against NO, against >30, against both up to 3 visits, against both over 3 visits"] = {}
        for a in one:
            q = one[a] * two["plain"]
            auc = lambda rows: roc_auc_score(early[rows], q[rows])
            found["score of <30 with plain when: against NO, against >30, against both up to 3 visits, against both over 3 visits"][a] = [
                auc(early | ~real), auc(real), auc(few), auc(~few)]
        out[f"fold {f.number}"] = found
    return out
