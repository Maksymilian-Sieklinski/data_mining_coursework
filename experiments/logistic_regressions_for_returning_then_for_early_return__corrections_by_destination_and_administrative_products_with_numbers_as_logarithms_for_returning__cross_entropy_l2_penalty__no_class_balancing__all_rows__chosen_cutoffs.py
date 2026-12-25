"""The two questions model of the best joined model, with one repair: the question whether a patient returns gets the numbers as logarithms."""
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

import experiments.logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as usual
from common.folds import inner_splits

NAME = "logistic_regressions_for_returning_then_for_early_return__corrections_by_destination_and_administrative_products_with_numbers_as_logarithms_for_returning__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_numbers_as_logarithms_for_returning_and_as_they_are_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs:
logarithms for whether and plain numbers for when raise ROC-AUC of NO by 0.0022 and urgency by 0.001, both on every fold. That was a purely additive model. The question of this direction is whether a repair survives in a model that already finds
combinations and in the join. The two questions model is a part of the best join and still gets plain numbers for both questions, so it is the place where the repair could matter most. Networks can bend a straight line by themselves."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of NO is higher on every fold than with plain numbers for both questions, by 0.001 to 0.003.
Why: corrections by destination give each destination its own slope for the visit counts, but every slope is still a straight line, so the flattening after the first visits stays unseen.
Wrong if: ROC-AUC of NO is not higher on some fold. The reason is wrong if, over the groups of earlier inpatient visits, the compared model's error in the expected returns is already under half of that of the
plain two questions model without corrections, or if the repair does not halve the error of the compared model."""
COMPARE_TO = ["logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_numbers_as_logarithms_for_returning_and_as_they_are_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
USES = ["logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 5
KEEP_MODELS = True

before, make_columns, kind_of = usual.before, usual.make_columns, usual.kind_of
chance, combine, binary_loss = usual.chance, usual.combine, usual.binary_loss


# To keep the run short, the search for whether covers only what the compared model chose in its 5 folds, and no corrections at all.
WHETHER = [("none", 0.0), ("everything", 0.1), ("everything", 0.3)]


def logarithms(X):
    return X.assign(**{c: np.log1p(X[c].astype(float)) for c in X if X[c].dtype != object})


def fit(X_train, y_train):
    plain = usual.fit(X_train, y_train)    # the compared model; its answer to "when" is kept as it is
    L, y, kinds = logarithms(X_train), y_train.to_numpy(), kind_of(X_train)
    back, soon, at, o = y != "NO", y == "<30", usual.transferred(kinds), plain["base"]["best"]["when"]
    first, second = {}, np.zeros(len(y))
    for train, held in inner_splits(X_train, y_train, 3):
        # Whether: corrections and C are chosen again for the logarithms.
        columns = make_columns(L)
        Z, H = sp.csr_matrix(columns.fit_transform(L.iloc[train])), sp.csr_matrix(columns.transform(L.iloc[held]))
        for option in WHETHER:
            A, B = before.add(columns, Z, kinds[train], option), before.add(columns, H, kinds[held], option)
            m = LogisticRegression(max_iter=3000, warm_start=True)
            for C in before.PENALTIES["whether"]:
                first.setdefault((*option, C), np.zeros(len(y)))[held] = chance(m.set_params(C=C).fit(A, back[train]), B)
        # When: held-out answers of the compared model with its own choices, only needed for the class factors.
        columns = make_columns(X_train)
        Z, H = sp.csr_matrix(columns.fit_transform(X_train.iloc[train])), sp.csr_matrix(columns.transform(X_train.iloc[held]))
        some = usual.pairs_of(columns, Z, back[train] & at[train])
        A, B = (usual.with_products(before.add(columns, M, kinds[i], o[:2]), columns, M, some, at[i], plain["freedom"]) for M, i in ((Z, train), (H, held)))
        second[held] = chance(LogisticRegression(C=plain["C"], max_iter=3000).fit(A[back[train]], soon[train][back[train]]), B)
    loss = {k: binary_loss(back, p) for k, p in first.items()}
    best = min(loss, key=loss.get)
    factors, score = usual.choose_factors(y, combine(first[best], second))
    columns = make_columns(L)
    Z = sp.csr_matrix(columns.fit_transform(L))
    return {"plain": plain, "columns": columns, "best": best, "loss": loss, "factors": factors, "inner urgency": score,
            "whether": before.train_one(columns, Z, kinds, back, best[:2], best[2])}


def predict(model, X):
    L, p = logarithms(X), usual.probabilities(model["plain"], X)
    returns = chance(model["whether"], before.add(model["columns"], sp.csr_matrix(model["columns"].transform(L)), kind_of(X), model["best"][:2]))
    p = combine(returns, p[:, 2] / (p[:, 1] + p[:, 2]))
    return usual.choose(p, model["factors"]), p


def explain(folds):
    from sklearn.metrics import roc_auc_score
    from common.data import CLASSES
    from common.predictions import load
    from common.scores import all_scores
    read = lambda name: load(name)[[f"score {c}" for c in CLASSES]]
    saved, out = {"compared model": read(COMPARE_TO[0]), "logarithms without corrections": read(COMPARE_TO[1]), "plain without corrections": read(USES[0])}, {}
    for f in folds:
        m, y = f.model, f.y_valid.to_numpy()
        p = {**{k: v.reindex(f.X_valid.index).to_numpy(float) for k, v in saved.items()}, "this model": f.class_scores}
        visits, back = np.minimum(f.X_valid["number_inpatient"].to_numpy(), 6), y != "NO"
        found = {"whether: corrected columns, freedom, C": list(map(str, m["best"])), "whether in the compared model": list(map(str, m["plain"]["base"]["best"]["whether"])),
                 "when, C and freedom of products": [str(m["plain"]["base"]["best"]["when"]), m["plain"]["C"], m["plain"]["freedom"]],
                 "factors": m["factors"], "inner urgency": m["inner urgency"], "inner loss of whether": {str(k): v for k, v in m["loss"].items()}}
        groups = [(v,) for v in range(4)] + [(4, 5), (6,)]
        table = {k: [float((1 - q[:, 0])[np.isin(visits, g)].mean() - back[np.isin(visits, g)].mean()) for g in groups] for k, q in p.items()}
        size = np.array([np.isin(visits, g).sum() for g in groups]) / len(y)
        found["expected minus observed share of returns by inpatient visits 0, 1, 2, 3, 4 to 5, 6 or more"] = table
        found["average size of that error over the patients"] = {k: float(np.abs(v) @ size) for k, v in table.items()}
        found["log loss of whether"] = {k: binary_loss(back, 1 - q[:, 0]) for k, q in p.items()}
        found["ROC-AUC NO, inside home and elsewhere"] = {k: [roc_auc_score(~back[r], q[r, 0]) for r in (kind_of(f.X_valid) == "home", kind_of(f.X_valid) != "home")] for k, q in p.items()}
        s = all_scores(y, usual.choose(p["compared model"], m["factors"]), p["compared model"])
        found["urgency of the compared model with this model's factors"] = s["urgency"]
        out[f"fold {f.number}"] = found
    return out
