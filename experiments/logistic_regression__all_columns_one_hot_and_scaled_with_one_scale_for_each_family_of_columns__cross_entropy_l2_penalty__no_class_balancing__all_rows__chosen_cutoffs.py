"""Rare facts such as 'died' are small columns, so one common penalty holds them back. Each family of columns gets its own scale."""
import numpy as np
from scipy.sparse import csr_matrix, diags
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from common.scores import all_scores
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    PENALTIES, choose, choose_factors, cross_entropy, in_order, make_columns)

NAME = "logistic_regression__all_columns_one_hot_and_scaled_with_one_scale_for_each_family_of_columns__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
REFERENCE = "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """what_the_shared_preprocessing_loses__by_value_errors_contradictions_and_what_repairs_add_to_two_models: apart from extreme visit counts, the clearest fault of the plain model is the discharge
destination. It expects 7 of 100 patients who died to return, although none can, and 12 of 100 too many in hospice. The value is not lost: its 0/1 column is there. It has a small variance, so the common penalty
holds its weight back. The visit counts were the alternative, but logarithms and ranges have already been tried for them (urgency +0.001)."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than with one common scale, by 0.0005 to 0.004; urgency differs by less than 0.003.
Why: numbers are scaled to variance 1, but a 0/1 column of a rare value keeps a variance near 0, so one common penalty holds back the large effects of a few rare destinations as much as the small noisy
effects of hundreds of diagnosis codes. A larger scale for destinations frees the first without freeing the second.
Wrong if: ROC-AUC of <30 is not higher on some fold. The reason is wrong if destinations do not get a larger scale than diagnoses on every fold, if putting the destinations back to the common scale
loses less than half of the gain in log loss, or if the patients who died are still expected to return in more than 3 of 100 cases."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4

ADMINISTRATIVE = ["payer_code", "medical_specialty", "admission_type_id", "admission_source_id", "weight"]
ORDER = ["destination", "diagnoses", "administrative", "treatment and tests", "person", "numbers"]
STEP = [1 / 3, 3.0]       # each family is tried smaller and larger until neither helps
START = 0.03              # penalty (C) while the scales are chosen


def family(column):
    if column == "discharge_disposition_id":
        return "destination"
    if column.startswith("diag_"):
        return "diagnoses"
    if column in ADMINISTRATIVE:
        return "administrative"
    return "person" if column in ("race", "gender", "age") else "treatment and tests"


def families_of(columns):
    numbers, texts = columns.transformers_[0][2], columns.transformers_[1][2]
    out = ["numbers"] * len(numbers)
    for name in columns.transformers_[1][1].get_feature_names_out():
        out.append(family(max((t for t in texts if name.startswith(t + "_")), key=len)))
    return np.array(out)


def scaled(Z, families, scales):
    return csr_matrix(Z) @ diags([scales[f] for f in families])


def new_classifier(C):
    return LogisticRegression(C=C, max_iter=3000)


def held_out(parts, y, scales, C):
    p = np.zeros((len(y), 3))
    for Z, H, families, train, held in parts:
        p[held] = in_order(new_classifier(C).fit(scaled(Z, families, scales), y.iloc[train]), scaled(H, families, scales))
    return p


def fit(X_train, y_train):
    parts = []
    for train, held in inner_splits(X_train, y_train, 3):
        columns = make_columns(X_train)
        Z = columns.fit_transform(X_train.iloc[train])
        parts.append((Z, columns.transform(X_train.iloc[held]), families_of(columns), train, held))
    loss = lambda s, C=START: cross_entropy(y_train, held_out(parts, y_train, s, C))
    scales = {f: 1.0 for f in ORDER}
    best, path = loss(scales), []
    path.append(["all 1", best])
    for _ in range(2):
        before = best
        for f in ORDER:
            for step in STEP:
                while 1 / 30 < scales[f] * step < 30:
                    tried = {**scales, f: scales[f] * step}
                    score = loss(tried)
                    path.append([f, tried[f], score])
                    if score >= best - 1e-6:
                        break
                    best, scales = score, tried
        if best >= before - 1e-6:
            break
    tried = {}
    for C in PENALTIES[2:8]:
        p = held_out(parts, y_train, scales, C)
        factors, urgency = choose_factors(y_train, p)
        tried[C] = {"factors": factors, "urgency": urgency, "log loss": cross_entropy(y_train, p)}
    C = max(tried, key=lambda c: tried[c]["urgency"])
    columns = make_columns(X_train)
    Z = columns.fit_transform(X_train)
    families = families_of(columns)
    return {"columns": columns, "families": families, "scales": scales, "C": C, "factors": tried[C]["factors"], "tried": tried, "path": path,
            "classifier": new_classifier(C).fit(scaled(Z, families, scales), y_train)}


def predict(model, X):
    p = in_order(model["classifier"], scaled(model["columns"].transform(X), model["families"], model["scales"]))
    return choose(p, model["factors"]), p


def explain(folds):
    out = {}
    for f in folds:
        m, y = f.model, f.y_valid.to_numpy()
        Z, V = m["columns"].transform(f.X_train), m["columns"].transform(f.X_valid)
        place = f.X_valid["discharge_disposition_id"]
        groups = {"died": place.isin(["11", "19", "20", "21"]).to_numpy(), "hospice": place.isin(["13", "14"]).to_numpy(),
                  "rehabilitation": (place == "22").to_numpy(), "home": (place == "1").to_numpy()}

        def look(scales, C):
            c = new_classifier(C).fit(scaled(Z, m["families"], scales), f.y_train)
            p, q = in_order(c, scaled(V, m["families"], scales)), in_order(c, scaled(Z, m["families"], scales))
            s = all_scores(y, choose(p, m["factors"]), p)
            back = y != "NO"
            return {"log loss": cross_entropy(y, p), "log loss in training": cross_entropy(f.y_train, q), "urgency with this model's factors": s["urgency"],
                    **{k: s[k] for k in s if k.startswith("ROC")}, "<30 against >30": roc_auc_score(y[back] == "<30", np.log(p[back, 2] / p[back, 1])),
                    "expected and observed returns per 100": {g: [100 * float((1 - p[r, 0]).mean()), 100 * float(back[r].mean())] for g, r in groups.items() if r.any()}}

        ones = {g: 1.0 for g in ORDER}
        found = {"scales": m["scales"], "C": m["C"], "factors": m["factors"], "path": m["path"], "tried": {str(c): t for c, t in m["tried"].items()}}
        found["this model"] = look(m["scales"], m["C"])
        found["one common scale, by C"] = {str(C): look(ones, C) for C in (0.01, 0.03, 0.1, 0.3)}
        found["one family back to scale 1"] = {g: look({**m["scales"], g: 1.0}, m["C"]) for g in ORDER if m["scales"][g] != 1}
        found["only the destination has its scale"] = look({**ones, "destination": m["scales"]["destination"]}, START)
        # The usual alternative: every 0/1 column gets variance 1 like the numbers, at penalties suited to it.
        deviation = np.sqrt(np.maximum(np.asarray(csr_matrix(Z).multiply(csr_matrix(Z)).mean(axis=0)).ravel() - np.asarray(csr_matrix(Z).mean(axis=0)).ravel() ** 2, 1e-8))
        unit, held = csr_matrix(Z) @ diags(1 / deviation), csr_matrix(V) @ diags(1 / deviation)
        found["every column with variance 1, by C"] = {}
        for C in (0.0001, 0.0003, 0.001, 0.003):
            p = in_order(new_classifier(C).fit(unit, f.y_train), held)
            found["every column with variance 1, by C"][str(C)] = {"log loss": cross_entropy(y, p), "ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2]),
                                                                  "expected returns per 100 who died": 100 * float((1 - p[groups["died"], 0]).mean())}
        out[f"fold {f.number}"] = found
    return out
