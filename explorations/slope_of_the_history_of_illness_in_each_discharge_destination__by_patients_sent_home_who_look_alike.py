"""A history of illness counts at home and hardly after a facility. Is it the place, or the kind of patient who is sent there?"""
import numpy as np
from sklearn.linear_model import LogisticRegression

from common.folds import outer_folds
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import make_columns
from experiments.logistic_regression_for_dying_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chance_of_dying_with_a_weight_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import dying
from explorations.surprise_of_the_discharge_destination__by_outcome_and_what_it_adds_to_a_finished_model import KINDS, destination_of, log_chances

NAME = "slope_of_the_history_of_illness_in_each_discharge_destination__by_patients_sent_home_who_look_alike"
MOTIVATED_BY = """logistic_regression_then_pca_of_its_corrections__all_columns_one_hot_and_scaled_plus_corrections_for_each_discharge_destination_compressed_to_3_components__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs:
one theme holds about 80% of what the corrections gain, and it is made of earlier visits, number of diagnoses and age: they count for more at home and less after a
facility. Before a model is built on this, it must be clear whether the place matters or only the kind of patient sent there, because then a curve or a product with the patient's
own columns would do the same without the destination."""
MODE = "FOCUS"
QUESTION = """(1) How steeply does the chance of returning, and of returning early, rise with the history of illness in each destination? (2) Do patients sent home who look like those
sent to a facility already show the flat slope? Then it is the patient, not the place. (3) Is the slope flat only because it flattens in the most ill patients everywhere? (4) Is it flattest among
patients who resemble those who died, as it would be if many of them died before they could return?"""
MEMORY_GB = 5

PLACES = ["home", "home with care", "nursing facility", "rehabilitation", "other hospital"]


def slope(s, u, w=None):
    """Change in the log-odds of u for one step of s."""
    if min(u.sum(), (~u).sum()) < 15:
        return None
    return float(LogisticRegression(C=1e6, max_iter=3000).fit(s.reshape(len(s), -1), u, sample_weight=w).coef_[0, 0])


def explore(X, y):
    t, d = y.to_numpy(), destination_of(X)
    keep = [c for c in X if c != "discharge_disposition_id"]
    age = X["age"].str.extract(r"(\d+)")[0].astype(float).to_numpy() / 10
    single = np.column_stack([np.log1p(X["number_inpatient"]), np.log1p(X["number_emergency"]), X["number_diagnoses"], age])
    out = {"per fold": []}
    for a, b in outer_folds(X, y):
        # The history of illness: the log-odds a model of other patients sent home gives. Every fold is a separate group of patients.
        home = a[d[a] == 0]
        columns = make_columns(X[keep])
        Z, V = columns.fit_transform(X[keep].iloc[home]), columns.transform(X[keep].iloc[b])
        whether = LogisticRegression(C=0.03, max_iter=3000).fit(Z, t[home] != "NO").decision_function(V)
        back = t[home] != "NO"
        when = LogisticRegression(C=0.01, max_iter=3000).fit(Z[back], t[home][back] == "<30").decision_function(V)
        L = log_chances(X.iloc[a], X.iloc[b], 0.3, keep)
        k, r, S = d[b], t[b], single[b]
        returned, early = r != "NO", r == "<30"
        cut, ill = np.quantile(whether, [1 / 3, 2 / 3]), np.quantile(dying(L)[:, 0], 0.5)
        found = {}
        for name in PLACES:
            i = KINDS.index(name)
            g, h = k == i, k == 0
            w = np.exp(np.minimum(L[h, i] - L[h, 0], 3))    # patients sent home, weighted to look like those sent to this place
            w = w / w.mean()
            f = found[name] = {"rows": int(g.sum()), "home, looking alike: rows that count": float(w.sum() ** 2 / (w ** 2).sum()),
                "average history here, at home, at home looking alike": [whether[g].mean(), whether[h].mean(), np.average(whether[h], weights=w)],
                "returned here, at home, at home looking alike": [returned[g].mean(), returned[h].mean(), np.average(returned[h], weights=w)],
                "<30 here, at home, at home looking alike": [early[g].mean(), early[h].mean(), np.average(early[h], weights=w)]}
            questions = {"returning": (whether, returned, np.ones(len(b), bool)), "<30 against NO": (whether, early, r != ">30"), ">30 against NO": (whether, r == ">30", r != "<30"),
                         "<30 against >30": (when, early, returned)}
            f["slope here, at home, at home looking alike"] = {q: [slope(s[g & u], v[g & u]), slope(s[h & u], v[h & u]), slope(s[h & u], v[h & u], w[u[h]])] for q, (s, v, u) in questions.items()}
            f["slope of returning by third of the history, here and at home"] = [[slope(whether[m & z], returned[m & z]) for m in (g, h)]
                for z in (whether < cut[0], (whether >= cut[0]) & (whether < cut[1]), whether >= cut[1])]
            f["slope of returning for a low and a high chance of dying, here and at home"] = [[slope(whether[m & z], returned[m & z]) for m in (g, h)] for z in (dying(L)[:, 0] < ill, dying(L)[:, 0] >= ill)]
            both = lambda m, v, w=None: LogisticRegression(C=1.0, max_iter=3000).fit((S[m] - S.mean(0)) / S.std(0), v[m], sample_weight=w).coef_[0]
            f["weights of inpatient visits, emergency visits, diagnoses, age for returning: here, at home, at home looking alike"] = [both(g, returned), both(h, returned), both(h, returned, w)]
            f["returned by fifth of the history, cuts of all patients, here and at home"] = [[float(returned[m & (q == j)].mean()) if (m & (q == j)).sum() >= 10 else None for m in (g, h)]
                for q in [np.searchsorted(np.quantile(whether, [0.2, 0.4, 0.6, 0.8]), whether)] for j in range(5)]
        out["per fold"].append(found)
    return out
