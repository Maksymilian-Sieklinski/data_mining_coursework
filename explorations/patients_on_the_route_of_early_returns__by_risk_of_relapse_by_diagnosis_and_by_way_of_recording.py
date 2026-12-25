"""Does the hidden route behave like planned care in patients the model never saw?"""
import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

from common.data import CLASSES
from common.folds import outer_folds
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import make_columns
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import kind_of
from experiments.logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import group_of_columns, one_start
from experiments.logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled_with_only_destination_in_route__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import everything_freed, joined, parts_of

NAME = "patients_on_the_route_of_early_returns__by_risk_of_relapse_by_diagnosis_and_by_way_of_recording"
MOTIVATED_BY = """logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs:
recording columns carry the route more than medical ones, which speaks against planned care, but the 1,000 patients with the highest chance are often stroke, hip and joint patients sent to rehabilitation, which speaks for it.
route_of_early_returns__by_what_it_adds_to_networks_naive_bayes_two_questions_and_their_join showed that the best model gains nothing, so what is left to learn is what the route means."""
MODE = "FOCUS"
QUESTION = """(A) If the route is planned, patients with a high chance of it must return early even when their risk of relapse is low. In thirds by both, does the route model describe the real shares of <30 better than no route and
than corrections by destination? (B) If it is planned care, medical columns must raise the real share of <30 by more than 2 standard errors both where the recording columns point to the route and where they do not. If the medical part
works only in one of them, or not at all, the route stands for a way of recording. (C) A route that is always early takes the same share from NO and from >30: both must shrink to 1 - a. If only one shrinks, the form is wrong."""
USES = ["logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 6
C_ROUTE, C_RETURN, C_EARLY = 0.1, 0.1, 0.03      # chosen on inner splits in all 5 folds of the experiment


def one_fold(X, code, train, held):
    columns = make_columns(X)
    Z, H = sp.csr_matrix(columns.fit_transform(X.iloc[train])), sp.csr_matrix(columns.transform(X.iloc[held]))
    names, F, t = columns.get_feature_names_out(), everything_freed(columns), code[train]
    m = one_start(Z, F, names, t, C_ROUTE, C_RETURN, C_EARLY)
    a, R, e = parts_of({"columns": columns, "pick": F, "route": m}, X.iloc[held])
    r = LogisticRegression(C=C_RETURN, max_iter=3000).fit(Z, t > 0).predict_proba(H)[:, 1]
    s = LogisticRegression(C=C_EARLY, max_iter=3000).fit(Z[t > 0], t[t > 0] == 2).predict_proba(H)[:, 1]
    w, group = F @ m["v"][:F.shape[1]], group_of_columns(names)
    return held, np.column_stack([a, R, e, r * s, H @ np.where(group == "medical", w, 0), H @ np.where(group == "recording", w, 0)]), bool(m["converged"])


def explore(X, y):
    code, kinds = np.array([CLASSES.index(v) for v in y]), kind_of(X)
    done = Parallel(n_jobs=2, backend="multiprocessing")(delayed(one_fold)(X, code, tr, te) for tr, te in outer_folds(X, y))
    T, fold = np.zeros((len(X), 6)), np.zeros(len(X), int)
    for k, (held, table, _) in enumerate(done):
        T[held], fold[held] = table, k
    a, R, e, plain, medical, recording = T.T
    p = joined(a, R, e)
    corrected = load(USES[0]).reindex(X.index)["score <30"].fillna(0).to_numpy(float)
    early, away = code == 2, np.isin(kinds, ["nursing facility", "rehabilitation", "other hospital"])
    models = {"route": p[:, 2], "no route": plain, "corrections by destination": corrected}
    out = {"converged": [d[2] for d in done], "patients sent to a nursing facility, rehabilitation or another hospital": int(away.sum())}

    def cell(u):
        n, share = int(u.sum()), float(early[u].mean())
        return {"rows": n, "real <30": share, "standard error": float(np.sqrt(share * (1 - share) / n)), **{f"expected <30, {k}": float(q[u].mean()) for k, q in models.items()}, "average a": float(a[u].mean()),
                "average R": float(R[u].mean()), "real >30": float((code[u] == 1).mean()), "real NO": float((code[u] == 0).mean())}

    def halves(v, rows, parts):
        """Rank among the given rows inside each fold, cut into equal parts."""
        g = np.full(len(v), -1)
        for k in np.unique(fold):
            i = np.flatnonzero(rows & (fold == k))
            g[i[np.argsort(v[i], kind="stable")]] = np.arange(len(i)) * parts // len(i)
        return g

    # (A)
    ga, gr = halves(a, away, 3), halves(R, away, 3)
    out["A: thirds by chance of the route, then by risk of relapse (0 = low)"] = {f"route {i}, relapse {j}": cell((ga == i) & (gr == j)) for i in range(3) for j in range(3) if ((ga == i) & (gr == j)).sum() > 5}
    miss = {k: 0.0 for k in models}
    for i in range(3):
        for j in range(3):
            u = (ga == i) & (gr == j)
            if u.sum() > 5:
                for k, q in models.items():
                    miss[k] += float((early[u].sum() - q[u].sum()) ** 2 / (q[u] * (1 - q[u])).sum())
    out["A: squared error of the 9 cells in units of chance (about 9 if a model is right)"] = miss

    # (B) halves are taken inside each destination, so the destination itself plays no part.
    out["B: medical columns x recording columns (route part, halves inside each destination)"] = {}
    for title, rows in {"all three": away, **{k: kinds == k for k in ("nursing facility", "rehabilitation", "other hospital")}}.items():
        gm, gc = np.full(len(X), -1), np.full(len(X), -1)
        for k in np.unique(kinds[rows]):
            use = rows & (kinds == k)
            gm[use], gc[use] = halves(medical, use, 2)[use], halves(recording, use, 2)[use]
        cells = {(i, j): cell(rows & (gm == i) & (gc == j)) for i in (0, 1) for j in (0, 1) if (rows & (gm == i) & (gc == j)).sum() > 5}
        found = {f"medical {'high' if i else 'low'}, recording {'high' if j else 'low'}": c for (i, j), c in cells.items()}
        if len(cells) == 4:
            for what, pair in {"medical, where recording is low": ((1, 0), (0, 0)), "medical, where recording is high": ((1, 1), (0, 1)), "recording, where medical is low": ((0, 1), (0, 0)), "recording, where medical is high": ((1, 1), (1, 0))}.items():
                c, d = cells[pair[0]], cells[pair[1]]
                found["rise of real <30 from " + what + ": rise, standard error, expected with route, without route"] = [c["real <30"] - d["real <30"], float(np.hypot(c["standard error"], d["standard error"])),
                    c["expected <30, route"] - d["expected <30, route"], c["expected <30, no route"] - d["expected <30, no route"]]
        out["B: medical columns x recording columns (route part, halves inside each destination)"][title] = found

    # (C)
    out["C: by chance of the route: rows, 1 - a, real NO / relapse part of NO, real >30 / relapse part of >30, standard errors"] = {}
    for lo, hi in ((0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 1.01)):
        u = (a >= lo) & (a < hi)
        if u.sum() > 5:
            no, late = (1 - R)[u].sum(), (R * (1 - e))[u].sum()
            n0, n1 = (code[u] == 0).sum(), (code[u] == 1).sum()
            spread = lambda k: float(np.sqrt(k * (1 - k / u.sum())))
            out["C: by chance of the route: rows, 1 - a, real NO / relapse part of NO, real >30 / relapse part of >30, standard errors"][f"{lo} to {hi}"] = [int(u.sum()), float(1 - a[u].mean()), float(n0 / no), float(n1 / late), spread(n0) / no, spread(n1) / late]

    # Named examples: first diagnoses that raise the route, by whether the payer is recorded.
    unpaid, first = (X["payer_code"] == "?").to_numpy(), X["diag_1"].astype(str).to_numpy()
    groups = {"stroke (433, 434, 436)": np.isin(first, ["433", "434", "436"]), "hip or knee: fracture or joint disease (715, 820)": np.isin(first, ["715", "820"]), "rehabilitation (V57)": first == "V57",
              "heart attack (410)": first == "410", "heart failure (428)": first == "428"}
    out["named first diagnoses, patients sent to the three destinations: with payer recorded, without"] = {g: [cell(away & u & v) if (away & u & v).sum() > 5 else None for v in (~unpaid, unpaid)] for g, u in groups.items()}
    out["named first diagnoses, patients sent home"] = {g: cell((kinds == "home") & u) for g, u in groups.items() if ((kinds == "home") & u).sum() > 5}
    return out
