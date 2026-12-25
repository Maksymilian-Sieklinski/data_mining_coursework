"""Fitted combinations of values with the discharge destination, where a combination is divided by the root of the rows behind it, so that the penalty shrinks rare and common combinations alike."""
import numpy as np
import scipy.sparse as sp

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from common.scores import urgency_score
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as counted
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_plus_one_hot_combinations_of_values_with_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as onehot

NAME = "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_plus_one_hot_combinations_of_values_with_discharge_destination_divided_by_root_of_rows_behind_them__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """The experiment with the same combinations not divided: without combinations of under 100 rows, its gap to counted evidence falls from 0.0025 to 0.0008. And
evidence_of_pairs_with_discharge_destination__by_what_it_is_compared_with_and_by_counting_or_fitting: counting and fitting give the same evidence when each combination is shrunk only a little and one weight is
learned per pair. Joined with the other models, such evidence keeps 82% of the gain of counting for <30, and combinations fitted together at the usual penalty 32%. So the penalty seems to be put in the wrong place, and moving it is a direct test. Letting the weight of a pair differ inside nursing homes was the alternative, but it repairs one destination only."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same model with undivided combinations on every fold.
Why: a common L2 penalty shrinks a combination more the fewer rows it has, so it silences rare combinations, where much of the evidence for <30 lies. Naive Bayes shrinks all combinations of a pair by one
factor. Dividing each combination by the root of its rows (plus 30, the caution of the counted model over three classes) makes the penalty do nearly the same inside a jointly fitted model.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if, without the combinations of under 100 rows, dividing still gains more than half as much as with them."""
COMPARE_TO = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_plus_one_hot_combinations_of_values_with_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 4, 5]
MEMORY_GB = 6

PENALTIES = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3]     # from strong to weak
CAUTION, RARE = 30, 100


def sizes_of(A, caution=CAUTION, power=1.0):
    """One multiplier per combination. The average square over all entries is 1, so that penalties stay comparable. Power 0 gives the undivided model."""
    rows = np.asarray(A.sum(0)).ravel()
    s = (rows + caution) ** -power
    return np.sqrt(s * rows.sum() / (rows * s).sum())


def blocks(data, new, power=1.0):
    A, N = data["combinations"](data["codes"]), data["combinations"](new)
    size = sp.diags(sizes_of(A, power=power))
    return (A @ size).tocsr(), (N @ size).tocsr()


def path(data, A, N, single, penalties):
    v, out = onehot.start_of(None, data["w"], data["bias"], A.shape[1]), {}
    for r in penalties:
        v, success = onehot.train(data["E"].astype(float), A, data["k"], r, v)
        out[r] = (v, success, onehot.scores(single, N, v))
    return out


def evidence(data, new):
    return bayes.column_evidence(data["codes"], data["k"], data["encoder"].sizes, new)


def fit(X_train, y_train):
    names, y = np.array(CLASSES), y_train.to_numpy()
    urgency, unseen = dict.fromkeys(PENALTIES, 0.0), {r: np.zeros((len(y), 3)) for r in PENALTIES}
    splits = inner_splits(X_train, y_train, 3)
    for a, b in splits:
        data = onehot.ready(X_train.iloc[a], y_train.iloc[a])
        new, shares = data["encoder"](X_train.iloc[b]), np.bincount(data["k"], minlength=3) / len(a)
        for r, (_, _, p) in path(data, *blocks(data, new), evidence(data, new), PENALTIES).items():
            unseen[r][b] = p
            urgency[r] += urgency_score(y[b], names[(p / shares).argmax(1)]) / len(splits)
    best = max(PENALTIES, key=urgency.get)
    factors, inner = bayes.choose_factors(y_train, unseen[best])
    data = onehot.ready(X_train, y_train)
    A = data["combinations"](data["codes"])
    size = sizes_of(A)
    v, success = onehot.train(data["E"].astype(float), (A @ sp.diags(size)).tocsr(), data["k"], best, onehot.start_of(None, data["w"], data["bias"], A.shape[1]))
    return {"data": data, "size": size, "weights": v, "penalty": best, "converged": success, "factors": factors, "inner urgency": urgency,
            "inner ROC-AUC <30": {r: counted.ranking(y, p)["ROC-AUC <30"] for r, p in unseen.items()}}


def predict(model, X):
    data = model["data"]
    new = data["encoder"](X)
    p = onehot.scores(evidence(data, new), (data["combinations"](new) @ sp.diags(model["size"])).tocsr(), model["weights"])
    return np.array(CLASSES)[(p * model["factors"]).argmax(1)], p


def other_reasons(y, data, new, single, rows):
    """Added after the first run, in which dividing brought no clear gain. Criteria, written before the second run; the gap is counted evidence minus the best undivided model.
    Second reason: rare combinations help only in pairs that can be trusted, so dividing alone also frees the noise of the other pairs. Rejected unless dividing together with a strength by
        trust closes at least half of the gap, beats the same strengths dealt at random on every fold, and beats strength by trust without dividing (in the compared experiment).
    Third reason: only separate fitting makes light shrinking possible, because combinations fitted together share what they say. Rejected unless combinations fitted together under a weak
        penalty, then given one weight per pair, stay behind the separately fitted ones by at least half of the gap."""
    cells, k, groups, size, D = data["combinations"], data["k"], data["groups"], data["E"].shape[1], data["E"].astype(float)
    codes, found = data["codes"], {}
    data["screen"] = {onehot.CAUTION: (None, cells.pairs)}
    w, bias, _ = bayes.fit_weights(bayes.with_pairs(data, onehot.CAUTION), k, size, onehot.TRUST_PENALTY)
    found["counted, caution 10"] = counted.ranking(y, bayes.scores_of(bayes.with_pairs(data, onehot.CAUTION, new), w, bias).astype(float))
    trust = np.maximum(w[size:], 0)
    A, N = blocks(data, new)
    base = sizes_of(cells(codes))
    for label, strength in (("trust", trust), ("root of trust", np.sqrt(trust)), ("trust dealt at random", np.random.default_rng(SEED).permutation(trust))):
        s = strength[cells.owner]
        s = sp.diags(s * np.sqrt(rows.sum() / (rows * (s * base) ** 2).sum()))       # the average square over all entries stays 1
        found[f"divided, strength by {label}"] = {str(r): {**counted.ranking(y, p), "converged": ok} for r, (_, ok, p) in path(data, (A @ s).tocsr(), (N @ s).tocsr(), single, PENALTIES).items()}
    A, at, at_new = cells(codes), onehot.places(cells, codes), onehot.places(cells, new)
    apart = [onehot.without_group(data, g) for g in range(groups.max() + 1)]
    for r in (1e-3, 1e-4):
        unseen, ok = np.zeros((*at.shape, 3), dtype=np.float32), []
        for g, (own, start, b) in enumerate(apart):
            rest = groups != g
            v, success = onehot.train(own[rest], A[rest], k[rest], r, onehot.start_of(None, start, b, cells.width))
            unseen[~rest] = onehot.contributions(v[size + 2:].reshape(-1, 3), at[~rest])
            ok.append(success)
        v, success = onehot.train(D, A, k, r, onehot.start_of(None, data["w"], data["bias"], cells.width))
        e = np.concatenate([data["E"], unseen], axis=1)
        w, bias, _ = bayes.fit_weights(e, k, size, onehot.TRUST_PENALTY)
        p = bayes.scores_of(np.concatenate([single, onehot.contributions(v[size + 2:].reshape(-1, 3), at_new)], axis=1).astype(np.float32), w, bias)
        found[f"fitted together at penalty {r}, undivided, then one weight per pair"] = {**counted.ranking(y, p.astype(float)), "converged": all([*ok, success])}
    return found


def explain(folds):
    """All penalties are shown, and the best on validation rows is taken for every variant alike, so no variant gains from luck in choosing. These numbers explain; they are not results."""
    out, others = {}, [load(n)[[f"score {c}" for c in CLASSES]] for n in COMPARE_TO]
    for f in folds:
        m, y, data = f.model, f.y_valid.to_numpy(), f.model["data"]
        new, single = data["encoder"](f.X_valid), evidence(data, data["encoder"](f.X_valid))
        rows = np.asarray(data["combinations"](data["codes"]).sum(0)).ravel()
        found = {"chosen": {a: m[a] for a in ("penalty", "converged", "factors", "inner urgency", "inner ROC-AUC <30")}, "this model": counted.ranking(y, f.class_scores.astype(float)),
                 "undivided": counted.ranking(y, others[0].loc[f.X_valid.index].to_numpy(float)), "counted": counted.ranking(y, others[1].loc[f.X_valid.index].to_numpy(float))}
        # Divided fully, by half (fourth root) or not at all; with all combinations, without the rare ones, and with only them.
        for label, keep in (("all", rows > 0), ("without rare", rows >= RARE), ("only rare", rows < RARE)):
            for power in (0.0, 0.5, 1.0) if label == "all" else (0.0, 1.0):
                A, N = blocks(data, new, power)
                tried = path(data, A[:, keep], N[:, keep], single, PENALTIES if power else [3e-2, 1e-2, 3e-3, 1e-3])
                found[f"{label}, power {power}"] = {str(r): {**counted.ranking(y, p), "converged": ok} for r, (_, ok, p) in tried.items()}
        found["second and third reason"] = other_reasons(y, data, new, single, rows)
        # How far does the penalty let combinations of different size move? Average size of what a combination adds, by rows behind it.
        W = np.abs(m["weights"][data["E"].shape[1] + 2:].reshape(-1, 3)[:, 2]) * m["size"]
        found["average absolute addition for <30 by rows behind"] = {f"{a} to {b}": float(W[(rows >= a) & (rows < b)].mean()) for a, b in ((1, 10), (10, 100), (100, 1000), (1000, 10 ** 9)) if ((rows >= a) & (rows < b)).any()}
        out[f"fold {f.number}"] = found
    return out
