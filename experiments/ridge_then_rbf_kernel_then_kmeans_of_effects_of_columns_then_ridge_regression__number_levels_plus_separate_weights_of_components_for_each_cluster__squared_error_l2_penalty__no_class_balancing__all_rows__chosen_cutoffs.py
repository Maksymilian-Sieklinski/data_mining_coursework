"""k-means groups patients by what a trained RBF kernel says about them (the effect of every column beyond an additive model), not by their columns.
Every group gets its own level and its own weights of 60 principal components. Everything but the grouping is as in the compared experiment."""
import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits
from experiments.kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    CLUSTERS, FLOOR, PENALTIES, Parts, apply, aucs, brief, choose, choose_factors, kmeans, pairs, ridge, separate, targets)
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    OneDistance, kind_of, raw, train)
from explorations.combinations_a_kernel_learned__by_pca_of_the_effect_and_strength_of_each_column_in_two_halves_of_patients import PENALTY, SETTING, Opened

NAME = "ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """In `combinations_a_kernel_learned__by_pca_of_the_effect_and_strength_of_each_column_in_two_halves_of_patients` two kernels trained on different patients
agreed on ten times more variation of the effects than two kernels trained on simulated additive classes, so the effects beyond an additive model are real, and
5 themes held 56% of it. So groups made of them are not groups of noise, and the inventor's idea can get a fair test. This was more useful now than another table of
effects, because it changes only the groups of the earlier clustering experiment, and so tests our explanation of why clusters failed."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of NO is higher on every fold than with the same number of choices for groups of look-alike patients.
Why: (1) groups of look-alikes say what kind of patient someone is, which single columns already say; the effects hold only what single columns cannot say.
(2) But an effect is the strength of a column times how unusual the patient's own value is, so patients who need the same weights and have opposite values land in
different groups. So the groups should help mostly through their levels (they carry the kernel's prediction) and hardly through separate weights.
Wrong if: ROC-AUC of NO is equal or lower on any fold. Reason 1 is wrong if as many groups cut from the kernel's own score, or by destination, gain as much
on average, or if nothing is gained once the kernel's score is a column of the model. Reason 2 is wrong if the levels alone give less than half of the gain of levels and weights."""
COMPARE_TO = ["kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 3, 5, 6, 7, 8]
MEMORY_GB = 12
GPU = True
KEEP_MODELS = True

TABLES = ("effect", "strength")


def read_kernel(X, y, others):
    """Trains the kernel on X and returns, for each set of other patients, their two tables and the kernel's scores."""
    m = train(X, y, OneDistance, SETTING, PENALTY)
    o, out = Opened(m, X), []
    for R in others:
        Z = m["sim"].transform(R)["Z"]
        out.append({**{k: v.reshape(len(v), -1).cpu().numpy() for k, v in o.tables(Z).items()}, "score": raw(m, R).astype(np.float32)})
    o.forget()
    del o
    torch.cuda.empty_cache()
    return m, out


def unseen(X, y):
    """The tables of every training patient, from kernels that never saw this patient."""
    out = None
    for a, b in inner_splits(X, y, 3):
        found = read_kernel(X.iloc[a], y.iloc[a], [X.iloc[b]])[1][0]
        if out is None:
            out = {k: np.zeros((len(X), v.shape[1]), np.float32) for k, v in found.items()}
        for k, v in found.items():
            out[k][b] = v
    return out


def fit_groups(X_train, y_train, table):
    T, F = targets(y_train), unseen(X_train, y_train)
    held_out = {(k, q): np.zeros((len(T), 3)) for k in CLUSTERS for q in PENALTIES}
    for a, b in inner_splits(X_train, y_train, 3):
        parts = Parts(X_train.iloc[a], T[a])
        (M, _, S), (N, _, R) = parts.split(X_train.iloc[a]), parts.split(X_train.iloc[b])
        for k in CLUSTERS:
            c = kmeans(F[table][a], k)
            found = ridge(M, separate(S, c.labels_, c.n_clusters), T[a], PENALTIES)
            H = separate(R, c.predict(F[table][b]), c.n_clusters)
            for q in PENALTIES:
                held_out[k, q][b] = apply(found[q], N, H)
    tried = {}
    for s, p in held_out.items():
        factors, score = choose_factors(y_train, np.maximum(p, FLOOR))
        tried[s] = {"factors": factors, "urgency": score, **{f"ROC-AUC {c}": roc_auc_score(y_train == c, p[:, i]) for i, c in enumerate(CLASSES)}}
    k, q = best = max(tried, key=lambda s: tried[s]["urgency"])
    parts = Parts(X_train, T)
    M, _, S = parts.split(X_train)
    c = kmeans(F[table], k)
    return {"parts": parts, "clusters": c, "k": c.n_clusters, "penalty": q, "factors": tried[best]["factors"], "tried": tried, "table": table,
            "weights": ridge(M, separate(S, c.labels_, c.n_clusters), T, [q])[q], "unseen": F, "index": X_train.index, "data": (X_train, y_train), "new": {}}


def tables_for(model, X):
    """Training patients keep the tables of kernels that did not see them; for new patients the kernel is trained on all training patients."""
    if X.index.isin(model["index"]).all():
        at = model["index"].get_indexer(X.index)
        return {k: v[at] for k, v in model["unseen"].items()}
    key = (len(X), int(X.index[0]), int(X.index[-1]))
    if key not in model["new"]:
        model["new"][key] = read_kernel(*model["data"], [X])[1][0]
    return model["new"][key]


def outputs(model, X):
    M, _, S = model["parts"].split(X)
    return apply(model["weights"], M, separate(S, model["clusters"].predict(tables_for(model, X)[model["table"]]), model["k"]))


def fit(X_train, y_train):
    return fit_groups(X_train, y_train, "effect")


def predict(model, X):
    s = outputs(model, X)
    return choose(s, model["factors"]), s


def controls(folds, table):
    out = {}
    for f in folds:
        m, y, T, k, q = f.model, f.y_valid.to_numpy(), targets(f.y_train), f.model["k"], f.model["penalty"]
        F, G = m["unseen"], tables_for(m, f.X_valid)
        (M, U, S), (N, V, R) = m["parts"].split(f.X_train), m["parts"].split(f.X_valid)
        spread = F["score"].std(0)
        Ms, Ns = np.hstack([M, F["score"] / spread]), np.hstack([N, G["score"] / spread])      # the additive model that also knows the kernel's score
        none, none_valid = np.zeros((len(M), 0), np.float32), np.zeros((len(N), 0), np.float32)
        plain, plain_s = (aucs(y, apply(ridge(A, none, T, [300.0])[300.0], B)) for A, B in ((M, N), (Ms, Ns)))
        size = np.bincount(m["clusters"].labels_, minlength=k) / len(M)
        found = {"chosen k": k, "chosen penalty": q, "chosen factors": m["factors"],
                 "inner: urgency, ROC-AUC NO, >30, <30, best penalty by k": {str(e): max((t["urgency"], t["ROC-AUC NO"], t["ROC-AUC >30"], t["ROC-AUC <30"], p) for (d, p), t in m["tried"].items() if d == e) for e in CLUSTERS},
                 "training": brief(f.y_train, outputs(m, f.X_train), m["factors"]), "pairs": pairs(y, f.class_scores),
                 "largest and smallest group": [size.max(), size.min()], "additive": plain, "additive with the kernel's score": plain_s,
                 "kernel alone": aucs(y, G["score"])}
        kinds, kinds_valid = kind_of(f.X_train), kind_of(f.X_valid)
        rng, gains = np.random.default_rng(SEED), {}

        def test(name, g, h, n, penalties, with_score=True, levels=True):
            r = {}
            for base, A, B, p in (("over the additive model", M, N, plain), ("over the additive model with the kernel's score", Ms, Ns, plain_s)):
                if base.endswith("score") and not with_score:
                    continue
                weights = ridge(A, separate(S, g, n), T, penalties)
                for z, w in weights.items():
                    a = aucs(y, apply(w, B, separate(R, h, n)))
                    r[f"{base}: levels and weights, penalty {z:.0f}"] = [a[c] - p[c] for c in CLASSES]
                if levels:
                    a = aucs(y, apply(ridge(A, separate(S, g, n, False), T, [300.0])[300.0], B, separate(R, h, n, False)))
                    r[f"{base}: levels only"] = [a[c] - p[c] for c in CLASSES]
            gains[name] = r

        for n in sorted({k, 20}):
            penalties = sorted({q, 3000.0})
            for name, A, B in (("effects", F["effect"], G["effect"]), ("strengths", F["strength"], G["strength"]), ("look-alikes", U, V),
                               ("the kernel's score", F["score"] / spread, G["score"] / spread)):
                c = kmeans(A, n)
                test(f"{c.n_clusters} groups by {name}", c.labels_, c.predict(B), c.n_clusters, penalties)
                if n == k and name == {"effect": "effects", "strength": "strengths"}[table]:
                    g, h = c.labels_, c.predict(B)
                    test(f"{n} groups by {name}, handed to the wrong patients", rng.permutation(g), rng.permutation(h), n, [q], False, False)
                    for seed in (1, 2, 3):
                        d = kmeans(A, n, seed)
                        test(f"{n} groups by {name}, other start {seed}", d.labels_, d.predict(B), n, [q], False, False)
                        gains[f"{n} groups by {name}, other start {seed}"]["same groups as the first start (1 same, 0 chance)"] = adjusted_rand_score(g, d.labels_)
                    found["groups against other groups (1 same, 0 chance)"] = {
                        "destination": adjusted_rand_score(g, kinds), "look-alikes": adjusted_rand_score(g, kmeans(U, n).labels_),
                        "the kernel's score": adjusted_rand_score(g, kmeans(F["score"] / spread, n).labels_)}
        test("6 groups by kind of destination", kinds, kinds_valid, 6, sorted({q, 3000.0}))
        found["gain in ROC-AUC (NO, >30, <30)"] = gains
        out[f"fold {f.number}"] = found
    return out


def explain(folds):
    return controls(folds, "effect")
