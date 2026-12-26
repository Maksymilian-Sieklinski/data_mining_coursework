"""Are there really groups of patients for whom the same columns matter, or does k-means only cut a gradual change into pieces? What are the groups like?"""
import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from common.data import CLASSES, patients_of
from common.folds import SEED, assign_folds
from experiments.kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Parts, kmeans, targets
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import KINDS, OneDistance, kind_of, train
from explorations.combinations_a_kernel_learned__by_pca_of_the_effect_and_strength_of_each_column_in_two_halves_of_patients import PENALTY, SETTING, Opened

NAME = "groups_of_patients_a_kernel_treats_alike__by_whether_kmeans_finds_real_groups_or_cuts_a_gradual_change"
MOTIVATED_BY = """Weights that follow the themes of strengths gradually beat groups made of the same themes on all folds. That fits a gradual change, but it does not show that groups do not
exist: k-means could also have found the wrong ones. This was more useful than one more model with groups, because if no groups exist, no better way of finding them can help."""
MODE = "FOCUS"
QUESTION = """Do patients form separate groups by what matters for them? Fixed before running: groups count as real if (1) k-means removes clearly more variation (at least 0.05 more of the total) than on
artificial patients drawn from one normal distribution with the same averages, spreads and correlations, for some number of groups from 2 to 20, and (2) kernels trained on two separate halves of the
patients put the same new patients into the same groups (adjusted Rand index of at least 0.5). And in plain words: which patients are in the groups, and what matters for them?"""
MEMORY_GB = 8
GPU = True
K = [2, 3, 5, 10, 20]


def left(A, k):
    m = kmeans(A, k)
    return m, m.inertia_ / ((A - A.mean(0)) ** 2).sum()


def explore(X, y):
    y = np.asarray(y)
    part = assign_folds(patients_of(X), y, 5, SEED + 2)
    new, tables, usual = part == 4, {}, {}
    for h, folds in (("A", [0, 1]), ("B", [2, 3])):
        rows = np.isin(part, folds)
        m = train(X[rows], y[rows], OneDistance, SETTING, PENALTY)
        o = Opened(m, X[rows])
        found = o.tables(m["sim"].transform(X[new])["Z"])
        tables[h] = {k: v.reshape(len(v), -1).cpu().numpy() for k, v in found.items()}
        names, usual[h] = o.names, o.usual.cpu().numpy()
        o.forget()
        del o, m
        torch.cuda.empty_cache()
    C, z = X[new], y[new]
    parts = Parts(X[part != 4], targets(y[part != 4]))
    U = parts.split(C)[1]
    rng, out = np.random.default_rng(SEED), {"new patients": len(C)}
    n = len(C)
    half = rng.permutation(n)[:n // 2]
    other = np.setdiff1d(np.arange(n), half)
    for name in ("strength", "effect", "look-alikes"):
        A, B = (U, U) if name == "look-alikes" else (tables["A"][name], tables["B"][name])
        A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
        r = {}
        L = np.linalg.eigh(np.cov(A.T))
        root = L[1] * np.sqrt(np.clip(L[0], 0, None))
        flat = [A.mean(0) + rng.normal(size=A.shape) @ root.T for _ in range(3)]
        # Second artificial set: the same themes with their real shapes, but independent of each other (long tails without groups).
        P = (A - A.mean(0)) @ L[1]
        apart = [np.column_stack([rng.permutation(P[:, i]) for i in range(P.shape[1])]) for _ in range(3)]
        for k in K:
            ma, real = left(A, k)
            mb, _ = left(B, k)
            e = {"variation left inside the groups": real,
                 "one normal distribution": float(np.mean([left(q, k)[1] for q in flat])), "independent themes with their real shapes": float(np.mean([left(q, k)[1] for q in apart])),
                 "same groups with another start": adjusted_rand_score(ma.labels_, kmeans(A, k, 1).labels_),
                 "sizes": np.sort(np.bincount(ma.labels_) / n)[::-1]}
            if name == "look-alikes":
                e["same groups from two halves of patients"] = adjusted_rand_score(kmeans(A[half], k).predict(A), kmeans(A[other], k).predict(A))
            else:
                e["same groups from two kernels"] = adjusted_rand_score(ma.labels_, mb.labels_)
                e["same groups from two halves of patients, one kernel"] = adjusted_rand_score(kmeans(A[half], k).predict(A), kmeans(A[other], k).predict(A))
            r[f"{k} groups"] = e
        # How gradual is the main theme? Two groups would leave a gap: fewer patients in the middle than on both sides.
        s = P[:, -1] / P[:, -1].std()
        r["patients per tenth of the range of the first theme (1st to 99th percentile)"] = np.histogram(s, np.linspace(*np.quantile(s, [0.01, 0.99]), 11))[0]
        out[name] = r
    # Plain description of 5 groups by strengths, averaged over both kernels.
    S = (tables["A"]["strength"] + tables["B"]["strength"]) / 2
    base = (usual["A"] + usual["B"]) / 2
    g = kmeans(S, 5).labels_
    kinds = np.array(list(KINDS))[kind_of(C)]
    describe = {}
    for j in np.argsort(-np.bincount(g)):
        w = g == j
        change = S[w].mean(0).reshape(len(names), 3)
        size = np.abs(change).max(1)
        describe[f"group {j}"] = {
            "patients": float(w.mean()), "class shares": [float((z[w] == c).mean()) for c in CLASSES],
            "mean of numbers": {c: float(C.loc[w, c].astype(float).mean()) for c in ("number_inpatient", "number_emergency", "number_outpatient", "number_diagnoses", "num_medications", "time_in_hospital")},
            "over 70 years": float(C["age"][w].isin(["[70-80)", "[80-90)", "[90-100)"]).mean()),
            "destination": {d: float((kinds[w] == d).mean()) for d in KINDS}, "admission type empty or unknown": float(C["admission_type_id"][w].isin(["5", "6", "8"]).mean()),
            "columns whose strength differs most: strength divided by the usual one for NO, >30, <30": {names[i]: 1 + change[i] / np.maximum(base[i], 1e-6) for i in np.argsort(-size)[:6]}}
    out["5 groups by strengths, described"] = describe
    out["all patients"] = {"class shares": [float((z == c).mean()) for c in CLASSES],
                           "mean of numbers": {c: float(C[c].astype(float).mean()) for c in ("number_inpatient", "number_emergency", "number_outpatient", "number_diagnoses", "num_medications", "time_in_hospital")},
                           "over 70 years": float(C["age"].isin(["[70-80)", "[80-90)", "[90-100)"]).mean()), "destination": {d: float((kinds == d).mean()) for d in KINDS}}
    out["what the 5 groups share with columns (normalised mutual information)"] = dict(sorted(((c, float(normalized_mutual_info_score(g, C[c].astype(str)))) for c in C), key=lambda t: -t[1])[:8])
    return out
