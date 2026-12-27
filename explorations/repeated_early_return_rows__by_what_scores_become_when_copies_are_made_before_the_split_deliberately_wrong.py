"""What do scores look like if the rare class is repeated BEFORE the split?

DELIBERATELY WRONG VALIDATION, allowed by the user on 27 December 2026 for this one exploration only. Every setup whose key starts
with "WRONG" breaks the rule that nothing reaches the training part from the scored part. No score in this file may ever be
compared with our models: the task is <30 against the rest, on a sample of patients, with fixed settings.
"""
import numpy as np
import torch
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.data import patients_of
from common.folds import SEED, assign_folds

NAME = "repeated_early_return_rows__by_what_scores_become_when_copies_are_made_before_the_split_deliberately_wrong"
MOTIVATED_BY = """papers/paper_ideas.md section 4: Albahli 2025 reports ROC-AUC 0.96 for a random forest and recall 0.99 for one nearest neighbour but ROC-AUC 0.60 for logistic regression, on scores that imply
half of the scored rows are <30. We reach about 0.69, and logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__balanced_class_weights__all_rows__chosen_cutoffs showed that
balancing does not improve ranking. A suspected cause is balancing before the split. Reproducing it on purpose says more than another model, because it can explain both the high scores and why only flexible models get them."""
MODE = "BROAD"
QUESTION = """Can repeating <30 rows before the split produce ROC-AUC near 0.95 from data where honest validation gives under 0.70, only for models that can memorise rows, and only through the copies?
Written before the first run. Task: <30 against the rest. 'Narrowest' is the RBF kernel with 0.03 times the median squared distance, 'widest' the one with 8 times.
1. Honest setups: ROC-AUC 0.60 to 0.68 for logistic regression and the widest kernel, below 0.62 for the narrowest. Repeating in the training part only changes the first two by less than 0.02.
2. Balancing the scored rows on their own, without a leak, moves ROC-AUC by less than 0.01 but lifts precision from below 0.25 to above 0.55.
3. Visits of one patient on both sides, without copies, add less than 0.02 ROC-AUC.
4. Copies before the split: narrowest kernel above 0.95 with recall above 0.95; logistic regression gains less than 0.05.
5. The order of the kernels turns round: the narrowest is the worst when honest and the best when wrong, on every fold.
6. If copies are the cause, the narrowest kernel scores above 0.95 on <30 rows that have a copy in training and below 0.65 on <30 rows whose copies were taken out of training at random.
7. With outcomes shuffled among rows, so that nothing can be learned, the wrong setup still gives the narrowest kernel above 0.90, and the honest setup gives about 0.50.
The explanation is wrong if rows without copies score nearly as high as rows with copies, or if shuffled outcomes bring the wrong setup back to about 0.50."""
LECTURES = [2, 3, 5, 6]
MEMORY_GB = 8
GPU = True

PATIENTS = 16_000
MAJORITY_PER_MINORITY = 5        # as in the paper: cut the majority to 5:1, then repeat the minority until equal
WIDTHS = [0.03, 0.125, 0.5, 2.0, 8.0]     # sigma^2 as a multiple of the median squared distance between training rows
PENALTY = 1.0                    # the same for every kernel, so that only the width changes
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LOGISTIC, LOOSE = "logistic regression", "logistic regression, every value its own column, weak penalty"
KERNELS = [f"RBF kernel, width {w}" for w in WIDTHS]


def balance(rows, y, rng):
    """Cuts the majority to 5:1, then repeats minority rows at random until the classes are equal. Returns row positions."""
    few, many = rows[y[rows]], rows[~y[rows]]
    many = rng.permutation(many)[:MAJORITY_PER_MINORITY * len(few)]
    return np.concatenate([many, few, rng.choice(few, max(0, len(many) - len(few)))])


def gpu(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=DEVICE)


def distances(A, B):
    d = A @ B.T
    return d.mul_(-2).add_((A * A).sum(1)[:, None]).add_((B * B).sum(1)[None, :]).clamp_(min=0)


def models(X, y, train, scored):
    """Trains every model on the rows `train` (positions, copies allowed) and scores the distinct rows of `scored`."""
    numbers = [c for c in X if X[c].dtype != object]
    texts = [c for c in X if X[c].dtype == object]
    T, S = X.iloc[train], X.iloc[scored]
    # A row present c times is the same as one row with weight c, for both kinds of model.
    distinct, first, copies = np.unique(train, return_index=True, return_counts=True)
    out, info = {}, {}
    for name, limit, C in ((LOGISTIC, 50, 0.03), (LOOSE, 1, 10.0)):
        enc = make_column_transformer((StandardScaler(), numbers),
                                      (OneHotEncoder(min_frequency=limit, handle_unknown="infrequent_if_exist"), texts)).fit(T)
        A, B = enc.transform(T.iloc[first]), enc.transform(S)
        m = LogisticRegression(C=C, max_iter=5000).fit(A, y[distinct], sample_weight=copies)
        out[name], info[f"columns: {name}"] = m.predict_proba(B)[:, 1], A.shape[1]
        if name == LOGISTIC:
            dense = [M.toarray() if hasattr(M, "toarray") else M for M in (A, B)]
    A, B = map(gpu, dense)
    D, E = distances(A, A), distances(B, A)
    some = torch.as_tensor(np.random.default_rng(SEED).permutation(len(A))[:3000], device=DEVICE)
    i, j = torch.triu_indices(len(some), len(some), 1, device=DEVICE)
    typical = D[some][:, some][i, j].median().item()
    base = np.average(y[distinct], weights=copies)
    target = gpu(y[distinct] - base)[:, None]
    for w, name in zip(WIDTHS, KERNELS):
        K = torch.exp(D / (-2 * w * typical))
        K.diagonal().add_(gpu(PENALTY / copies))
        weights = torch.cholesky_solve(target, torch.linalg.cholesky(K))
        del K
        out[name] = (torch.exp(E / (-2 * w * typical)) @ weights).cpu().numpy()[:, 0] + base
    return out, info


def measures(t, s):
    hit = s >= 0.5
    tp = (hit & t).sum()
    precision, recall = tp / max(hit.sum(), 1), tp / t.sum()
    return {"ROC-AUC": roc_auc_score(t, s), "accuracy": np.mean(hit == t), "precision": precision, "recall": recall,
            "F1": 2 * tp / max(hit.sum() + t.sum(), 1)}


def summary(folds):
    """folds: one dict of numbers per fold. Returns the average and the folds of each number."""
    return {k: {"average": float(np.nanmean([f[k] for f in folds])), "folds": [float(f[k]) for f in folds]} for k in folds[0]}


def random_folds(n, rng):
    return rng.permutation(n) % 5


def setups(y, patients, rng):
    """Yields (setup, fold, training positions, scored positions, positions whose copies were taken out of training)."""
    everything = np.arange(len(y))
    by_patient = assign_folds(patients, np.where(y, "<30", "NO"), 5)
    for k in range(5):
        a, b = everything[by_patient != k], everything[by_patient == k]
        yield "honest: no repeating", k, a, b, None
        repeated = balance(a, y, rng)
        yield "honest: repeated in training only", k, repeated, b, None
        yield "no leak, but scored rows balanced on their own", k, repeated, balance(b, y, rng), None
    by_row = random_folds(len(y), rng)
    for k in range(5):
        yield "patients on both sides, repeated in training only", k, balance(everything[by_row != k], y, rng), everything[by_row == k], None
    before = balance(everything, y, rng)             # the mistake: copies are made first ...
    fold = random_folds(len(before), rng)            # ... and only then are the rows split
    for k in range(5):
        a, b = before[fold != k], before[fold == k]
        yield "WRONG ON PURPOSE: repeated before the split", k, a, b, None
        few = np.unique(b[y[b]])
        out = rng.permutation(few)[:len(few) // 2]
        yield "WRONG ON PURPOSE: same, copies of a random half of scored <30 rows taken out of training", k, a[~np.isin(a, out)], b, out


def explore(X, y):
    rng = np.random.default_rng(SEED)
    patients = patients_of(X)
    unique = np.unique(patients)
    keep = np.isin(patients, rng.permutation(unique)[:min(PATIENTS, len(unique))])
    X, early, patients = X[keep], (y[keep] == "<30").to_numpy(), patients[keep]
    result = {"READ THIS FIRST": "Setups marked WRONG ON PURPOSE break the validation rules. Never compare any score here with our models.",
              "sample": {"patients": len(np.unique(patients)), "rows": len(X), "<30 rows": int(early.sum())}}

    def run(t, wanted=None):
        scores, sizes, by_copy = {}, {}, {}
        for setup, k, a, b, out in setups(t, patients, np.random.default_rng(SEED + 10)):
            if wanted and setup not in wanted:
                continue
            distinct, back = np.unique(b, return_inverse=True)
            found, info = models(X, t, a, distinct)
            truth, has_copy = t[b], np.isin(b, a)
            sizes.setdefault(setup, []).append({
                "training rows": len(a), "distinct training rows": len(np.unique(a)), "<30 share in training": t[a].mean(),
                "scored rows": len(b), "<30 share of scored rows": truth.mean(), "share of scored <30 rows with a copy in training": has_copy[truth].mean(),
                "scored <30 rows without a copy": (truth & ~has_copy).sum(),
                "share of scored rows whose patient is in training": np.isin(patients[b], patients[a]).mean(), **info})
            for name, s in found.items():
                s = s[back]
                scores.setdefault(setup, {}).setdefault(name, []).append(measures(truth, s))
                if setup.startswith("WRONG"):
                    # Always against the same scored rows of the other class, which never have a copy.
                    groups = {"with a copy": truth & has_copy, "without a copy": truth & ~has_copy}
                    row = {"mean score of other rows": s[~truth].mean()}
                    for g, chosen in groups.items():
                        rows = chosen | ~truth
                        some = chosen.any()
                        row[f"ROC-AUC of <30 rows {g}"] = roc_auc_score(chosen[rows], s[rows]) if some else np.nan
                        row[f"recall of <30 rows {g}"] = (s[chosen] >= 0.5).mean() if some else np.nan
                        row[f"mean score of <30 rows {g}"] = s[chosen].mean() if some else np.nan
                    by_copy.setdefault(setup, {}).setdefault(name, []).append(row)
        fold_table = lambda d: {s: {m: summary(v) for m, v in d[s].items()} for s in d}
        return {"sizes": {s: summary(v) for s, v in sizes.items()}, "scores": fold_table(scores), "by copy": fold_table(by_copy)}

    result["real outcomes"] = real = run(early)
    result["outcomes shuffled among rows, nothing can be learned"] = run(
        np.random.default_rng(SEED + 20).permutation(early),
        {"honest: repeated in training only", "WRONG ON PURPOSE: repeated before the split"})

    # Which kernel would each kind of validation choose, on each fold?
    result["kernels from best to worst ROC-AUC, by fold"] = {
        s: [[WIDTHS[i] for i in np.argsort([-v[m]["ROC-AUC"]["folds"][k] for m in KERNELS])] for k in range(5)] for s, v in real["scores"].items()}
    base = real["scores"]["honest: repeated in training only"]
    result["ROC-AUC minus 'honest: repeated in training only'"] = {
        s: {m: [float(p - q) for p, q in zip(v[m]["ROC-AUC"]["folds"], base[m]["ROC-AUC"]["folds"])] for m in v} for s, v in real["scores"].items()}
    return result
