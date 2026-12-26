"""Does the better of naive Bayes and the kernels change with how familiar a patient is to each of them? On usual folds and on ways of recording never seen."""
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from common.data import CLASSES
from common.folds import SEED, outer_folds
from common.predictions import load
from common.scores import urgency_score
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import bayes, neutral_smoothing
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors
from experiments.naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import SETTINGS
from experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import log_odds
from experiments.naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import makers
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import DEVICE, times
from experiments.ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import join as probabilities_of
from experiments.ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import on_cpu, question, solved
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of

NAME = "naive_bayes_and_kernels_by_question__by_whether_the_better_of_the_two_changes_with_how_familiar_a_patient_is"
MOTIVATED_BY = """kernel_ridge_and_product_models__by_who_is_ranked_better_and_what_errors_are_left: a narrow kernel collapsed for patients with 4 or more earlier visits, who resemble few others; and
two_models_joined_by_question__by_what_they_lose_on_ways_of_recording_never_seen_against_the_join_of_three: on ways never seen the kernels lose more than naive Bayes. Both suggest a balance that depends on familiarity.
The present kernels are wide, so this may be gone. Looking first is cheaper than training a new join, because without a changing balance no such join can gain."""
MODE = "BROAD"
QUESTION = """Does the best balance between naive Bayes with pairs and the kernels by question move towards naive Bayes for patients who are unfamiliar to the kernels, and towards the kernels for patients whose pairs were seldom counted?
Familiarity to a kernel: logarithm of the average similarity to its training patients. Familiarity to naive Bayes: average logarithm of the training rows behind the patient's pairs, each pair counted by the size of its weight.
Rule written before the run. The direction goes on only if, for whether or for when, on usual folds or on ways never seen, letting the balance depend on a familiarity lowers the log loss on all 5 folds against the same join
that knows the familiarity but keeps one balance, by more than with the familiarity shuffled between patients, and the balance moves in the expected direction. Otherwise it stops.
Expected: nothing on usual folds, because the kernels are wide; perhaps a small movement on ways never seen.
A planted change of balance (share of the kernel from 0.25 for the least to 0.75 for the most familiar patients) shows whether this look could have found a real one."""
USES = ["naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 10
GPU = True
QUESTIONS = ("whether", "when")


def trained(X, y):
    """Both models. Returns a function: patients -> scores of naive Bayes, scores of the kernels, familiarity to naive Bayes, to the kernel for whether, to the kernel for when."""
    data = bayes.prepare(X, y, [10])
    w, bias, _ = bayes.fit_weights(bayes.with_pairs(data, 10), data["k"], data["E"].shape[1], 1e-3)
    order, sizes, codes = data["screen"][10][1], data["encoder"].sizes, data["codes"]
    size = np.abs(w[data["E"].shape[1]:])
    y = np.asarray(y)
    make = makers(X, y)
    parts = {q: on_cpu(solved(*question(X, y, q), [(s,)], [p], 1e-3, make[q])) for q, (s, p) in SETTINGS.items()}

    def run(V):
        new, behind = data["encoder"](V), np.zeros(len(V))
        for (i, j), v in zip(order, size):
            n = np.bincount(codes[:, i] * sizes[j] + codes[:, j], minlength=sizes[i] * sizes[j])
            behind += v * np.log1p(n[new[:, i] * sizes[j] + new[:, j]])
        answers, alike = {}, {}
        for q, part in parts.items():
            a = {k: v.to(DEVICE) for k, v in part["rows"].items()}
            n = len(next(iter(a.values())))
            s = next(iter(part["alpha"]))
            both = torch.cat([part["alpha"][s].to(DEVICE), torch.full((n, 1), 1 / n, device=DEVICE)], dim=1)
            out = times(part["sim"], part["sim"].transform(V), a, {s: both})[s].cpu().numpy()
            answers[q], alike[q] = out[:, 0] + part["share"], np.log(np.maximum(out[:, 1], 1e-12))
        return np.column_stack([bayes.scores_of(bayes.with_pairs(data, 10, new), w, bias), probabilities_of(answers["whether"], answers["when"]),
                                behind / size.sum(), alike["whether"], alike["when"]])
    return run


class Join:
    """Logistic regression on the average log-odds, half the difference (kernel minus naive Bayes), familiarities, and products with them."""

    def __init__(self, Z, F, t, balance):
        self.balance, self.at, self.by = balance, F.mean(0), F.std(0) + 1e-9
        A = self.columns(Z, F)
        self.scale = A.std(0) + 1e-9
        self.model = LogisticRegression(C=100.0, max_iter=5000).fit(A / self.scale, t)

    def columns(self, Z, F):
        m, d, f = Z.mean(1, keepdims=True), (Z[:, 1:] - Z[:, :1]) / 2, np.clip((F - self.at) / self.by, -4, 4)
        return np.hstack([m, d, f, f * m, *([f * d] if self.balance else [])])

    def __call__(self, Z, F):
        return self.model.predict_proba(self.columns(Z, F) / self.scale)[:, 1]

    def shares(self, k):
        """Share of the kernel in the log-odds for a patient one spread below the average, at the average and above it, in every familiarity."""
        c = self.model.coef_[0] / self.scale
        out = []
        for v in (-1, 0, 1):
            m, d = c[0] + v * c[2 + k:2 + 2 * k].sum(), c[1] + (v * c[2 + 2 * k:].sum() if self.balance else 0)
            out.append(float(0.5 + 0.5 * d / m))
        return out


def look(D, y, fold, inpatient):
    """All tables for one situation (usual or never seen). D has the 9 columns of `trained`."""
    rng, out, unseen = np.random.default_rng(SEED), {}, {}
    folds = np.unique(fold)
    for q in QUESTIONS:
        use = np.ones(len(y), bool) if q == "whether" else y != "NO"
        t = (y != "NO") if q == "whether" else (y == "<30")
        Z = np.column_stack([log_odds(D[:, :3], q), log_odds(D[:, 3:6], q)])
        kernel, pairs = D[:, 7 if q == "whether" else 8], D[:, 6]
        mixed = rng.permutation(len(y))
        candidates = {"kernel": kernel[:, None], "naive Bayes": pairs[:, None], "both": np.column_stack([kernel, pairs]), "earlier inpatient visits": np.log1p(inpatient)[:, None],
                      "kernel, shuffled": kernel[mixed][:, None], "naive Bayes, shuffled": pairs[mixed][:, None], "both, shuffled": np.column_stack([kernel, pairs])[mixed]}
        found = {"correlation of the two familiarities, and of each with earlier inpatient visits": [float(np.corrcoef(a, b)[0, 1]) for a, b in ((kernel, pairs), (kernel, np.log1p(inpatient)), (pairs, np.log1p(inpatient)))]}

        # Fifths of familiarity: who is better, by log loss and ranking?
        for name, f in (("kernel", kernel), ("naive Bayes", pairs)):
            table = []
            for v in range(5):
                rows = []
                for g in folds:
                    a = use & (fold == g)
                    edges = np.quantile(f[a], np.linspace(0, 1, 6)[1:-1])
                    b = a & (np.searchsorted(edges, f) == v)
                    P = 1 / (1 + np.exp(-Z[b]))
                    rows.append([log_loss(t[b], P[:, 0]) - log_loss(t[b], P[:, 1]), roc_auc_score(t[b], Z[b, 1]) - roc_auc_score(t[b], Z[b, 0])])
                table.append({"kernel better by, log loss": [r[0] for r in rows], "kernel better by, ROC-AUC": [r[1] for r in rows]})
            found[f"fifths of familiarity to {name}, least familiar first"] = table
        visits = {}
        for name, a in (("0", inpatient == 0), ("1 to 3", (inpatient > 0) & (inpatient < 4)), ("4 or more", inpatient > 3)):
            r = [use & a & (fold == g) for g in folds]
            visits[name] = {"rows": int((use & a).sum()), "kernel better by, ROC-AUC": [roc_auc_score(t[b], Z[b, 1]) - roc_auc_score(t[b], Z[b, 0]) for b in r]}
        found["by earlier inpatient visits"] = visits

        # Joins learned on the held-out predictions of the other four folds.
        def compare(F, t, keep=None):
            gain, share = [], []
            for g in folds:
                a, b = use & (fold != g), use & (fold == g)
                one, moving = Join(Z[a], F[a], t[a], False), Join(Z[a], F[a], t[a], True)
                gain.append(log_loss(t[b], one(Z[b], F[b])) - log_loss(t[b], moving(Z[b], F[b])))
                share.append(Join(Z[b], F[b], t[b], True).shares(F.shape[1]))    # inside this fold alone, so that the folds are independent
                if keep is not None:
                    keep[0][fold == g], keep[1][fold == g] = one(Z[fold == g], F[fold == g]), moving(Z[fold == g], F[fold == g])
            pooled = Join(Z[use], F[use], t[use], True).shares(F.shape[1])
            return {"log loss lower by": gain, "share of the kernel for unfamiliar, average and familiar patients": pooled, "the same inside each fold": share}

        unseen[q] = {name: (np.zeros(len(y)), np.zeros(len(y))) for name in candidates}
        found["balance depends on"] = {name: compare(F, t, unseen[q][name]) for name, F in candidates.items()}

        # Could a real change have been found? Outcomes drawn from a model in which the balance moves.
        for name, f in (("kernel", kernel), ("naive Bayes", pairs)):
            rank = np.empty(len(y))
            rank[use] = f[use].argsort().argsort() / use.sum()
            kernel_share = 0.25 + 0.5 * rank if name == "kernel" else 0.75 - 0.5 * rank
            z = np.where(use, (1 - kernel_share) * Z[:, 0] + kernel_share * Z[:, 1], 0)
            drawn = rng.random(len(y)) < 1 / (1 + np.exp(-z))
            found[f"planted change with familiarity to {name}"] = compare(f[:, None], drawn)
        out[q] = found

    scores = {}
    for name in candidates:
        for j, how in enumerate(("one balance", "moving balance")):
            back, early = unseen["whether"][name][j], unseen["when"][name][j]
            p = np.column_stack([1 - back, back * (1 - early), back * early])
            scores[f"{name}, {how}"] = p
    simple = (D[:, :3] + D[:, 3:6]) / 2
    scores["plain average"] = simple
    out["urgency, cut-offs from the other folds"] = {k: [urgency_score(y[fold == g], choose(p[fold == g], choose_factors(y[fold != g], p[fold != g])[0])) for g in folds] for k, p in scores.items()}
    return out


def carried_over(D, E, y, fold, foldE, inpatient, inpatientE, yE):
    """Joins learned on usual held-out predictions of the other folds, used on ways never seen."""
    out = {}
    for q in QUESTIONS:
        use, useE = (np.ones(len(y), bool), np.ones(len(yE), bool)) if q == "whether" else (y != "NO", yE != "NO")
        t, tE = (y != "NO", yE != "NO") if q == "whether" else (y == "<30", yE == "<30")
        Z, V = (np.column_stack([log_odds(K[:, :3], q), log_odds(K[:, 3:6], q)]) for K in (D, E))
        c = 7 if q == "whether" else 8
        found = {}
        for name, F, G in (("kernel", D[:, [c]], E[:, [c]]), ("naive Bayes", D[:, [6]], E[:, [6]]), ("both", D[:, [c, 6]], E[:, [c, 6]]),
                           ("earlier inpatient visits", np.log1p(inpatient)[:, None], np.log1p(inpatientE)[:, None])):
            gain = []
            for g in np.unique(fold):
                a, b = use & (fold != g), useE & (foldE == g)
                one, moving = (Join(Z[a], F[a], t[a], s) for s in (False, True))
                gain.append(log_loss(tE[b], one(V[b], G[b])) - log_loss(tE[b], moving(V[b], G[b])))
            found[name] = {"log loss lower by": gain, "familiarity on never seen minus usual, in spreads": float((G.mean() - F.mean()) / F.std()) if F.shape[1] == 1 else None}
        out[q] = found
    return out


def explore(X, y):
    start, G, real = time.monotonic(), group_of(X), y.to_numpy()
    usual, away, fold = np.full((len(X), 9), np.nan), np.full((len(X), 9), np.nan), np.zeros(len(X), int)
    seconds = []
    with neutral_smoothing():
        for number, (train, new) in enumerate(outer_folds(X, y), start=1):
            fold[new] = number
            usual[new] = trained(X.iloc[train], y.iloc[train])(X.iloc[new])
            torch.cuda.empty_cache()
            for g in np.unique(G[new]):
                if g != "other":
                    a, b = train[G[train] != g], new[G[new] == g]
                    away[b] = trained(X.iloc[a], y.iloc[a])(X.iloc[b])
                    torch.cuda.empty_cache()
            seconds.append(time.monotonic() - start)
    inpatient = X["number_inpatient"].to_numpy(float)
    s = np.isfinite(usual[:, 0])    # a quick check runs only some folds
    h = np.isfinite(away[:, 0])
    saved = load(USES[0]).reindex(X.index)[[f"score {c}" for c in CLASSES]].to_numpy()
    average = (usual[:, :3] + usual[:, 3:6]) / 2
    known = np.isfinite(saved[:, 0]) & s
    return {"correlation of the plain average with the saved scores of the candidate, by class": [float(np.corrcoef(saved[known, j], average[known, j])[0, 1]) for j in range(3)],
            "usual folds": look(usual[s], real[s], fold[s], inpatient[s]), "usual folds, only the patients scored as never seen": look(usual[h], real[h], fold[h], inpatient[h]),
            "ways never seen": look(away[h], real[h], fold[h], inpatient[h]),
            "learned on usual folds, used on ways never seen": carried_over(usual[s], away[h], real[s], fold[s], fold[h], inpatient[s], inpatient[h], real[h]),
            "rows, usual and never seen": [int(s.sum()), int(h.sum())], "seconds after each fold": seconds}
