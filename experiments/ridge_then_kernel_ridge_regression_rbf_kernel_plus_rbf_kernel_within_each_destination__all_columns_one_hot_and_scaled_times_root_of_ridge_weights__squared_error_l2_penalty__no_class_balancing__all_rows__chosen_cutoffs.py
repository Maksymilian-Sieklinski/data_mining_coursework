"""The general RBF kernel plus the same kernel that counts only between patients with the same kind of discharge destination."""
import numpy as np
import torch

from common.data import CLASSES
from common.folds import SEED
from common.predictions import load
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    DEVICE, KINDS, OneDistance, by_group, distances, fit_with, gpu, groups_of, kind_of, line, predict, raw, squared_error, standard,
    targets, train)

NAME = "ridge_then_kernel_ridge_regression_rbf_kernel_plus_rbf_kernel_within_each_destination__all_columns_one_hot_and_scaled_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
COMPARE_TO = ["ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
USES = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share"]
MOTIVATED_BY = """The check in the general kernel with cut-offs: a patient sent to a nursing facility takes 58% of all similarity from patients sent home, and every
other kind of destination likewise gets almost exactly its share of the rows. So the general distance almost ignores the destination, although weights per
destination raised ROC-AUC of <30 by 0.007 in logistic regression. The alternative, a kernel for each question, had no such direct sign of a fault."""
MODE = "BROAD"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than that of the general kernel.
Why: (1) the kernel K(x,z) times (1 - s + s [same destination]) equals a common function plus a separate correction function for each destination.
What other columns mean changes with the destination, and the general distance cannot see that because it barely separates destinations.
(2) The correction is therefore the same thing that logistic regression learned with weights per destination.
Wrong if: ROC-AUC of <30 is not higher on every fold, or s = 0 wins the inner choice. Reason 1 is wrong if destinations shuffled between patients in the
same-destination part gain half as much or more, or if patients not sent home are not ranked better within their destination. Reason 2 is wrong
if the change of the <30 score caused by the new part correlates below 0.3 with the change that corrections cause in logistic regression."""
LECTURES = [1, 2, 5, 6]
MEMORY_GB = 8
GPU = True

WIDTHS = [0.5, 1.0, 2.0]
SHARES = [0.0, 0.25, 0.5, 0.75]     # s: how much of the similarity needs the same destination


class SameDestination(OneDistance):
    """A product of two valid kernels (RBF and "same destination") plus a valid kernel is valid. The similarity of a patient to itself stays 1."""

    def kinds(self, X):
        return kind_of(X)

    def transform(self, X):
        return {**super().transform(X), "kind": torch.as_tensor(self.kinds(X), device=DEVICE)}

    def blocks(self, b, a, settings):
        D, same = distances(b["Z"], a["Z"]), (b["kind"][:, None] == a["kind"][None, :]).float()
        E, last = None, None
        for s in sorted(settings):
            if s[0] != last:
                E, last = torch.exp(D / (-2 * s[0] * self.typical)), s[0]
            yield s, E * (1 - s[1] + s[1] * same)


class ShuffledDestination(SameDestination):
    """The same-destination part gets another patient's destination. The true one stays in the distance."""

    def kinds(self, X):
        return np.random.default_rng(SEED + len(X)).permutation(kind_of(X))


class DestinationOnlyAdded(OneDistance):
    """Added after the first run. The destination is taken out of the distance and gets its own kernel, which is added: a sum of two kernels is a sum of two
    functions, so the destination shifts the prediction but cannot change what other columns mean."""

    def fit(self, X, T):
        super().fit(X, T)
        self.is_destination = np.array(["discharge_disposition_id" in c for c in self.encoder.get_feature_names_out()])
        return self

    def transform(self, X):
        A = self.encoder.transform(X)
        return {"Z": gpu(A[:, ~self.is_destination] * self.weights[~self.is_destination]), "code": gpu(A[:, self.is_destination])}

    def blocks(self, b, a, settings):
        D, same = distances(b["Z"], a["Z"]), b["code"] @ a["code"].T
        for s in settings:
            yield s, torch.exp(D / (-2 * s[0] * self.typical)) + same


def fit(X_train, y_train):
    return fit_with(X_train, y_train, SameDestination, [(w, s) for w in WIDTHS for s in SHARES], [1.0, 3.0, 10.0, 30.0])


def within(X, y, s):
    """ROC-AUC of <30 among patients not sent home, ranked only against others of the same kind (weighted by the number of <30)."""
    k, total, n = kind_of(X), 0.0, 0
    for i in range(1, len(KINDS)):
        g = k == i
        found = by_group(y, s, {"g": g}).get("g")
        if found:
            m = int((y[g] == "<30").sum())
            total, n = total + m * found["<30"], n + m
    return total / max(n, 1)


def explain(folds):
    columns, out = [f"score {c}" for c in CLASSES], {}
    general, plain, corrected = load(COMPARE_TO[0]), load(USES[0]), load(USES[1])
    linear = load(USES[2])
    for f in folds:
        m, s, y = f.model, f.class_scores, f.y_valid.to_numpy()
        found, rows = standard(f), f.X_valid.index
        old = general.loc[rows, columns].to_numpy()
        found["general kernel: ranking"] = line(y, old, m["shares"])
        found["general kernel: within groups"] = by_group(y, old, groups_of(f.X_valid))
        found["elsewhere than home, <30 within the own kind: general, this"] = [within(f.X_valid, y, old), within(f.X_valid, y, s)]

        (w, share), penalty = m["setting"], m["penalty"]

        def also(make, setting):
            z = raw(train(f.X_train, f.y_train, make, setting, penalty), f.X_valid)
            return {"ranking": line(y, z, m["shares"]), "squared error": squared_error(targets(y), z),
                    "elsewhere, within the own kind": within(f.X_valid, y, z)}, z

        found["same width and penalty, s = 0"], zero = also(SameDestination, (w, 0.0))
        found["same width and penalty, s = 1 (a separate kernel model for each kind)"], _ = also(SameDestination, (w, 1.0))
        found["shuffled destinations"], _ = also(ShuffledDestination, (w, share if share > 0 else 0.5))

        # Added after the first run, whose gain was tiny: does the general kernel already know that the destination changes other columns?
        found["same width and penalty, s = 0, destination only added to the similarity"], added = also(DestinationOnlyAdded, (w, 0.0))
        found["the same: within groups"] = by_group(y, added, groups_of(f.X_valid))
        learned = corrected.loc[rows, columns].to_numpy() - plain.loc[rows, columns].to_numpy()
        for name, change in (("general kernel minus ridge", zero - linear.loc[rows, columns].to_numpy()),
                             ("general kernel minus destination only added", zero - added)):
            found[f"{name}: correlation with corrections in logistic regression, NO, >30, <30"] = [
                float(np.corrcoef(change[:, i], learned[:, i])[0, 1]) for i in range(3)]
        found["logistic regression, plain and corrected: elsewhere, within the own kind"] = [
            within(f.X_valid, y, t.loc[rows, columns].to_numpy()) for t in (plain, corrected)]

        # Reason 2: do both kinds of model change the same patients in the same direction?
        a, b = s - zero, corrected.loc[rows, columns].to_numpy() - plain.loc[rows, columns].to_numpy()
        found["correlation of changes with those in logistic regression: NO, >30, <30"] = [
            float(np.corrcoef(a[:, i], b[:, i])[0, 1]) if a[:, i].std() > 0 else None for i in range(3)]
        # Correlation inside each kind, so that a shared shift of whole destinations does not count.
        k, i = kind_of(f.X_valid), 2
        found["the same for <30, within each kind"] = {name: float(np.corrcoef(a[k == j, i], b[k == j, i])[0, 1])
                                                       for j, name in enumerate(KINDS) if (k == j).sum() > 5 and a[k == j, i].std() > 0}
        out[f"fold {f.number}"] = found
    return out
