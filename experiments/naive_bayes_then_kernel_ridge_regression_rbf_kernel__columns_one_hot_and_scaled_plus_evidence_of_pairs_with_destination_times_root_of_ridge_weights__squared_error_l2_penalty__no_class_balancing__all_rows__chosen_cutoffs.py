"""The general RBF kernel, whose distance also compares what naive Bayes counted about every pair of a column with the discharge destination."""
import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from common.data import CLASSES
from common.predictions import load
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes_pairs
from experiments.ridge_then_kernel_ridge_regression_rbf_kernel_cut_after_combinations_of_two_columns__all_columns_one_hot_and_scaled_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import GROUPS, group_numbers
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    OneDistance, aucs, by_group, distances, encoder, fit_with, gpu, groups_of, line, predict, raw, squared_error, standard, targets, train,
    typical_distance, weight_sizes)

NAME = "naive_bayes_then_kernel_ridge_regression_rbf_kernel__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
COMPARE_TO = ["ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MOTIVATED_BY = """The kernel cut after pairs of columns, once opened, showed that pairs with the discharge destination carry more of the ranking of <30 (0.0063 ROC-AUC) than all
other pairs together (0.0043). An RBF kernel treats two different diagnoses as equally unlike, whatever they mean, so it learns each rare combination of
diagnosis and destination from its own few patients. Naive Bayes counts these pairs and is known to hold evidence that others lack. Letting the kernel see that evidence
changes what counts as alike. The alternative, dropping the pairs that do not matter for <30, could only remove noise."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the general kernel on every fold.
Why: (1) two patients with different values become neighbours if their pairs with the destination have meant the same for readmission, so rare combinations
borrow from others. (2) It is the pair that matters, not that values are described by evidence instead of 0 and 1.
Wrong if: ROC-AUC of <30 is not higher on every fold. Reason 1 is wrong if the gain is not larger, on average over the folds, among patients whose combination of first
diagnosis and destination was seen fewer than 30 times in training than among the others. Reason 2 is wrong if evidence of single columns gives
half of the gain or more."""
LECTURES = [1, 2, 4, 5, 6]
MEMORY_GB = 10
GPU = True

WIDTHS = [0.5, 1.0, 2.0]
PENALTIES = [1.0, 3.0, 10.0, 30.0]
CAUTION = 10    # won in all 5 folds of the naive Bayes model


class WithEvidence(OneDistance):
    """Evidence of a training patient is counted without the patients of the same inner part, so that nobody's own answer is in it."""
    which = "pairs"

    def fit(self, X, T):
        y = X.iloc[:, 0].copy()
        y[:] = np.array(CLASSES)[T.argmax(axis=1)]
        self.data = bayes_pairs.prepare(X, y)
        self.trained_on = X.index
        self.encoder = encoder(X).fit(X)
        e = self.evidence(X)
        self.scaler = StandardScaler().fit(e)
        # Corrected after the first run: a column with one value has evidence that varies only by rounding (1e-7). Scaled to spread 1 it put every new
        # patient far from all others. This concerned only the check with single columns, never the pairs.
        self.scaler.scale_[self.scaler.scale_ < 1e-5] = 1.0
        A = np.column_stack([self.encoder.transform(X), self.scaler.transform(e)])
        self.added = np.arange(A.shape[1]) >= A.shape[1] - e.shape[1]
        self.weights = np.sqrt(weight_sizes(A, T))
        self.typical = typical_distance(gpu(A * self.weights))
        return self

    def evidence(self, X):
        if len(X) == len(self.trained_on) and (X.index == self.trained_on).all():
            E = bayes_pairs.bayes.with_pairs(self.data, CAUTION)
        else:
            E = bayes_pairs.bayes.with_pairs(self.data, CAUTION, self.data["encoder"](X))
        single = self.data["E"].shape[1]
        E = E[:, single:] if self.which == "pairs" else E[:, :single]
        # Only differences between classes matter: <30 against >30, and >30 against NO.
        return np.column_stack([E[:, :, 2] - E[:, :, 1], E[:, :, 1] - E[:, :, 0]]).astype(float)

    def transform(self, X):
        return {"Z": gpu(np.column_stack([self.encoder.transform(X), self.scaler.transform(self.evidence(X))]) * self.weights)}


class WithSingleEvidence(WithEvidence):
    which = "single columns"


class EvidenceAdded(WithEvidence):
    """The evidence leaves the distance and gets a kernel of its own that is added (x.z): it can shift a prediction, but not decide who is alike."""

    def transform(self, X):
        Z = super().transform(X)["Z"]
        added = torch.as_tensor(self.added, device=Z.device)
        return {"Z": Z[:, ~added], "e": Z[:, added]}

    def blocks(self, b, a, settings):
        D, straight = distances(b["Z"], a["Z"]), b["e"] @ a["e"].T
        for s in settings:
            yield s, torch.exp(D / (-2 * s[0] * self.typical)) + straight / self.typical


class OldWeightsKept(WithEvidence):
    """Added after the first run, which ranked NO worse: the original columns keep the weights they have without evidence."""

    def fit(self, X, T):
        super().fit(X, T)
        self.weights = np.where(self.added, self.weights, np.append(np.sqrt(weight_sizes(self.encoder.transform(X), T)), np.zeros(self.added.sum())))
        self.typical = typical_distance(super().transform(X)["Z"])
        return self


def fit(X_train, y_train):
    return fit_with(X_train, y_train, WithEvidence, [(w,) for w in WIDTHS], PENALTIES)


def times_seen(train_, valid):
    """How many training patients share the first diagnosis and the destination."""
    both = lambda X: X["diag_1"].astype(str) + " " + X["discharge_disposition_id"].astype(str)
    return both(valid).map(both(train_).value_counts()).fillna(0).to_numpy()


def explain(folds):
    columns, general, counted, out = [f"score {c}" for c in CLASSES], load(COMPARE_TO[0]), load(COMPARE_TO[1]), {}
    for f in folds:
        m, s, y = f.model, f.class_scores, f.y_valid.to_numpy()
        found = standard(f)
        old, bayes = general.loc[f.X_valid.index, columns].to_numpy(), counted.loc[f.X_valid.index, columns].to_numpy()
        found["general kernel: ranking"], found["naive Bayes: ranking"] = line(y, old, m["shares"]), line(y, bayes, m["shares"])
        found["general kernel: within groups"] = by_group(y, old, groups_of(f.X_valid))

        # Reason 1: rare combinations.
        seen = times_seen(f.X_train, f.X_valid)
        for name, g in (("under 30 times", seen < 30), ("30 to 299 times", (seen >= 30) & (seen < 300)), ("300 times or more", seen >= 300)):
            if (y[g] == "<30").sum() >= 5:
                a, b, c = (roc_auc_score(y[g] == "<30", z[g, 2]) for z in (old, s, bayes))
                found[f"first diagnosis with destination seen {name}: rows, <30 by general kernel, this, naive Bayes, gain"] = [int(g.sum()), a, b, c, b - a]

        # Reason 2: evidence of single columns; and evidence that only shifts the prediction.
        for name, make in (("evidence of single columns instead", WithSingleEvidence), ("evidence of pairs only added to the similarity", EvidenceAdded),
                           ("original columns keep their old weights", OldWeightsKept)):
            z = raw(train(f.X_train, f.y_train, make, m["setting"], m["penalty"]), f.X_valid)
            found[name] = {"ranking": line(y, z, m["shares"]), "squared error": squared_error(targets(y), z)}

        # Added after the first run: how much weight do the original columns lose to the evidence, by what they describe?
        names, sim = m["sim"].encoder.get_feature_names_out(), m["sim"]
        A = sim.encoder.transform(f.X_train)
        spread, before, after = A.var(axis=0), weight_sizes(A, targets(f.y_train)), sim.weights[~sim.added] ** 2
        group = group_numbers(names)
        found["part of the squared distance by group of columns: without evidence, with"] = {
            g: [float((spread * before)[group == i].sum()), float((spread * after)[group == i].sum())] for i, g in enumerate(GROUPS)}

        # How much of the distance comes from the evidence, and is a plain average of the two compared models as good?
        sim, Z = m["sim"], m["rows"]["Z"].numpy()
        found["share of all squared distance that comes from evidence"] = float(Z[:, sim.added].var(axis=0).sum() / Z.var(axis=0).sum())
        average = np.column_stack([rankdata(old[:, i]) + rankdata(bayes[:, i]) for i in range(3)])
        found["average rank of general kernel and naive Bayes: NO, >30, <30"] = aucs(y, average)
        found["average rank of this kernel and naive Bayes: NO, >30, <30"] = aucs(
            y, np.column_stack([rankdata(s[:, i]) + rankdata(bayes[:, i]) for i in range(3)]))
        out[f"fold {f.number}"] = found
    return out
