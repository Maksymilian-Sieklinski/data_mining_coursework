"""Naive Bayes with pairs whose evidence is counted by comparing patients recorded in the same way.

Evidence of a value for a class = log(patients seen in the class / patients expected in it from the class shares of their own patterns of empty fields).
With a single pattern this is ordinary naive Bayes. An empty field then says nothing by itself; each pattern has one level instead, and a new pattern gets level 0, the average."""
import numpy as np
from sklearn.metrics import roc_auc_score

import experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from common.scores import urgency_score
from experiments.logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import inside_patterns, short
from experiments.logistic_regression__named_values_one_hot_and_scaled_plus_one_column_for_each_pattern_of_empty_fields__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import hide_empty
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import pattern_of
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of

NAME = "categorical_naive_bayes_then_logistic_regression__evidence_of_columns_and_chosen_pairs_counted_inside_patterns_of_empty_fields_plus_level_of_each_pattern__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`logistic_regression__named_values_one_hot_and_scaled_plus_one_column_for_each_pattern_of_empty_fields__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`: a logistic
regression carries over better when it learns inside patterns and a new pattern gets the average level. Naive Bayes with pairs is the strongest single part of the best model and loses 0.024 urgency on
new ways, but it counts each value over all ways together, so every value also carries the level of the ways it is common in. Counting inside patterns is the same cure for a model that counts.
Changing the weights of the joined model instead cannot help if all of its parts have the wrong level."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: on ways of recording left out of training, the urgency score is higher on every fold than that of naive Bayes with pairs counted over all patients together.
Why: counted over all patients, the evidence of a value mixes two things: what it says about a patient, and how often returns are seen in the ways of recording where the value is common. Only the first
carries over. Comparing patients within a pattern removes the second, and a new pattern gets the average level.
Wrong if: urgency on ways never seen is equal or lower on any fold. The reason is wrong if the same model with all patients in one single pattern (same smoothing, same hidden empty fields) does as well
on ways never seen, or if the level is not nearer to the truth: >30 observed over expected must be nearer to 1 on average over the ways. On known ways urgency should show no clear difference."""
COMPARE_TO = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 4, 5]
MEMORY_GB = 6

FEWEST = 50              # rows a pattern needs for a level of its own; the rest are counted together and get level 0
COLUMN_CAUTION = 1.0     # rows added to the seen and the expected count of each value
CAUTION = 10             # the same for pairs; chosen in 4 of 5 folds of the compared experiment, not tuned here to save time
PAIRS, PENALTIES = bayes.PAIRS, bayes.PENALTIES


def centred(t):
    return t - t.mean(-1, keepdims=True)


class Evidence:
    """All counts of the training rows, by group of patients (0 to 4), so that every training row gets evidence from the other groups. `kind` is "inside" or "one pattern"."""

    def __init__(self, X, y, kind):
        hidden = hide_empty(X)
        self.encoder, self.k, self.kind = bayes.Categories(hidden, bayes.MERGE_BELOW), bayes.class_numbers(y), kind
        self.codes, self.sizes = self.encoder(hidden), self.encoder.sizes
        self.groups = np.empty(len(X), dtype=int)
        for g, (_, b) in enumerate(inner_splits(X, y)):
            self.groups[b] = g
        self.G = self.groups.max() + 1
        self.names = []
        if kind != "one pattern":
            names, rows = np.unique(pattern_of(X), return_counts=True)
            self.names = list(names[rows >= FEWEST])
        self.P = len(self.names) + 1
        self.p = self.pattern(X)
        flat = (self.groups * self.P + self.p) * 3 + self.k
        self.level = self.others(np.bincount(flat, minlength=3 * self.G * self.P).reshape(self.G, self.P, 3))
        # single[j]: group x class x pattern x value
        self.single = [self.others(np.bincount(flat * s + self.codes[:, j], minlength=3 * s * self.G * self.P).reshape(self.G, self.P, 3, s)).transpose(0, 2, 1, 3).astype(np.float32)
                       for j, s in enumerate(self.sizes)]

    def pattern(self, X):
        out = np.zeros(len(X), dtype=int)
        if self.names:
            H = pattern_of(X)
            for i, n in enumerate(self.names):
                out[H == n] = i + 1
        return out

    @staticmethod
    def others(n):
        """Counts outside each group; the last entry counts everybody, for new patients."""
        return np.concatenate([n.sum(0, keepdims=True) - n, n.sum(0, keepdims=True)])

    def columns(self, codes, p, groups):
        """Rows x (level, columns) x classes."""
        out = np.zeros((len(codes), len(self.sizes) + 1, 3), dtype=np.float32)
        n = self.level.astype(float)
        share = n.sum(1, keepdims=True) / n.sum((1, 2), keepdims=True)
        t = np.log((n + COLUMN_CAUTION) / (n.sum(2, keepdims=True) * share + COLUMN_CAUTION))
        t[:, 0] = 0
        out[:, 0] = centred(t)[groups, p]
        inside = n / np.maximum(n.sum(2, keepdims=True), 1)    # class shares of each pattern
        for j, single in enumerate(self.single):
            seen = single.sum(2).transpose(0, 2, 1)
            expected = np.einsum("gpv,gpk->gvk", single.sum(1), inside)
            out[:, j + 1] = centred(np.log((seen + COLUMN_CAUTION) / (expected + COLUMN_CAUTION)))[groups, codes[:, j]]
        return out

    def pair(self, i, j, codes, groups):
        """Seen together against expected if both columns were independent within a class and a pattern."""
        a, b = self.sizes[i], self.sizes[j]
        cell = ((self.groups * a + self.codes[:, i]) * b + self.codes[:, j]) * 3 + self.k
        seen = self.others(np.bincount(cell, minlength=3 * self.G * a * b).reshape(self.G, a, b, 3))
        of_class = np.maximum(self.level.transpose(0, 2, 1), 1)[:, :, None].astype(np.float32)
        expected = np.matmul(self.single[i].transpose(0, 1, 3, 2) / of_class, self.single[j]).transpose(0, 2, 3, 1)
        return centred(np.log((seen + CAUTION) / (expected + CAUTION)))[groups, codes[:, i], codes[:, j]].astype(np.float32)

    def screen(self):
        """The pairs whose evidence, counted on other patients, agrees best with what the model without pairs gets wrong."""
        self.E = self.columns(self.codes, self.p, self.groups)
        w, bias, _ = bayes.fit_weights(self.E, self.k, self.E.shape[1], 0)
        residual, z = np.eye(3)[self.k] - bayes.scores_of(self.E, w, bias), {}
        usable = [j for j in range(len(self.sizes)) if len(np.unique(self.codes[:, j])) > 1]
        for i in usable:
            for j in usable:
                if j < i:
                    g = (self.pair(j, i, self.codes, self.groups) * residual).sum(1)
                    z[j, i] = g.sum() / np.sqrt((g ** 2).sum() + 1e-12)
        self.order = sorted(z, key=lambda q: -z[q])[:max(PAIRS)]
        return self

    def table(self, X=None, pairs=None):
        if X is None:
            codes, groups, E = self.codes, self.groups, self.E
        else:
            codes, groups = self.encoder(hide_empty(X)), np.full(len(X), self.G)
            E = self.columns(codes, self.pattern(X), groups)
        return np.concatenate([E, np.stack([self.pair(i, j, codes, groups) for i, j in self.order[:pairs]], axis=1)], axis=1)


def train(X, y, pairs, penalty, kind="inside"):
    data = Evidence(X, y, kind).screen()
    w, bias, success = bayes.fit_weights(data.table(pairs=pairs), data.k, data.E.shape[1], penalty)
    return {"data": data, "w": w, "bias": bias, "pairs": pairs, "converged": success}


def chances(m, X):
    return bayes.scores_of(m["data"].table(X, m["pairs"]), m["w"], m["bias"]).astype(float)


def fit(X_train, y_train):
    names = np.array(CLASSES)
    unseen, urgency = np.zeros((len(PAIRS), len(PENALTIES), len(X_train), 3)), np.zeros((len(PAIRS), len(PENALTIES)))
    splits = inner_splits(X_train, y_train, 3)
    for a, b in splits:
        data, y_b = Evidence(X_train.iloc[a], y_train.iloc[a], "inside").screen(), y_train.iloc[b]
        E, V, m = data.table(), data.table(X_train.iloc[b]), data.E.shape[1]
        shares = np.bincount(data.k, minlength=3) / len(data.k)
        for i, n in enumerate(PAIRS):
            for j, penalty in enumerate(PENALTIES):
                w, bias, _ = bayes.fit_weights(E[:, :m + n], data.k, m, penalty)
                p = bayes.scores_of(V[:, :m + n], w, bias)
                unseen[i, j][b] = p
                urgency[i, j] += urgency_score(y_b, names[(p / shares).argmax(1)]) / len(splits)    # the rule of the compared experiment
    i, j = np.unravel_index(urgency.argmax(), urgency.shape)
    factors, _ = bayes.choose_factors(y_train, unseen[i, j])
    return {**train(X_train, y_train, PAIRS[i], PENALTIES[j]), "penalty": PENALTIES[j], "factors": factors, "inner urgency [pairs][penalty]": urgency}


def predict(model, X):
    p = chances(model, X)
    return np.array(CLASSES)[(p * model["factors"]).argmax(1)], p


def explain(folds):
    saved, out = load(COMPARE_TO[0])[[f"score {c}" for c in CLASSES]], {}

    def ordinary(X, y, new, pairs, penalty):
        data = bayes.prepare(X, y, [CAUTION])
        w, bias, _ = bayes.fit_weights(bayes.with_pairs(data, CAUTION, pairs=pairs), data["k"], data["E"].shape[1], penalty)
        return bayes.scores_of(bayes.with_pairs(data, CAUTION, data["encoder"](new), pairs), w, bias).astype(float)

    for f in folds:
        m, y, H = f.model, f.y_valid.to_numpy(), group_of(f.X_valid)
        G, use, setting = group_of(f.X_train), H != "other", (m["pairs"], m["penalty"])
        kinds = {"this model": lambda X, t, new: chances(train(X, t, *setting), new), "one single pattern": lambda X, t, new: chances(train(X, t, *setting, "one pattern"), new),
                 "ordinary naive Bayes with pairs": lambda X, t, new: ordinary(X, t, new, *setting)}
        known = {"this model": f.class_scores.astype(float), "one single pattern": kinds["one single pattern"](f.X_train, f.y_train, f.X_valid),
                 "ordinary naive Bayes with pairs": saved.loc[f.X_valid.index].to_numpy(float)}
        found = {"chosen": {"pairs": m["pairs"], "penalty": m["penalty"], "converged": m["converged"]}, "factors": m["factors"], "inner urgency [pairs][penalty]": m["inner urgency [pairs][penalty]"],
                 "weight of the level": float(m["w"][0]), "levels": dict(zip(["the rest", *m["data"].names], [f"{v:.2f} {w:.2f}" for v, w in levels(m["data"])]))}
        # Is the counting right? An empty payer field must say nothing, and one single pattern must give nearly the evidence of ordinary naive Bayes.
        data, one = m["data"], Evidence(f.X_train, f.y_train, "one pattern")
        there, everybody = np.flatnonzero(f.X_valid["payer_code"].to_numpy() == "?"), np.full(len(y), data.G)
        codes = data.encoder(hide_empty(f.X_valid))
        payer = data.encoder.columns.index("payer_code") + 1
        old = bayes.column_evidence(one.codes, one.k, one.sizes, codes)
        found["evidence of an empty payer field, largest absolute value: inside patterns, one pattern"] = [
            float(np.abs(e.columns(codes, e.pattern(f.X_valid), everybody)[there, payer]).max()) for e in (data, one)]
        found["one pattern against ordinary evidence of the columns: correlation"] = float(np.corrcoef(one.columns(codes, one.pattern(f.X_valid), everybody)[:, 1:].ravel(), old.ravel())[0, 1])
        for k, run in kinds.items():
            q = np.zeros((len(y), 3))
            for g in np.unique(H[use]):
                q[H == g] = run(f.X_train[G != g], f.y_train[G != g], f.X_valid[H == g])
            for how, p in (("known", known[k]), ("never seen", q)):
                ratio = {g: float((y[H == g] == ">30").sum() / p[H == g, 1].sum()) for g in np.unique(H[use])}
                found.setdefault(how, {})[k] = {**short(y[use], p[use], m["factors"]), **{f"inside ways, {s}": a for s, a in inside_patterns(y[use], p[use], H[use]).items()},
                                                ">30 observed over expected": ratio, "mean distance of the logarithm of that ratio from 0": float(np.mean([abs(np.log(max(r, 0.01))) for r in ratio.values()]))}
        out[f"fold {f.number}"] = found
    return out


def levels(data):
    """Log odds of >30 and of <30 against NO of each pattern, relative to everybody."""
    n = data.level[-1].astype(float) + COLUMN_CAUTION
    t = np.log(n / n.sum(1, keepdims=True)) - np.log(n.sum(0) / n.sum())
    return np.column_stack([t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]])
