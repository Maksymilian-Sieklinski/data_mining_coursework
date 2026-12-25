"""The two questions model, whose inputs also contain the counted evidence of every pair with the discharge destination: one number, and so one weight, per pair and question."""
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as counted
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_plus_one_hot_combinations_of_values_with_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as onehot
from experiments import logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as questions
from explorations.pairs_of_columns__medical_against_recording_by_what_they_add_to_networks_and_two_questions_model import joined, numbers
from explorations.pairs_with_the_discharge_destination__by_which_destinations_and_companion_columns_add_to_networks_and_two_questions_model import held_out, place_of

NAME = "logistic_regression_for_returning_then_logistic_regression_for_early_return__corrections_by_destination_administrative_products_and_evidence_of_pairs_with_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """evidence_of_pairs_with_discharge_destination__by_what_it_is_compared_with_and_by_counting_or_fitting: lightly shrunk evidence with one weight per pair is what helps, counted or fitted. The two
questions model has corrections by destination, but gives each its own weight under one common penalty. In naive_bayes_then_multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled_plus_evidence_of_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs,
networks that received such evidence still needed naive Bayes for half of its gain, perhaps because they give it 600 x 256 weights. A model that gives it one weight per pair tests this. Repairing the
evidence inside nursing homes was the alternative, but it touches one destination and not the question of the direction."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same two questions model without the evidence on every fold.
Why: the model lacks only the form of this knowledge: one number per pair whose reliability can be learned from all its combinations together. Its corrections have to learn each combination of a value with a
destination from its own rows, under one common penalty.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if one-hot combinations of the same pairs, given to the same model, reach three quarters of the gain or more, or if joining the
model with naive Bayes with the same pairs still gains a quarter or more of what it gains with the model without the evidence."""
COMPARE_TO = ["logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 4, 5, 7]
MEMORY_GB = 6

CAUTION = 10
PER_ROW = [1e-2, 3e-3, 1e-3]      # explain: penalties of the one-hot combinations


class Evidence:
    """For a question answered yes or no: log of (seen + caution) / (expected if independent within the answer + caution), yes minus no."""

    def fit(self, X, answer, rows):
        self.encoder = bayes.Categories(X, bayes.MERGE_BELOW)
        self.codes, self.answer, self.rows = self.encoder(X), answer, rows
        self.pairs = counted.pairs_with({"encoder": self.encoder, "codes": self.codes}, counted.HUB)
        return self

    def tables(self, use):
        out, sizes = [], self.encoder.sizes
        for i, j in self.pairs:
            t = 0
            for sign, a in ((1, True), (-1, False)):
                take = use & self.rows & (self.answer == a)
                seen = np.bincount(self.codes[take, i] * sizes[j] + self.codes[take, j], minlength=sizes[i] * sizes[j]).reshape(sizes[i], sizes[j])
                expected = seen.sum(1)[:, None] * seen.sum(0)[None] / max(seen.sum(), 1)
                t = t + sign * np.log((seen + CAUTION) / (expected + CAUTION))
            out.append(t)
        return out

    def look(self, tables, codes):
        return np.column_stack([t[codes[:, i], codes[:, j]] for t, (i, j) in zip(tables, self.pairs)])

    def of_training(self, splits):
        """Each row's evidence is counted without the rows of its own split."""
        out = np.zeros((len(self.codes), len(self.pairs)))
        for a, b in splits:
            use = np.zeros(len(self.codes), bool)
            use[a] = True
            out[b] = self.look(self.tables(use), self.codes[b])
        return out

    def of_new(self, X):
        return self.look(self.tables(np.ones(len(self.codes), bool)), self.encoder(X))


def learn(X, y, chosen, extra="evidence", per_row=None):
    """Both questions with settings that are already chosen. Returns a function: table -> probabilities of the three classes. Extra: evidence, one-hot combinations or none."""
    before, answer, kinds = questions.before, y.to_numpy(), questions.kind_of(X)
    columns, back, at = questions.make_columns(X), answer != "NO", questions.transferred(kinds)
    Z = sp.csr_matrix(columns.fit_transform(X))
    products = questions.pairs_of(columns, Z, back & at)
    splits = inner_splits(X, y)

    def base(q, Z, kinds):
        A = before.add(columns, Z, kinds, chosen[q][:2])
        return A if q == "whether" else questions.with_products(A, columns, Z, products, questions.transferred(kinds), chosen["freedom"])

    models, helpers = {}, {}
    if extra == "one-hot":
        encoder = bayes.Categories(X, bayes.MERGE_BELOW)
        codes = encoder(X)
        cells = onehot.Combinations(codes, encoder.sizes, counted.pairs_with({"encoder": encoder, "codes": codes}, counted.HUB))
    for q, target, rows in (("whether", back, np.ones(len(answer), bool)), ("when", answer == "<30", back)):
        A, C = base(q, Z, kinds), chosen[q][2]
        if extra == "evidence":
            helpers[q] = Evidence().fit(X, target, rows)
            A = sp.hstack([A, sp.csr_matrix(helpers[q].of_training(splits))], format="csr")
        elif extra == "one-hot":      # a multiplier s gives these columns the penalty 1 / (C s^2), here per_row times the rows
            helpers[q] = 1 / np.sqrt(C * per_row * rows.sum())
            A = sp.hstack([A, cells(codes) * helpers[q]], format="csr")
        models[q] = LogisticRegression(C=C, max_iter=3000).fit(A[rows], target[rows])

    def probabilities(N):
        there, V, out = questions.kind_of(N), sp.csr_matrix(columns.transform(N)), []
        for q in ("whether", "when"):
            B = base(q, V, there)
            if extra == "evidence":
                B = sp.hstack([B, sp.csr_matrix(helpers[q].of_new(N))], format="csr")
            elif extra == "one-hot":
                B = sp.hstack([B, cells(encoder(N)) * helpers[q]], format="csr")
            out.append(questions.chance(models[q], B))
        return questions.combine(*out)

    probabilities.models, probabilities.helpers = models, helpers
    probabilities.steps = {q: int(m.n_iter_.max()) for q, m in models.items()}
    return probabilities


def fit(X_train, y_train):
    parent = questions.fit(X_train, y_train)       # the compared model: all its choices stay as they are
    chosen = {"whether": parent["base"]["best"]["whether"], "when": (*parent["base"]["best"]["when"][:2], parent["C"]), "freedom": parent["freedom"]}
    unseen = np.zeros((len(y_train), 3))
    for a, b in inner_splits(X_train, y_train, 3):
        unseen[b] = learn(X_train.iloc[a], y_train.iloc[a], chosen)(X_train.iloc[b])
    factors, inner = questions.choose_factors(y_train.to_numpy(), unseen)
    return {"chosen": chosen, "factors": factors, "inner urgency": inner, "learned": learn(X_train, y_train, chosen)}


def predict(model, X):
    p = model["learned"](X)
    return questions.choose(p, model["factors"]), p


def explain(folds):
    out, saved = {}, [load(n)[[f"score {c}" for c in CLASSES]] for n in COMPARE_TO]
    order = ["ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30", "whether", "when", "log loss"]
    for f in folds:
        m, y, b, X = f.model, f.y_valid.to_numpy(), f.y_train.to_numpy(), f.X_train
        chosen, show = m["chosen"], lambda p: dict(zip(order, map(float, numbers(y, p))))
        mine, old = f.class_scores.astype(float), saved[0].loc[f.X_valid.index].to_numpy(float)
        found = {"chosen": {k: str(v) for k, v in chosen.items()}, "factors": m["factors"], "inner urgency": m["inner urgency"], "steps of the solver, limit 3000": m["learned"].steps,
                 "this model": show(mine), "without evidence": show(old), "without evidence, this script": show(learn(X, f.y_train, chosen, "none")(f.X_valid)),
                 "naive Bayes with the same pairs, saved": show(saved[1].loc[f.X_valid.index].to_numpy(float))}
        # The gain by question: this model's answer to one question with the old answer to the other.
        two = lambda p: (1 - p[:, 0], p[:, 2] / (p[:, 1] + p[:, 2] + 1e-15))
        (w1, t1), (w0, t0) = two(mine), two(old)
        found["evidence only in whether"], found["evidence only in when"] = show(questions.combine(w1, t0)), show(questions.combine(w0, t1))
        # First reason: the same pairs as one-hot combinations, each with its own weight.
        for r in PER_ROW:
            found[f"one-hot combinations instead, penalty {r} per row"] = show(learn(X, f.y_train, chosen, "one-hot", r)(f.X_valid))
        # Second reason: is naive Bayes still needed? Joined with the model with and without evidence, joining weights learned on patients that none of the parts saw.
        data = bayes.prepare(X, f.y_train, [])
        data["screen"] = {CAUTION: (None, counted.pairs_with(data, counted.HUB))}
        E, V = bayes.with_pairs(data, CAUTION), bayes.with_pairs(data, CAUTION, data["encoder"](f.X_valid))
        w, bias, nb = held_out(E, data["k"], data["E"].shape[1], data["groups"])
        nb_new, unseen = bayes.scores_of(V, w, bias).astype(float), {"evidence": np.zeros((len(b), 3)), "none": np.zeros((len(b), 3))}
        for g in range(data["groups"].max() + 1):
            here = data["groups"] == g
            for extra in unseen:
                unseen[extra][here] = learn(X[~here], f.y_train[~here], chosen, extra)(X[here])
        for extra, there, label in (("evidence", mine, "with evidence"), ("none", old, "without evidence")):
            found[f"{label}, joining weights only"] = show(joined(b, [unseen[extra]], [there]))
            found[f"{label}, joined with naive Bayes"] = show(joined(b, [unseen[extra], nb], [there, nb_new]))
        # Added after the first run, in which naive Bayes still brought 60% of its gain. Third reason: the rest is not about pairs, but about how naive Bayes sees single columns
        # (numbers cut into ranges, counted evidence). Rejected unless naive Bayes without any pair gains at least half of that rest when joined with the model with evidence.
        size = data["E"].shape[1]
        w, bias, plain = held_out(E[:, :size], data["k"], size, data["groups"])
        plain_new = bayes.scores_of(V[:, :size], w, bias).astype(float)
        for extra, there, label in (("evidence", mine, "with evidence"), ("none", old, "without evidence")):
            found[f"{label}, joined with naive Bayes without pairs"] = show(joined(b, [unseen[extra], plain], [there, plain_new]))
        found["with evidence, joined with the model without"] = show(joined(b, [unseen["evidence"], unseen["none"]], [mine, old]))
        places = place_of(f.X_valid)
        found["inside each destination: rows, <30, ROC-AUC <30 without evidence, gain"] = {
            name: [int(i.sum()), int((y[i] == "<30").sum()), float(roc_auc_score(y[i] == "<30", old[i, 2])), float(roc_auc_score(y[i] == "<30", mine[i, 2]) - roc_auc_score(y[i] == "<30", old[i, 2]))]
            for name in np.unique(places) for i in [places == name] if 5 <= (y[i] == "<30").sum() < i.sum()}
        for q, helper in m["learned"].helpers.items():
            names, hub = helper.encoder.columns, helper.encoder.columns.index(counted.HUB)
            w = m["learned"].models[q].coef_[0][-len(helper.pairs):]
            found[f"weights of pairs in {q}, largest"] = {names[i if j == hub else j]: float(v) for v, (i, j) in sorted(zip(w, helper.pairs), key=lambda a: -abs(a[0]))[:8]}
        out[f"fold {f.number}"] = found
    return out
