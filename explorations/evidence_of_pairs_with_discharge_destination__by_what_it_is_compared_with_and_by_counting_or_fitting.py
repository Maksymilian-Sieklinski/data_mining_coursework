"""Counting and fitting a combination differ in two ways: what its patients are compared with, and how few rows are treated. Which of the two gives counted evidence its extra value?"""
import numpy as np

from common.data import CLASSES
from common.folds import outer_folds
from common.predictions import load
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_plus_one_hot_combinations_of_values_with_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as onehot
from explorations.pairs_of_columns__medical_against_recording_by_what_they_add_to_networks_and_two_questions_model import ORDER, PENALTY, joined, numbers
from explorations.pairs_with_the_discharge_destination__by_which_destinations_and_companion_columns_add_to_networks_and_two_questions_model import held_out

NAME = "evidence_of_pairs_with_discharge_destination__by_what_it_is_compared_with_and_by_counting_or_fitting"
MOTIVATED_BY = """evidence_of_pairs_with_discharge_destination__counted_against_fitted_by_what_they_add_to_networks_and_two_questions_model: joined with the networks and the two questions model, combinations fitted
together give at most +0.0008 for <30 and combinations fitted separately +0.0011, against +0.0022 for counting. So the partners do not only lack the combinations, and separate fitting with one weight per pair
explains only a part. Two differences between separate fitting and counting are left, and they can be exchanged one at a time. Giving the combinations to the two questions model as inputs was the
alternative, but fitted combinations have just been shown to add little."""
MODE = "FOCUS"
QUESTION = """Naive Bayes compares the patients of a combination with what the two values alone predict. A fitted weight compares them with what all columns predict. Naive Bayes also takes a logarithm of cautious
counts, while a fitted weight is pulled by a penalty. With one weight per pair in every case, does the advantage of counting for <30 follow the comparison (then counting against the whole model loses it and fitting
against the two values gains it), or the way of estimating (then it stays with the counts whatever they are compared with)?"""
USES = ["multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 6

CAUTIONS = [3, 10, 30, 100]
PULLS = [1e-3, 1e-4, 3e-5, 1e-5]       # per row; the previous exploration chose the weakest of its range, 0.0003


def explore(X, y):
    partners = [load(name).loc[X.index, [f"score {c}" for c in CLASSES]].to_numpy(float) for name in USES]
    gains, single, chosen, alike = {}, {}, [], {}
    for t, v in outer_folds(X, y):
        b, real = y.iloc[t].to_numpy(), y.iloc[v].to_numpy()
        data = onehot.ready(X.iloc[t], y.iloc[t])
        cells, k, groups, m = data["combinations"], data["k"], data["groups"], data["E"].shape[1]
        codes, new, hot = data["codes"], data["encoder"](X.iloc[v]), np.eye(3)[data["k"]]
        at, at_new = onehot.places(cells, codes), onehot.places(cells, new)
        D, S = data["E"].astype(float), bayes.column_evidence(codes, k, data["encoder"].sizes, new)
        inner, outer = [p[t] for p in partners], [p[v] for p in partners]
        base = numbers(real, joined(b, inner, outer))
        prior = np.log(hot.mean(0))
        # Scores of the single columns: for all training rows, and for the rows outside each group, counted without that group.
        columns = {None: (D, data["w"], data["bias"]), **{g: onehot.without_group(data, g) for g in range(groups.max() + 1)}}
        # The score that each combination is compared with: from its own two columns only, or from the whole model of single columns.
        two_values = {g: [E[:, i] + E[:, j] + prior for i, j in cells.pairs] for g, (E, _, _) in columns.items()}
        whole = {g: [np.einsum("njk,j->nk", E, w) + bias] * len(cells.pairs) for g, (E, w, bias) in columns.items()}
        against = {"its two values": two_values, "the whole model": whole}

        def count(rest, offsets, caution):
            W = np.zeros((cells.width, 3))
            for n, offset in enumerate(offsets):
                a, p = at[rest, n], bayes.softmax(offset[rest])
                for c in range(3):
                    W[:, c] += np.log(np.bincount(a, hot[rest, c], cells.width) + caution) - np.log(np.bincount(a, p[:, c], cells.width) + caution)
            return W - W.mean(1, keepdims=True)

        def fitted(rest, offsets, pull):
            return sum(onehot.fitted_alone(at[rest][:, [n]], cells.width, o[rest], k[rest], pull * rest.sum())[0] for n, o in enumerate(offsets))

        def evidence(way, offsets, setting):
            """For the training rows from the other groups, for new rows from all training rows."""
            parts = np.zeros((*at.shape, 3), dtype=np.float32)
            for g in range(groups.max() + 1):
                parts[groups == g] = onehot.contributions(way(groups != g, offsets[g], setting), at[groups == g])
            return parts, onehot.contributions(way(np.ones(len(k), bool), offsets[None], setting), at_new)

        def naive(caution):
            data["screen"] = {caution: (None, cells.pairs)}
            return bayes.with_pairs(data, caution)[:, m:], bayes.with_pairs(data, caution, new)[:, m:]

        options = {"naive Bayes": {c: naive(c) for c in CAUTIONS}}
        for name, offsets in against.items():
            options[f"counted against {name}"] = {c: evidence(count, offsets, c) for c in CAUTIONS}
            options[f"fitted against {name}"] = {r: evidence(fitted, offsets, r) for r in PULLS}
        picked, models = {}, {}
        for name, tried in options.items():
            inside = {}
            for s, (parts, _) in tried.items():
                e = np.concatenate([data["E"], parts], axis=1)
                w, bias, _ = bayes.fit_weights(e, k, m, PENALTY)
                inside[s] = numbers(b, bayes.scores_of(e, w, bias).astype(float))[2]
            best = max(inside, key=inside.get)
            picked[name] = {"setting": best, "ROC-AUC <30, training rows, evidence of other patients": {str(s): a for s, a in inside.items()}}
            parts, there = tried[best]
            w, bias, unseen = held_out(np.concatenate([data["E"], parts], axis=1), k, m, groups)
            models[name] = unseen, bayes.scores_of(np.concatenate([S, there], axis=1).astype(np.float32), w, bias).astype(float)
            picked[name]["average weight of a pair"] = float(w[m:].mean())
        chosen.append(picked)
        # How alike is the evidence for <30 to that of naive Bayes, over all validation patients and pairs?
        reference = options["naive Bayes"][picked["naive Bayes"]["setting"]][1][:, :, 2].ravel()
        for name in options:
            alike.setdefault(name, []).append(np.corrcoef(reference, options[name][picked[name]["setting"]][1][:, :, 2].ravel())[0, 1])
        for name, (unseen, there) in models.items():
            single.setdefault(name, []).append(numbers(real, there))
            gains.setdefault(name, []).append(numbers(real, joined(b, [*inner, unseen], [*outer, there])) - base)

    def table(rows):
        return {n: {q: [np.mean([r[i] for r in f]), [r[i] for r in f]] for i, q in enumerate(ORDER)} for n, f in rows.items()}

    return {"gain over the partners: average, folds": table(gains), "alone, not joined: average, folds": table(single), "chosen": chosen,
            "correlation of the evidence for <30 with that of naive Bayes": alike}
