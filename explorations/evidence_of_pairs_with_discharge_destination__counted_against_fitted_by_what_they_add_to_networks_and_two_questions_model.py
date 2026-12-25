"""Do fitted combinations of values with the discharge destination add as much to the networks and the two questions model as counted evidence of the same pairs?"""
import numpy as np

from common.data import CLASSES
from common.folds import outer_folds
from common.predictions import load
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_plus_one_hot_combinations_of_values_with_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as onehot
from explorations.pairs_of_columns__medical_against_recording_by_what_they_add_to_networks_and_two_questions_model import CAUTION, ORDER, joined, numbers
from explorations.pairs_with_the_discharge_destination__by_which_destinations_and_companion_columns_add_to_networks_and_two_questions_model import held_out

NAME = "evidence_of_pairs_with_discharge_destination__counted_against_fitted_by_what_they_add_to_networks_and_two_questions_model"
MOTIVATED_BY = """The experiment with one-hot combinations of values with the discharge destination: fitted combinations reach 75% of what counted evidence gains for <30 when each model stands alone.
That does not show what is missing in the networks and the two questions model, which may already hold the part that both ways of learning share. Joining both with these partners separates
'the partners lack the combinations' from 'only counting finds something new', and decides whether giving the combinations to the partners is worth an experiment. Repairing the evidence inside
nursing homes was the alternative, but it concerns one destination only."""
MODE = "FOCUS"
QUESTION = """Joined with the networks and the two questions model, (1) do fitted combinations gain at least three quarters of what counted evidence of the same pairs gains for <30? Then the partners
only lack the combinations. If they gain less than half, the way of learning matters in itself. (2) Does either add something once the other is already there? (3) Which step between fitting and counting
brings the difference: one learned weight per pair, or fitting each combination separately?"""
USES = ["multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 6

JOINT = [1e-2, 3e-3]             # the two penalties that the experiment chose in its folds
ALONE = [1e-2, 1e-3, 3e-4, 1e-4, 3e-5]    # pull of separately fitted combinations; the best on training rows, with evidence of other patients, is used


def explore(X, y):
    partners = [load(name).loc[X.index, [f"score {c}" for c in CLASSES]].to_numpy(float) for name in USES]
    gains, single, chosen, settled = {}, {}, [], []
    for t, v in outer_folds(X, y):
        b, real = y.iloc[t].to_numpy(), y.iloc[v].to_numpy()
        data = onehot.ready(X.iloc[t], y.iloc[t])
        cells, k, groups, m = data["combinations"], data["k"], data["groups"], data["E"].shape[1]
        codes, new = data["codes"], data["encoder"](X.iloc[v])
        data["screen"] = {CAUTION: (None, cells.pairs)}
        E, V = bayes.with_pairs(data, CAUTION), bayes.with_pairs(data, CAUTION, new)
        A, N, D, S = cells(codes), cells(new), data["E"].astype(float), V[:, :m]
        at, at_new = onehot.places(cells, codes), onehot.places(cells, new)
        inner, outer = [p[t] for p in partners], [p[v] for p in partners]
        base = numbers(real, joined(b, inner, outer))
        gains.setdefault("partners alone, not a gain", []).append(base)
        models, apart = {}, [onehot.without_group(data, g) for g in range(groups.max() + 1)]

        def weighed(pairs, pairs_new):
            """One weight per column and per pair, as for counted evidence: predictions for the training rows from models without their group, and for new rows."""
            e = np.concatenate([data["E"], pairs], axis=1).astype(np.float32)
            w, bias, unseen = held_out(e, k, m, groups)
            return unseen, bayes.scores_of(np.concatenate([S, pairs_new], axis=1).astype(np.float32), w, bias).astype(float)

        models["no pairs"] = weighed(E[:, m:m], V[:, m:m])
        models["counted"] = weighed(E[:, m:], V[:, m:])
        for penalty in JOINT:
            unseen, parts = np.zeros((len(k), 3)), np.zeros((*at.shape, 3), dtype=np.float32)
            for g in range(groups.max() + 1):
                rest = groups != g
                own, start, bias = apart[g]
                w, ok = onehot.train(own[rest], A[rest], k[rest], penalty, onehot.start_of(None, start, bias, cells.width))
                unseen[~rest] = onehot.scores(D[~rest], A[~rest], w)
                parts[~rest] = onehot.contributions(w[m + 2:].reshape(-1, 3), at[~rest])
                settled.append(ok)
            w, ok = onehot.train(D, A, k, penalty, onehot.start_of(None, data["w"], data["bias"], cells.width))
            settled.append(ok)
            models[f"fitted together, penalty {penalty}"] = unseen, onehot.scores(S, N, w)
            models[f"fitted together, penalty {penalty}, then one weight per pair"] = weighed(parts, onehot.contributions(w[m + 2:].reshape(-1, 3), at_new))
        offset, tried = np.einsum("njk,j->nk", D, data["w"]) + data["bias"], {}
        for pull in ALONE:
            parts = np.zeros((*at.shape, 3), dtype=np.float32)
            for g in range(groups.max() + 1):
                rest, (own, w, bias) = groups != g, apart[g]
                before = np.einsum("njk,j->nk", own, w) + bias
                parts[~rest] = onehot.contributions(onehot.fitted_alone(at[rest], cells.width, before[rest], k[rest], pull * rest.sum())[0], at[~rest])
            tried[pull] = weighed(parts, onehot.contributions(onehot.fitted_alone(at, cells.width, offset, k, pull * len(k))[0], at_new))
        inside = {pull: numbers(b, p[0])[2] for pull, p in tried.items()}
        best = max(inside, key=inside.get)
        chosen.append({"pull": best, "ROC-AUC <30 on training rows, models without their group": {str(p): s for p, s in inside.items()}})
        models["fitted separately, then one weight per pair"] = tried[best]

        for name, (unseen, there) in models.items():
            single.setdefault(name, []).append(numbers(real, there))
            gains.setdefault(name, []).append(numbers(real, joined(b, [*inner, unseen], [*outer, there])) - base)
        for name in list(models)[2:]:
            a, c = models["counted"], models[name]
            gains.setdefault(f"counted and also {name}", []).append(numbers(real, joined(b, [*inner, a[0], c[0]], [*outer, a[1], c[1]])) - base)

    def table(rows):
        return {n: {q: [np.mean([r[i] for r in f]), [r[i] for r in f]] for i, q in enumerate(ORDER)} for n, f in rows.items()}

    return {"gain over the partners: average, folds": table(gains), "alone, not joined: average, folds": table(single), "pull": chosen, "all fits converged": all(settled)}
