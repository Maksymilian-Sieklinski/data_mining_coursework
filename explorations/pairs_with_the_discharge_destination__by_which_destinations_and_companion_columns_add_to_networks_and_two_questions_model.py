"""Pairs with the discharge destination carry most of what naive Bayes adds for <30. For which destinations, with which other columns, with how many rows behind them?"""
import numpy as np
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import outer_folds
from common.predictions import load
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from explorations.pairs_of_columns__medical_against_recording_by_what_they_add_to_networks_and_two_questions_model import CAUTION, ORDER, PENALTY, RECORDING, joined, numbers

NAME = "pairs_with_the_discharge_destination__by_which_destinations_and_companion_columns_add_to_networks_and_two_questions_model"
MOTIVATED_BY = """pairs_of_columns__medical_against_recording_by_what_they_add_to_networks_and_two_questions_model: without the about 30 pairs that contain the
discharge destination, the gain for <30 falls from +0.0029 to +0.0004, while no other column costs more than about 0.0012, and pairs about
recording alone add nothing for <30. The two questions model already corrects its weights by kind of destination, so it is surprising that something is left.
This is more useful than studying the recording pairs, which help only NO and >30."""
MODE = "FOCUS"
QUESTION = """(1) Do the pairs with the destination alone give the gain for <30? (2) For patients of which destinations: does it come from patients who died or
went to a hospice, who cannot return, or from destinations where care goes on? (3) Which companion columns matter: history, diagnoses, amount of
care, person, diabetes medicines, or recording? (4) Does the evidence move whole destinations up or down, or reorder patients inside each?
(5) How many training rows stand behind the combinations that matter?"""
USES = ["multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 8

DESTINATION = "discharge_disposition_id"
PLACES = {"home": "1", "home with care": "6 8", "nursing home": "3 4 15 24", "rehabilitation": "22", "died or hospice": "11 13 14 19 20 21",
          "another hospital or institution": "2 5 9 10 23 27 28 29 30", "not recorded": "18 25 26", "other": "7 12 16 17"}
COMPANIONS = {"history": "number_inpatient number_emergency number_outpatient", "diagnoses": "diag_1 diag_2 diag_3 number_diagnoses",
              "amount of care": "time_in_hospital num_lab_procedures num_procedures num_medications", "person": "age race gender",
              "recording": " ".join(sorted(RECORDING))}
ROWS_BEHIND = {"under 100 rows": (0, 100), "100 to 999 rows": (100, 1000), "1,000 rows or more": (1000, 10 ** 9)}


def place_of(X):
    code = {c: name for name, codes in PLACES.items() for c in codes.split()}
    return X[DESTINATION].map(code).fillna("other").to_numpy()


def companion(name):
    return next((g for g, names in COMPANIONS.items() if name in names.split()), "diabetes medicines and tests")


def rows_behind(codes, sizes, pairs, new):
    """How many training rows have the same two values, for each row and pair."""
    return np.column_stack([np.bincount(codes[:, i] * sizes[j] + codes[:, j], minlength=sizes[i] * sizes[j])[new[:, i] * sizes[j] + new[:, j]] for i, j in pairs])


def held_out(e, k, m, groups):
    """Weights from all training rows, and scores of the training rows with weights learned without their own group."""
    w, bias, _ = bayes.fit_weights(e, k, m, PENALTY)
    unseen, start = np.zeros((len(k), 3)), np.r_[w, bias[1:] - bias[0]]
    for g in range(groups.max() + 1):
        rest = groups != g
        wg, bg, _ = bayes.fit_weights(e[rest], k[rest], m, PENALTY, start)
        unseen[~rest] = bayes.scores_of(e[~rest], wg, bg)
    return w, bias, unseen


def explore(X, y):
    partners = [load(name).loc[X.index, [f"score {c}" for c in CLASSES]].to_numpy(float) for name in USES]
    gains, counts, inside, facts = {}, {}, {}, {}
    for t, v in outer_folds(X, y):
        A, b, V, real = X.iloc[t], y.iloc[t], X.iloc[v], y.iloc[v].to_numpy()
        data = bayes.prepare(A, b, [CAUTION])
        z, columns, sizes = data["screen"][CAUTION][0], data["encoder"].columns, data["encoder"].sizes
        k, groups, m, codes = data["k"], data["groups"], data["E"].shape[1], data["codes"]
        pairs = [q for q in z if DESTINATION in (columns[q[0]], columns[q[1]])]
        data["screen"][CAUTION] = (z, pairs)
        new_codes = data["encoder"](V)
        E, N = bayes.with_pairs(data, CAUTION), bayes.with_pairs(data, CAUTION, new_codes)
        kinds = [companion(next(columns[c] for c in q if columns[c] != DESTINATION)) for q in pairs]
        here, there = place_of(A), place_of(V)
        few, few_new = (rows_behind(codes, sizes, pairs, c) for c in (codes, new_codes))
        inner, outer = [p[t] for p in partners], [p[v] for p in partners]
        p0 = joined(b.to_numpy(), inner, outer)
        base = numbers(real, p0)

        def run(name, a, n, count, keep=False):
            """a and n are the evidence of the pairs for the training and the validation rows."""
            e, f = (np.concatenate([M[:, :m], extra], axis=1) for M, extra in ((E, a), (N, n)))
            w, bias, unseen = held_out(e, k, m, groups)
            p = joined(b.to_numpy(), [*inner, unseen], [*outer, bayes.scores_of(f, w, bias).astype(float)])
            gains.setdefault(name, []).append(numbers(real, p) - base)
            counts.setdefault(name, []).append(count)
            return p

        a, n = E[:, m:], N[:, m:]
        p1 = run("all pairs with the destination", a, n, len(pairs))
        for name in PLACES:
            for label, i, j in (("only for", here == name, there == name), ("not for", here != name, there != name)):
                run(f"{label} patients: {name}", a * i[:, None, None], n * j[:, None, None], int((there == name).sum()))
            rows = there == name
            if 5 <= (real[rows] == "<30").sum() < rows.sum():
                late = rows & (real != "NO")
                found = [roc_auc_score(real[rows] == "<30", p[rows, 2]) for p in (p0, p1)]
                when = [roc_auc_score(real[late] == "<30", p[late, 2] / p[late, 1]) for p in (p0, p1)] if (real[late] == ">30").sum() > 4 else [np.nan] * 2
                inside.setdefault(name, []).append([rows.sum(), (real[rows] == "<30").mean(), p0[rows, 2].mean(), p1[rows, 2].mean(), found[0], found[1] - found[0], when[0], when[1] - when[0]])
        for name in sorted(set(kinds)):
            own = np.array([g == name for g in kinds])
            run(f"only with companion: {name}", a[:, own], n[:, own], int(own.sum()))
            run(f"without companion: {name}", a[:, ~own], n[:, ~own], int((~own).sum()))
        for name, (low, high) in ROWS_BEHIND.items():
            i, j = (few >= low) & (few < high), (few_new >= low) & (few_new < high)
            facts.setdefault("share of the patient-and-pair entries: " + name, []).append(j.mean())
            run(f"only combinations with {name}", a * i[:, :, None], n * j[:, :, None], len(pairs))
            run(f"without combinations with {name}", a * ~i[:, :, None], n * ~j[:, :, None], len(pairs))
        # The same shift for everybody sent to one destination, or only what differs between patients sent there.
        level, level_new = np.zeros_like(a), np.zeros_like(n)
        c = columns.index(DESTINATION)
        for value in np.unique(codes[:, c]):
            i, j = codes[:, c] == value, new_codes[:, c] == value
            level[i] = level_new[j] = a[i].mean(0)
        run("only the average of each destination", level, level_new, len(pairs))
        run("only differences inside each destination", a - level, n - level_new, len(pairs))
    return {"gain over the partners: average, folds": {name: {"pairs": counts[name], **{q: [np.mean([r[i] for r in rows]), [r[i] for r in rows]]
                                                       for i, q in enumerate(ORDER)}} for name, rows in gains.items()},
            "inside each destination: rows, share of <30, predicted share before and after, ROC-AUC <30 before, gain, <30 against >30 before, gain": {
                name: {"average": np.nanmean(rows, axis=0), "folds": rows} for name, rows in inside.items()},
            "facts": facts}
