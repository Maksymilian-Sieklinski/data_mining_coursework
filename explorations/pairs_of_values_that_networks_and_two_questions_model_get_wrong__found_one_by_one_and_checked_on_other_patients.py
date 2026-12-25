"""Which pairs of VALUES do the joined networks and two questions model get wrong? Found one after another on training rows, beyond what chance gives, and judged on validation patients."""
import numpy as np
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, outer_folds
from common.predictions import load
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from explorations.pairs_of_columns__medical_against_recording_by_what_they_add_to_networks_and_two_questions_model import RECORDING, joined, numbers

NAME = "pairs_of_values_that_networks_and_two_questions_model_get_wrong__found_one_by_one_and_checked_on_other_patients"
MOTIVATED_BY = """pairs_with_the_discharge_destination__by_which_destinations_and_companion_columns_add_to_networks_and_two_questions_model: four pairs of the destination with
diagnoses give half of the gain of all destination pairs for <30, and half is lost without the 4% of patients sent to other hospitals or institutions. So the
gain may sit in a few pairs of values. Naming them is more useful than another split by columns, because only values can be read as medicine or as recording."""
MODE = "FOCUS"
QUESTION = """(1) Which pairs of values have clearly more or fewer <30 patients (or returning patients) than the joined networks and two questions model
expect, more than chance gives among all pairs searched? (2) Are they medical, about recording, or both? (3) Does the error repeat on patients not used to find
it? (4) How much of the gain of naive Bayes with pairs do these few pairs of values give when only they are corrected?"""
USES = ["multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 6

LEAST_ROWS, DRAWS, MOST = 30, 10, 60
CAUTION = 10                    # rows added to the seen and the expected count, as in naive Bayes with pairs
# Values that say only that something was not recorded, or not in a usable way.
EMPTY = {"payer_code": "?", "medical_specialty": "?", "weight": "?", "race": "?", "diag_1": "?", "diag_2": "?", "diag_3": "?",
         "admission_type_id": "5 6 8", "admission_source_id": "9 15 17 20 21", "discharge_disposition_id": "18 25 26"}


class Cells:
    """Every value (i = i) and every pair of values, numbered; sums over the rows of each are fast."""

    def __init__(self, codes, sizes):
        used = [j for j in range(len(sizes)) if len(np.unique(codes[:, j])) > 1]
        self.pairs, self.sizes = [(i, j) for i in used for j in used if i <= j], sizes
        self.numbers = [self.place(codes, q) for q in self.pairs]
        self.rows = [self.total(p, None, q) for p, q in zip(self.numbers, self.pairs)]

    def place(self, codes, pair):
        return codes[:, pair[0]] * self.sizes[pair[1]] + codes[:, pair[1]]

    def total(self, place, weight, pair):
        return np.bincount(place, weight, minlength=self.sizes[pair[0]] * self.sizes[pair[1]])

    def z(self, target, p):
        """Observed minus expected number of patients of the class, in standard errors, for every cell with enough rows."""
        out, difference, variance = [], target - p, p * (1 - p)
        for place, rows, q in zip(self.numbers, self.rows, self.pairs):
            v = self.total(place, variance, q)
            out.append(np.where((rows >= LEAST_ROWS) & (v > 1), self.total(place, difference, q) / np.sqrt(np.maximum(v, 1)), 0))
        return out


def strongest(z):
    q = max(range(len(z)), key=lambda i: np.abs(z[i]).max())
    return q, int(np.abs(z[q]).argmax())


def shifted(p, rows, factor):
    p = p.copy()
    odds = p[rows] / (1 - p[rows]) * factor
    p[rows] = odds / (1 + odds)
    return p


def explore(X, y):
    partners = [load(name).loc[X.index, [f"score {c}" for c in CLASSES]].to_numpy(float) for name in USES]
    found, summary = {"<30": {}, "returning": {}}, {"<30": [], "returning": []}
    rng = np.random.default_rng(SEED)
    for t, v in outer_folds(X, y):
        encoder = bayes.Categories(X.iloc[t], bayes.MERGE_BELOW)
        codes, new, columns = encoder(X.iloc[t]), encoder(X.iloc[v]), encoder.columns
        names = {c: {i: value for value, i in m.items()} for c, m in encoder.maps.items()}
        cells, b, real = Cells(codes, encoder.sizes), y.iloc[t].to_numpy(), y.iloc[v].to_numpy()
        inner, outer = [p[t] for p in partners], [p[v] for p in partners]
        P, V = joined(b, inner, inner), joined(b, inner, outer)
        base = numbers(real, V)

        def value(c, code):
            name = columns[c]
            if name in encoder.edges:
                e = encoder.edges[name]
                return f"{name} {'above ' + str(e[code - 1]) if code == len(e) else ('up to ' if code == 0 or e[code] - e[code - 1] > 1 else '') + str(e[code])}"
            return f"{name} {names[name].get(code, 'rare value')}"

        def kind(c, code):
            name = columns[c]
            if name in EMPTY and names[name].get(code) in EMPTY[name].split():
                return "not recorded"
            return "recording" if name in RECORDING else "medical"

        for question in found:
            target, target_new = ((b == "<30"), (real == "<30")) if question == "<30" else ((b != "NO"), (real != "NO"))
            p, q = (P[:, 2], V[:, 2]) if question == "<30" else (1 - P[:, 0], 1 - V[:, 0])
            before = roc_auc_score(target_new, q)
            chance = [cells.z((rng.random(len(p)) < p).astype(float), p) for _ in range(DRAWS)]
            limit = max(np.abs(np.concatenate(z)).max() for z in chance)
            first = np.abs(np.concatenate(cells.z(target, p)))
            facts = {"largest |z| in any draw": limit, "largest |z|, real classes": first.max(),
                     "|z| above 4: real, average draw": [int((first > 4).sum()), np.mean([(np.abs(np.concatenate(z)) > 4).sum() for z in chance])]}
            gains, groups, start, start_new = [], {}, p, q
            for step in range(MOST):
                z = cells.z(target, p)
                c, cell = strongest(z)
                if abs(z[c][cell]) <= limit:
                    break
                (i, j), rows = cells.pairs[c], cells.numbers[c] == cell
                there = cells.place(new, (i, j)) == cell
                x, w = divmod(cell, encoder.sizes[j])
                parts = [(i, x)] if i == j else [(i, x), (j, w)]
                label, kinds = " & ".join(value(*a) for a in parts), " & ".join(sorted(kind(*a) for a in parts))
                found[question].setdefault(label, []).append(
                    [kinds, step + 1, z[c][cell], int(rows.sum()), target[rows].mean(), start[rows].mean(), int(there.sum()), int(target_new[there].sum()), start_new[there].sum()])
                factor = (target[rows].sum() + CAUTION) / (p[rows].sum() + CAUTION)
                p, q = shifted(p, rows, factor), shifted(q, there, factor)
                groups.setdefault(kinds, []).append((there, factor))
                gains.append(roc_auc_score(target_new, q) - before)
            facts["gain in ROC-AUC after 1, 2, 3 ... corrections"] = gains
            facts["validation patients inside a corrected pair of values"] = float(np.any([r for g in groups.values() for r, _ in g], axis=0).mean()) if groups else 0
            facts["gain when only these kinds are corrected: number, gain"] = {}
            for name, members in groups.items():
                q = start_new
                for there, factor in members:
                    q = shifted(q, there, factor)
                facts["gain when only these kinds are corrected: number, gain"][name] = [len(members), roc_auc_score(target_new, q) - before]
            summary[question].append(facts)
    tables = {}
    for question, all_found in found.items():
        tables[question] = {label: {"kind": rows[0][0], "folds": len(rows), "z in training": np.mean([r[2] for r in rows]), "training rows": np.mean([r[3] for r in rows]),
                                    "training share, expected": [np.mean([r[4] for r in rows]), np.mean([r[5] for r in rows])],
                                    "validation, all folds that found it: rows, seen, expected": [sum(r[6] for r in rows), sum(r[7] for r in rows), sum(r[8] for r in rows)]}
                            for label, rows in sorted(all_found.items(), key=lambda a: (-len(a[1]), -abs(np.mean([r[2] for r in a[1]]))))}
        every = [r for rows in all_found.values() for r in rows]
        tables[question + ", all found together"] = {name: {"found": len(rows), "seen minus expected as a share of the training error: 1 = repeats fully": sum(np.sign(r[2]) * (r[7] - r[8]) for r in rows) / max(sum(np.sign(r[2]) * (r[4] - r[5]) * r[6] for r in rows), 1e-9),
                                                              "same direction in validation": float(np.mean([np.sign(r[2]) * (r[7] - r[8]) > 0 for r in rows]))}
                                                       for name, rows in (("everything", every), *((g, [r for r in every if r[0] == g]) for g in sorted({r[0] for r in every}))) if rows}
    return {"by fold": summary, "tables": tables}
