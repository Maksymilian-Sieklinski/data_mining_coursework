"""The average prediction on a new way says the wrong thing about its level. Which guess that needs no outcomes is better: the old shares, medical columns alone, or EM held back?"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common.data import CLASSES
from common.folds import inner_splits, outer_folds
from common.scores import all_scores
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors
from explorations.class_shares_of_a_new_place_by_em__on_artificial_places_with_changed_shares_changed_outcomes_or_changed_patients import repairs, rescale
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import losses
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import MODELS, apply, group_of, train_one

NAME = "level_of_a_new_way_of_recording__from_old_shares_or_medical_columns_or_smoothed_em_on_ways_and_on_specialties"
MOTIVATED_BY = """`class_shares_of_a_new_way_of_recording_by_em__on_ways_never_seen_against_a_repair_learned_from_outcomes`: EM harms in all nine ways, and over the ways the average prediction of the model with all columns
moves away from the old shares in the wrong direction (correlation with the error of the level -0.54 for NO and -0.61 for >30). EM trusts this movement and enlarges it. If the movement is an accident of how unknown
administrative values are read, the right step is the opposite one: take it back. The model without administrative columns also has a better urgency on new ways (0.456 against 0.451). Trying EM on the
joined model was the alternative, but EM fails for a reason that no better model removes."""
MODE = "FOCUS"
QUESTION = """For the model with all columns on a way it never saw, class factors are set, from the way's training patients without outcomes, so that the average prediction becomes a target: the old shares, a point
between the old shares and its own average (the part kept is chosen on the other ways), or the average of a model that sees no administrative columns. A last variant is EM with additive smoothing towards the old shares, its
strength chosen on the other ways. Expected on ways of recording: the part kept is at most 0.5; the average from medical columns raises urgency on every fold and wins back at least a third of what two numbers learned
from outcomes win back; smoothed EM chooses so much smoothing that it changes nothing. Control, medical specialties left out of training in the same way: there patients really differ, so the part
kept is near 1, and the old shares raise the log loss on every fold. If the old shares help there as well, the reason (accident of administrative values) is wrong."""
MEMORY_GB = 6
KINDS = ("all columns", "no administrative columns")
KEEP = [-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
SMOOTH = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 1000.0]    # imagined patients with the old shares, per real patient
SPECIALTIES = ("InternalMedicine", "Emergency/Trauma", "Family/GeneralPractice", "Cardiology", "Surgery-General", "Nephrology", "Orthopedics", "Orthopedics-Reconstructive", "Radiologist")


def match(p, target):
    """Class factors that make the average of the rescaled predictions equal to the target shares."""
    f = np.ones(3)
    for _ in range(2000):
        step = target / rescale(p, f).mean(axis=0)
        f = f * step
        if np.abs(step - 1).max() < 1e-7:
            break
    return f / f[0]


def smoothed_em(p, old, strength, steps=3000):
    ratio, new = p / old, old.copy()
    for _ in range(steps):
        r = ratio * new
        after = ((r / r.sum(axis=1, keepdims=True)).mean(axis=0) + strength * old) / (1 + strength)
        if np.abs(after - new).max() < 1e-7:
            return after
        new = after
    return new


def towards(p, old, keep):
    target = np.maximum(old + keep * (p.mean(axis=0) - old), 0.01)
    return match(p, target / target.sum())


def explore(X, y):
    t, names = y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy(), np.array(CLASSES)
    specialty = X["medical_specialty"].to_numpy()
    sets = {"ways of recording": group_of(X), "medical specialties": np.where(np.isin(specialty, SPECIALTIES), specialty, "other")}
    whole, inside, chosen, curves = {}, {}, {}, {}
    for train, every in outer_folds(X, y):
        splits = inner_splits(X.iloc[train], y.iloc[train], 3)
        with ThreadPoolExecutor(2) as pool:
            jobs = {}
            for k in KINDS:
                jobs[k, "known"] = pool.submit(train_one, X.iloc[train], y.iloc[train], MODELS[k])
                for i, (a, _) in enumerate(splits):
                    jobs[k, i] = pool.submit(train_one, X.iloc[train[a]], y.iloc[train[a]], MODELS[k])
                for name, G in sets.items():
                    for g in np.unique(G):
                        if g != "other":
                            rows = train[G[train] != g]
                            jobs[k, name, g] = pool.submit(train_one, X.iloc[rows], y.iloc[rows], MODELS[k])
            models = {k: j.result() for k, j in jobs.items()}
        factors = {}
        for k in KINDS:
            P = np.zeros((len(train), 3))
            for i, (_, b) in enumerate(splits):
                P[b] = apply(models[k, i], X.iloc[train[b]])
            factors[k] = choose_factors(y.iloc[train], P)[0]

        for name, G in sets.items():
            ways, new = [g for g in np.unique(G) if g != "other"], every[G[every] != "other"]
            own, away, old, label = {}, {}, {}, {}
            for g in ways:
                r, rest = train[G[train] == g], train[G[train] != g]
                old[g], label[g] = np.bincount(t[rest], minlength=3) / len(rest), t[r]
                for k in KINDS:
                    own[k, g], away[k, g] = apply(models[k, name, g], X.iloc[r]), apply(models[k, name, g], X.iloc[new[G[new] == g]])
            full = KINDS[0]
            # Loss on the training patients of every way for each setting: a way's own outcomes are never used for its choice.
            keep_loss = {g: [losses(rescale(own[full, g], towards(own[full, g], old[g], a)), label[g]).sum() for a in KEEP] for g in ways}
            em_loss = {g: [losses(rescale(own[full, g], smoothed_em(own[full, g], old[g], s) / old[g]), label[g]).sum() for s in SMOOTH] for g in ways}
            tables = {"way known": apply(models[full, "known"], X.iloc[new]), "never seen, no administrative columns": np.zeros((len(new), 3))}
            hows = ("never seen", "level: old shares", "level: chosen part of the movement kept", "level: average from medical columns", "EM, chosen smoothing", "two numbers learned from outcomes")
            tables.update({h: np.zeros((len(new), 3)) for h in hows})
            for g in ways:
                s, p, q, others = G[new] == g, own[full, g], away[full, g], [h for h in ways if h != g]
                a = KEEP[int(np.argmin(np.sum([keep_loss[h] for h in others], axis=0)))]
                m = SMOOTH[int(np.argmin(np.sum([em_loss[h] for h in others], axis=0)))]
                chosen.setdefault(name, {}).setdefault(g, []).append([a, m])
                tables["never seen, no administrative columns"][s] = away[KINDS[1], g]
                f = repairs(p, label[g], old[g])["two numbers learned from outcomes"][0]
                for h, value in zip(hows, (q, rescale(q, towards(p, old[g], 0.0)), rescale(q, towards(p, old[g], a)), rescale(q, match(p, own[KINDS[1], g].mean(axis=0))),
                                           rescale(q, smoothed_em(p, old[g], m) / old[g]), f(q))):
                    tables[h][s] = value
                note = {"old shares": old[g], "real shares": np.bincount(label[g], minlength=3) / len(label[g]), "average, all columns": p.mean(axis=0), "average, medical columns": own[KINDS[1], g].mean(axis=0),
                        "validation patients": s.sum(), **{f"log loss, {h}": losses(v[s], t[new[s]]).mean() for h, v in tables.items()}}
                for n, v in note.items():
                    inside.setdefault(name, {}).setdefault(g, {}).setdefault(n, []).append(np.asarray(v, float).tolist())
            for h, p in tables.items():
                s = all_scores(names[t[new]], choose(p, factors[KINDS[1] if h.endswith("administrative columns") else full]), p)
                for n, v in {"log loss": float(losses(p, t[new]).mean()), **{n: s[n] for n in ("urgency", "F1 NO", "F1 >30", "F2 <30", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30")}}.items():
                    whole.setdefault(name, {}).setdefault(h, {}).setdefault(n, []).append(v)
            rows = sum(map(len, label.values()))
            curves.setdefault(name, {}).setdefault("part kept", []).append((np.sum(list(keep_loss.values()), axis=0) / rows).tolist())
            curves[name].setdefault("smoothing of EM", []).append((np.sum(list(em_loss.values()), axis=0) / rows).tolist())
    return {"scores, 5 folds": whole, "inside each group, average of 5 folds": {n: {g: {k: np.mean(v, axis=0).tolist() for k, v in d.items()} for g, d in e.items()} for n, e in inside.items()},
            "chosen [part kept, smoothing] in each fold": chosen, "tried": {"part kept": KEEP, "smoothing of EM": SMOOTH}, "log loss on training patients of the groups for each setting, 5 folds": curves}
