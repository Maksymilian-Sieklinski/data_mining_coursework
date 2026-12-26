"""Is it really the difference of patients inside a class that misleads EM? Places in which only the shares, or only the patients inside each class, come from the new way."""
import numpy as np

from common.data import CLASSES
from common.folds import SEED, inner_splits, outer_folds
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import losses
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of
from verifications.em_cannot_read_the_level_of_a_new_way_of_recording__by_gentler_em_fewer_columns_and_class_descriptions_free_to_change import SETS, em, norm, train

NAME = "em_reads_patients_who_differ_inside_a_class_as_other_shares__by_changing_only_the_shares_or_only_the_patients"
CONCLUSION = """EM fails on new ways of recording because patients of different ways differ even inside the same class, and EM reads this difference as other class shares. Other reasons would give the same failure: too few patients or classes that
overlap too much for shifts as small as the real ones (EM would then fail with old patients too), or administrative values the model never saw (EM would then work with medical columns only).
For every way, a model that never saw it judges four places of equal size, drawn class by class from training patients it did not see: (A) old patients, old shares; (B) old patients, shares of the way;
(C) patients of the way, old shares; (D) patients of the way, shares of the way. C against A changes only the patients inside the classes, and B against A only the shares.
IF THE REASON HOLDS: the error of EM is small in A and B (about 0.05, as in the artificial places of the researcher) and much larger in C and D, in most of the nine ways, also with medical columns only.
IF IT IS WRONG: the error in B is about as large as in D (overlap or too few patients), or C and D are fine once administrative columns are removed (unseen values).
Also: the movement from C to D shows whether EM still answers to the shares when the patients are the wrong ones. If it moves as far as the real change, EM's error is a constant offset for each way, not a loss of the signal."""
MEMORY_GB = 4
DRAWS, MOST = 5, 4000


def verify(X, y):
    t, G = y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy(), group_of(X)
    out = {}
    for number, (tr, _) in enumerate(outer_folds(X, y)):    # validation patients are never touched
        rng = np.random.default_rng(SEED + number)
        a, b = inner_splits(X.iloc[tr], y.iloc[tr], 3)[0]
        a, b = tr[a], tr[b]
        for g in [g for g in np.unique(G) if g != "other"]:
            fit, rest, own = a[G[a] != g], b[G[b] != g], tr[G[tr] == g]
            old, real = np.bincount(t[fit], minlength=3) / len(fit), np.bincount(t[own], minlength=3) / len(own)
            pools = {"old patients": rest, "patients of the way": own}
            most = min((t[r] == c).sum() / max(s[c], 1e-9) for r in pools.values() for s in (old, real) for c in range(3))
            n = int(min(MOST, 0.9 * most))
            if n < 30:
                continue
            for k in SETS:
                m = train(X.iloc[fit], y.iloc[fit], k)
                p = {who: m(X.iloc[r]) for who, r in pools.items()}
                store = out.setdefault(k, {}).setdefault(g, {})
                store.setdefault("patients in a place", []).append(n)
                store.setdefault("needed movement", []).append((real - old).tolist())
                for who, r in pools.items():
                    for what, s in (("old shares", old), ("shares of the way", real)):
                        for _ in range(DRAWS):
                            rows = np.concatenate([rng.choice(np.flatnonzero(t[r] == c), int(round(s[c] * n)), replace=False) for c in range(3)])
                            q, label = p[who][rows], t[r][rows]
                            truth, found = np.bincount(label, minlength=3) / len(label), em(q, old)[0]
                            note = store.setdefault(f"{who}, {what}", {})
                            note.setdefault("error of EM, average over classes", []).append(float(np.abs(found - truth).mean()))
                            note.setdefault("error of the plain average", []).append(float(np.abs(q.mean(axis=0) - truth).mean()))
                            note.setdefault("shares of EM", []).append(found.tolist())
                            note.setdefault("log loss of EM minus untouched", []).append(float((losses(norm(q * np.maximum(found, 1e-9) / old), label) - losses(q, label)).mean()))
    mean = {k: {g: {n: ({s: np.mean(w, axis=0).tolist() for s, w in v.items()} if isinstance(v, dict) else np.mean(v, axis=0).tolist()) for n, v in d.items()} for g, d in e.items()} for k, e in out.items()}
    places = [f"{who}, {what}" for who in ("old patients", "patients of the way") for what in ("old shares", "shares of the way")]
    short = {k: {**{w: {s: float(np.mean([d[w][s] for d in e.values()])) for s in ("error of EM, average over classes", "error of the plain average", "log loss of EM minus untouched")} for w in places},
                 "ways where EM errs more in C than in B": sum(d[places[2]]["error of EM, average over classes"] > d[places[1]]["error of EM, average over classes"] for d in e.values()), "ways": len(e),
                 "part of the change of shares that EM sees, old patients (B minus A)": answer(e, places[0], places[1]), "part of the change of shares that EM sees, patients of the way (D minus C)": answer(e, places[2], places[3])} for k, e in mean.items()}
    return {"average over the ways": short, "each way, average of folds and draws": mean}


def answer(e, first, second):
    """Slope of EM's movement on the real movement over ways and classes."""
    need = np.concatenate([d["needed movement"] for d in e.values()])
    move = np.concatenate([np.subtract(d[second]["shares of EM"], d[first]["shares of EM"]) for d in e.values()])
    return float(move @ need / (need @ need))
