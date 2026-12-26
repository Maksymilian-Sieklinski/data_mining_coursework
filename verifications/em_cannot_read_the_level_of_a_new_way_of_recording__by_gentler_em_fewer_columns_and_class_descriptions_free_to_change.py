"""Is it EM that fails on new ways of recording, or only the way it was used? Many fairer uses of EM, chosen on other ways."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

from common.data import CLASSES
from common.folds import SEED, inner_splits, outer_folds
from common.scores import all_scores
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors, in_order, make_columns, new_classifier
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import EMPTY, losses
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of

NAME = "em_cannot_read_the_level_of_a_new_way_of_recording__by_gentler_em_fewer_columns_and_class_descriptions_free_to_change"
CONCLUSION = """EM for the class shares cannot tell the level of a new way of recording from its unlabelled patients on these data. Tested here: whether a fairer use of EM can. EM is given (1) few steps,
(2) softened probabilities, (3) models that see only medical columns, only earlier visits, or earlier visits and destination, (4) one question at a time (returning or not; early or not), (5) naive Bayes whose descriptions of
the classes may change with the new way, separately or by one shift common to all classes, which allows patients to differ inside a class, (6) only a part of its movement away from the old shares. The settings of
each family are chosen on the training patients of the OTHER groups. Every estimate of the shares is used on the logistic regression with all columns, by EM's formula or by setting the level (average prediction).
The fair opponent is setting the level to the old shares, which uses nothing about the new patients: EM held back towards the old shares would otherwise be praised for them.
IF THE CONCLUSION IS WRONG: at least one family beats both the untouched model and the old shares, in urgency and in log loss, on all 5 folds of the ways of recording, and its shares are closer to the real ones than the old shares are.
IF IT HOLDS: no family does; and even the variant that is best in hindsight is not clearly better than the old shares. The same is run on medical specialties and payer codes left out of training: if EM works there, the conclusion
is about ways of recording only and must not be written as one about these data or about EM."""
MEMORY_GB = 6
VISITS = ["number_inpatient", "number_emergency", "number_outpatient"]
SETS = ("all columns", "medical columns", "earlier visits and destination", "earlier visits")
SOFT, STEPS, KINDS = (0.25, 0.5, 1.0), (1, 3, 10, 100, 0), ("three classes", "returning or not", "early or not")    # 0 steps stands for the end of EM
CHANGE, NB_SOFT, NB_STEPS = ("fixed", "free, held by 1000 imagined patients", "free, held by 100 imagined patients", "one shift common to all classes"), (0.3, 1.0), (1, 5, 50)
KEEP = (0.5, 0.25)
CAP = 6000    # most patients of a group for naive Bayes and for the loss that chooses a setting; the EM of logistic regression uses all


def part(X, name):
    return {"all columns": lambda: X, "medical columns": lambda: X.drop(columns=list(EMPTY)), "earlier visits": lambda: X[VISITS],
            "earlier visits and destination": lambda: X[VISITS + ["discharge_disposition_id"]]}[name]()


def train(X, y, name):
    A = part(X, name)
    columns = make_columns(A) if any(A[c].dtype == object for c in A) else make_columns(A.assign(same="same"))
    extra = not any(A[c].dtype == object for c in A)
    m = new_classifier().set_params(C=0.03).fit(sp.csr_matrix(columns.fit_transform(A.assign(same="same") if extra else A)), y)
    return lambda V: in_order(m, sp.csr_matrix(columns.transform(part(V, name).assign(same="same") if extra else part(V, name))))


def norm(q):
    return q / q.sum(axis=1, keepdims=True)


def match(p, target):
    """Class factors that make the average of p equal to the target (Newton steps)."""
    target, b, l = np.maximum(target, 0.01), np.zeros(3), np.log(np.maximum(p, 1e-12))
    target = target / target.sum()
    for _ in range(60):
        q = np.exp(l + b - (l + b).max(axis=1, keepdims=True))
        q /= q.sum(axis=1, keepdims=True)
        gap = q.mean(axis=0) - target
        if np.abs(gap).max() < 1e-7:
            break
        H = np.diag(q.mean(axis=0)) - q.T @ q / len(q)
        b[1:] -= np.clip(np.linalg.solve(H[1:, 1:] + 1e-9 * np.eye(2), gap[1:]), -1, 1)
    return np.exp(b)


def em(p, old):
    """Shares after each number of steps; 0 is the maximum of the likelihood, where EM ends."""
    ratio, s, out = p / old, old.copy(), {}
    for i in range(1, max(STEPS) + 1):
        r = ratio * s
        s = (r / r.sum(axis=1, keepdims=True)).mean(axis=0)
        if i in STEPS:
            out[i] = s
    def loss(s):
        m = np.maximum(ratio @ s, 1e-12)
        return -np.log(m).mean(), -(ratio / m[:, None]).mean(axis=0)
    end = minimize(loss, s, jac=True, method="SLSQP", bounds=[(0, 1)] * len(old), constraints={"type": "eq", "fun": lambda s: s.sum() - 1, "jac": lambda s: np.ones(len(old))}, options={"ftol": 1e-12, "maxiter": 200}).x
    end = np.maximum(end, 0) / np.maximum(end, 0).sum()
    out[0] = end if loss(end)[0] <= loss(s)[0] else s
    return out


def shares_of_logistic(p, rest, old):
    """All uses of EM on one model: p are patients of the new group, rest are patients of the known groups."""
    out = {}
    for soft in SOFT:
        a, b = norm(p ** soft), norm(rest ** soft)
        a = norm(a * match(b, old))    # softened, but still with the old shares as the average of the known patients
        for kind in KINDS:
            if kind == "three classes":
                found = em(a, old)
            else:
                c = 0 if kind == "returning or not" else 2
                others = [i for i in range(3) if i != c]
                found = {}
                for steps, (s, _) in em(np.column_stack([a[:, c], 1 - a[:, c]]), np.array([old[c], 1 - old[c]])).items():
                    v = np.zeros(3)
                    v[c], v[others] = s, (1 - s) * old[others] / old[others].sum()
                    found[steps] = v
            for steps, s in found.items():
                out[soft, kind, steps] = s
    return out


def one_hot(X, rows):
    """Levels of all medical columns, numbers in at most five parts. Learned from the training rows, without outcomes."""
    blocks, column = [], []
    for j, c in enumerate(part(X, "medical columns").columns):
        v = X[c]
        if v.dtype != object:
            codes = np.searchsorted(np.unique(np.quantile(v.iloc[rows], [0.2, 0.4, 0.6, 0.8])), v.to_numpy(), side="left")
        else:
            n = v.iloc[rows].value_counts()
            codes = v.map({k: i + 1 for i, k in enumerate(n.index[n >= 50])}).fillna(0).astype(int).to_numpy()
        codes = np.unique(codes, return_inverse=True)[1]
        blocks.append(sp.csr_matrix((np.ones(len(X)), (np.arange(len(X)), codes)), shape=(len(X), codes.max() + 1)))
        column += [j] * blocks[-1].shape[1]
    return sp.hstack(blocks, format="csr"), np.array(column)


def shares_of_naive_bayes(Z, theta, column, old):
    """Full EM: the M-step may also change the description of each class."""
    out, total = {}, lambda T: np.add.reduceat(T, np.flatnonzero(np.r_[True, np.diff(column) > 0]), axis=-1)[..., column]
    for change in CHANGE:
        for soft in NB_SOFT:
            s, now, g = old.copy(), theta, np.ones(theta.shape[1])
            for i in range(1, max(NB_STEPS) + 1):
                l = soft * (Z @ np.log(now).T) + np.log(np.maximum(s, 1e-12))
                r = np.exp(l - l.max(axis=1, keepdims=True))
                r /= r.sum(axis=1, keepdims=True)
                s = r.mean(axis=0)
                if change != "fixed":
                    N, size = (Z.T @ r).T + 1e-9, r.sum(axis=0)[:, None]
                    if change.startswith("free"):
                        held = float(change.split()[3])
                        now = (N + held * theta) / (size + held)
                    else:    # odds between classes stay as learned, only one factor for each level may change
                        for _ in range(5):
                            g = (N.sum(axis=0) + 1e-3) / (size * theta / total(theta * g)).sum(axis=0)
                        now = theta * g / total(theta * g)
                    now = np.maximum(now, 1e-9)
                if i in NB_STEPS:
                    out[change, soft, i] = s
    return out


def family(v):
    """Families that a variant belongs to."""
    source, use, keep = v[0], v[-2], v[-1]
    names = ["any EM, whole or held back"]
    if keep < 1:
        return names + ["any EM, held back"]
    names.append("any EM, whole movement")
    if source == "naive Bayes":
        return names + [f"naive Bayes, descriptions {'fixed' if v[1] == 'fixed' else 'may change'}"]
    _, soft, kind, steps = v[:4]
    if source == "all columns" and kind == KINDS[0]:
        names += ["few steps"] * (soft == 1) + ["softened"] * (soft < 1)
        names += ["as the researcher used it"] * (soft == 1 and steps == 0 and use == "formula")
    if source == "all columns" and kind != KINDS[0]:
        names.append("one question at a time")
    if source != "all columns":
        names.append(f"model with {source}")
    return names


def verify(X, y, which=range(5)):
    begin = time.time()
    t, names = y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy(), np.array(CLASSES)
    def large(c, k):
        v = X[c].to_numpy()
        n = X[c][X[c] != "?"].value_counts()
        return np.where(np.isin(v, n.index[:k]), v, "other")
    groupings = {"ways of recording": group_of(X), "medical specialties": large("medical_specialty", 9), "payer codes": large("payer_code", 9)}
    scores, chosen, errors, detail, hindsight = {}, {}, {}, {}, {}
    folds = outer_folds(X, y)
    for number in [i for i in which if i < len(folds)]:
        tr, every = folds[number]
        rng = np.random.default_rng(SEED + number)
        Z, column = one_hot(X, tr)
        with ThreadPoolExecutor(2) as pool:
            splits, P = inner_splits(X.iloc[tr], y.iloc[tr], 3), np.zeros((len(tr), 3))
            inner = [pool.submit(train, X.iloc[tr[a]], y.iloc[tr[a]], SETS[0]) for a, _ in splits]
            for (_, b), m in zip(splits, inner):
                P[b] = m.result()(X.iloc[tr[b]])
            factors = choose_factors(y.iloc[tr], P)[0]

            def describe(rows):
                T = np.vstack([np.asarray(Z[rows[t[rows] == c]].sum(axis=0)).ravel() + 1 for c in range(3)])
                return T / np.add.reduceat(T, np.flatnonzero(np.r_[True, np.diff(column) > 0]), axis=1)[:, column]
            some = rng.permutation(tr)[:CAP]
            base = np.bincount(t[tr], minlength=3) / len(tr)
            off = {k: v - base for k, v in shares_of_naive_bayes(Z[some], describe(tr), column, base).items()}    # error of naive Bayes on ordinary patients

            def study(G, g):
                own, rest, new = tr[G[tr] == g], tr[G[tr] != g], every[G[every] == g]
                r = np.random.default_rng(SEED)
                own, known = r.permutation(own), r.permutation(rest)[:CAP]
                old, real = np.bincount(t[rest], minlength=3) / len(rest), np.bincount(t[own], minlength=3) / len(own)
                found, few = {}, own[:CAP]
                for name in SETS:
                    m = train(X.iloc[rest], y.iloc[rest], name)
                    p = m(X.iloc[own])
                    if name == SETS[0]:
                        full, q = p, m(X.iloc[new])
                    found.update({(name, *k): v for k, v in shares_of_logistic(p, m(X.iloc[known]), old).items()})
                for k, v in shares_of_naive_bayes(Z[few], describe(rest), column, old).items():
                    found["naive Bayes", *k, "raw"] = v
                    v = np.maximum(v - off[k], 0.01)
                    found["naive Bayes", *k, "corrected"] = v / v.sum()
                p, label, use = full[:CAP], t[few], {}
                for k, s in found.items():
                    use[*k, "formula", 1.0] = np.maximum(s, 1e-6) / old
                    use[*k, "level", 1.0] = match(p, s)
                    for a in KEEP:
                        use[*k, "level", a] = match(p, old + a * (s - old))
                loss = {k: losses(norm(p * f), label).sum() for k, f in use.items()}
                plain = {"never seen": np.ones(3), "level: old shares": match(p, old), "level: real shares": match(p, real), "formula: real shares": real / old}
                return {"new": new, "q": q, "use": use, "loss": loss, "found": found, "old": old, "real": real, "plain": plain, "average": full.mean(axis=0), "n": len(few), "count": len(own)}

            jobs = {(k, g): pool.submit(study, G, g) for k, G in groupings.items() for g in np.unique(G) if g != "other" and min((G[tr] == g).sum(), 9 * (G[every] == g).sum()) >= 20}
            done = {k: j.result() for k, j in jobs.items()}

        for grouping in groupings:
            D = {g: d for (k, g), d in done.items() if k == grouping}
            if len(D) < 2:
                continue
            tables, variants = {}, list(next(iter(D.values()))["use"])
            fams = {}
            for v in variants:
                for f in family(v):
                    fams.setdefault(f, []).append(v)
            def put(how, g, f):
                tables.setdefault(how, []).append((D[g]["new"], norm(D[g]["q"] * f)))
            for g, d in D.items():
                for how, f in d["plain"].items():
                    put(how, g, f)
                others = [h for h in D if h != g]
                for name, members in fams.items():
                    v = min(members, key=lambda v: sum(D[h]["loss"][v] for h in others))
                    chosen.setdefault(grouping, {}).setdefault(name, []).append(" | ".join(map(str, v)))
                    put(name, g, d["use"][v])
                    if name in ("any EM, whole movement", "any EM, whole or held back", "naive Bayes, descriptions may change"):
                        detail.setdefault(grouping, {}).setdefault(g, {}).setdefault(name, []).append(d["found"][v[:-2]].tolist())
                for n in ("old", "real", "average", "count"):
                    detail.setdefault(grouping, {}).setdefault(g, {}).setdefault(n, []).append(np.asarray(d[n], float).tolist())
            for name in ("any EM, whole movement", "any EM, whole or held back"):    # allowed to see the outcomes of all groups: the best case for EM
                v = min(fams[name], key=lambda v: sum(d["loss"][v] for d in D.values()))
                hindsight.setdefault(grouping, {}).setdefault(name, []).append(" | ".join(map(str, v)))
                for g in D:
                    put(f"{name}, best in hindsight", g, D[g]["use"][v])
            for how, parts in tables.items():
                rows, p = np.concatenate([a for a, _ in parts]), np.vstack([b for _, b in parts])
                s = all_scores(names[t[rows]], choose(p, factors), p)
                for n, v in {"log loss": float(losses(p, t[rows]).mean()), **{n: s[n] for n in ("urgency", "F1 NO", "F1 >30", "F2 <30")}}.items():
                    scores.setdefault(grouping, {}).setdefault(how, {}).setdefault(n, []).append(v)
            for k in next(iter(D.values()))["found"]:    # do the shares of a variant follow the real ones over the groups?
                errors.setdefault(grouping, {}).setdefault(k, []).append([[d["found"][k], d["old"], d["real"], d["average"]] for d in D.values()])
    follow = {}
    for grouping, e in errors.items():
        rows = []
        for k, folds_ in e.items():
            a = np.array(folds_)    # folds, groups, [found, old, real, average], classes
            moved, needed = (a[:, :, 0] - a[:, :, 1]).mean(axis=0), (a[:, :, 2] - a[:, :, 1]).mean(axis=0)
            rows.append((float(np.abs(a[:, :, 0] - a[:, :, 2]).mean()), " | ".join(map(str, k)), [float(np.corrcoef(moved[:, c], needed[:, c])[0, 1]) for c in range(3)]))
        rows.sort(key=lambda r: r[0])
        used = [r for r in rows if r[1] == "all columns | 1.0 | three classes | 0"]
        follow[grouping] = {"average error of a share, old shares": float(np.abs(a[:, :, 1] - a[:, :, 2]).mean()), "average error of a share, own average": float(np.abs(a[:, :, 3] - a[:, :, 2]).mean()),
                            "number of variants": len(rows), "variants closer than the old shares": sum(r[0] < np.abs(a[:, :, 1] - a[:, :, 2]).mean() for r in rows),
                            "as the researcher used it": used, "ten closest [error, variant, correlation of movement with needed movement for each class]": rows[:10]}
    against = {}
    for grouping, d in scores.items():
        for how, s in d.items():
            for other in ("never seen", "level: old shares"):
                against.setdefault(grouping, {}).setdefault(how, {})[f"minus {other}"] = {n: [a - b for a, b in zip(s[n], d[other][n])] for n in ("urgency", "log loss")}
    return {"scores by fold": scores, "differences by fold": against, "do the shares follow the real ones": follow, "variants chosen on other groups": {g: {f: {v: c.count(v) for v in dict.fromkeys(c)} for f, c in d.items()} for g, d in chosen.items()},
            "best in hindsight, by fold": hindsight, "inside groups, average of folds": {g: {h: {n: np.mean(v, axis=0).tolist() for n, v in e.items()} for h, e in d.items()} for g, d in detail.items()}, "seconds": time.time() - begin}
