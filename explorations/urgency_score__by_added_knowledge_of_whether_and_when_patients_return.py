"""How much better must we know whether and when a patient returns before the urgency score shows it? The best model gets extra evidence of a chosen strength, and everything after it is done again."""
import numpy as np
import torch

from common.data import CLASSES
from common.folds import SEED
from common.predictions import load
from common.scores import all_scores

NAME = "urgency_score__by_added_knowledge_of_whether_and_when_patients_return"
MOTIVATED_BY = """naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs:
<30 is ranked better on all folds and urgency does not move. Many joined models tie at 0.489. Before another model is built, we should know how large a gain in knowledge our measure and our rule (higher on all 5 folds) can show at all."""
MODE = "BROAD"
QUESTION = """(1) If the best model's probabilities are right, is its urgency what they allow? (2) How does urgency rise with ROC-AUC of whether (returning against NO) and of when (<30 against >30)?
(3) How large must a true gain be before urgency is higher on all 5 folds in 50% and 80% of repetitions? (4) Which question pays more?
Knowledge is added in two ways. Spread: log-odds are multiplied, the class shares are kept, and classes are drawn from the new chances. Evidence: classes are drawn from the model's chances (or are the real ones), and each patient
gets a normal piece of evidence with mean plus or minus d*d/2 and variance d*d, which Bayes' rule adds to the log-odds. This leaves classes and shares untouched, so both models are scored on the same patients.
Rule written before the run: the curve is used only if real average urgency and the real ROC-AUC of both questions lie inside the central 95% of the repetitions without added knowledge.
Expected: real urgency agrees with the simulated one; a gain of 0.001 ROC-AUC, as in the model that motivated this, is worth less than 0.001 urgency and passes the rule in fewer than 1 in 5 repetitions; whether pays more per
0.01 ROC-AUC, because it moves patients of all three classes. This is wrong if such a gain passes in half of the repetitions, or if when pays as much. The two ways of adding knowledge should give the same curve; if not, a curve
depends on the way and only its range may be used."""
USES = ["naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MODEL = "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
GPU = True
MEMORY_GB = 8
DEV = "cuda" if torch.cuda.is_available() else "cpu"
STRENGTHS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.5]
QUESTIONS = ["whether", "when", "both"]
SPREAD_GAINS = [0.005, 0.01, 0.02, 0.05, 0.1]
REPEATS, REPEATS_REAL = 200, 60
STEP = 0.025                                        # of the logarithm of a factor, as in the experiments
COARSE = np.array([(a, b) for a in range(-20, 53, 4) for b in range(0, 105, 4)])       # in steps
AROUND = np.array([(a, b) for a in range(-6, 7) for b in range(-6, 7)])


def tensor(v, kind=torch.float64):
    return torch.as_tensor(np.asarray(v), dtype=kind, device=DEV)


def logit(p):
    p = p.clamp(1e-9, 1 - 1e-9)
    return torch.log(p) - torch.log1p(-p)


def questions_of(p):
    """The chance of returning, and the chance of returning early if the patient returns."""
    back = p[:, 1] + p[:, 2]
    return back / p.sum(1), p[:, 2] / back


def table(back, early):
    return torch.stack([1 - back, back * (1 - early), back * early], 1)


def count(p, y, fold, steps, K):
    """Patients by cut-off, fold, real class and predicted class."""
    logs, out = torch.log(p.clamp_min(1e-12)), []
    u, v, place = logs[:, 1] - logs[:, 0], logs[:, 2] - logs[:, 0], fold * 9 + y * 3
    for part in torch.as_tensor(steps, device=DEV).split(80):
        a, b = u[None] + part[:, :1] * STEP, v[None] + part[:, 1:] * STEP
        guess = torch.where(b > a, 2 * (b > 0).long(), (a > 0).long())
        at = guess + place[None] + torch.arange(len(part), device=DEV)[:, None] * 9 * K
        out.append(torch.bincount(at.ravel(), minlength=len(part) * 9 * K).view(len(part), K, 3, 3))
    return torch.cat(out).double()


def score(c):
    """Urgency from counts whose last two dimensions are real and predicted class."""
    hit, real, said = torch.diagonal(c, dim1=-2, dim2=-1), c.sum(-1), c.sum(-2)
    f1 = 2 * hit / (real + said).clamp_min(1)
    f2 = 5 * hit[..., 2] / (4 * real[..., 2] + said[..., 2]).clamp_min(1)
    return (f1[..., 0] + f1[..., 1] + f2) / 3


def chosen(p, y, fold, K):
    """For each fold, cut-offs are chosen on the other folds, coarse then fine. Returns counts in the fold and the cut-offs in steps."""
    c = count(p, y, fold, COARSE, K)
    best = COARSE[score(c.sum(1, keepdim=True) - c).argmax(0).cpu().numpy()]
    fine = np.unique((best[:, None] + AROUND[None]).reshape(-1, 2), axis=0)
    c = count(p, y, fold, fine, K)
    outside = score(c.sum(1, keepdim=True) - c)
    allowed = tensor(np.abs(fine[:, None] - best[None]).max(2) <= 6, torch.bool)
    win = torch.where(allowed, outside, torch.tensor(-1.0, dtype=torch.float64, device=DEV)).argmax(0)
    return c[win, torch.arange(K, device=DEV)], fine[win.cpu().numpy()]


def auc(values, positive):
    if not positive.any() or positive.all():
        return float("nan")
    order = torch.argsort(values)
    rank = torch.empty_like(values)
    rank[order] = torch.arange(1, len(values) + 1, dtype=torch.float64, device=DEV)
    n = positive.sum().double()
    return float((rank[positive].sum() - n * (n + 1) / 2) / (n * (len(values) - n)))


def judged(back, early, y, fold, K):
    """Rows: folds. Columns: MEASURES."""
    p = table(back, early)
    c, steps = chosen(p, y, fold, K)
    loss = -torch.log(p[torch.arange(len(y), device=DEV), y].clamp_min(1e-12))
    ranks = []
    for k in range(K):
        f = fold == k
        r = f & (y > 0)
        ranks.append([auc(back[f], y[f] > 0), auc(early[r], y[r] == 2), auc(p[f, 2], y[f] == 2), -float(loss[f].mean())])
    return np.column_stack([score(c).cpu().numpy(), np.array(ranks)]), steps


MEASURES = ["urgency", "ROC-AUC whether", "ROC-AUC when", "ROC-AUC <30", "minus log loss"]


def evidence(truth, d, noise):
    """Normal evidence whose log-odds are its own value, so that Bayes' rule simply adds it."""
    return torch.where(truth, 1.0, -1.0).double() * d * d / 2 + d * noise


def draw(back, early, gen):
    returns = torch.rand(len(back), generator=gen, device=DEV, dtype=torch.float64) < back
    soon = torch.rand(len(back), generator=gen, device=DEV, dtype=torch.float64) < early
    return torch.where(returns, 1 + soon.long(), 0), soon


def spread(chance, s, weight):
    """Log-odds times s, moved so that the weighted average chance stays the same."""
    z, goal, low, high = logit(chance) * s, (chance * weight).sum(), -20.0, 20.0
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if (torch.sigmoid(z + mid) * weight).sum() < goal else (low, mid)
    return torch.sigmoid(z + (low + high) / 2)


def true_auc(chance, weight):
    """ROC-AUC if the chances are right: no classes are drawn."""
    order = torch.argsort(chance)
    yes, no = (chance * weight)[order], ((1 - chance) * weight)[order]
    return float((yes * (no.cumsum(0) - no / 2)).sum() / (yes.sum() * no.sum()))


def best_rule(p, rounds=300):
    """The rule with the highest expected urgency: score_k = gain_k * chance_k - price_k, from the slopes of the three F scores."""
    real, gain, price = p.sum(0), tensor([1.0, 1.5, 4.0]), tensor([0.0, 0.0, 0.0])
    b2, history = tensor([1.0, 1.0, 4.0]), []
    for _ in range(rounds):
        guess = (p * gain - price).argmax(1)
        said = torch.bincount(guess, minlength=3).double()
        hit = torch.stack([p[guess == k, k].sum() for k in range(3)])
        D = b2 * real + said
        history.append((float(((1 + b2) * hit / D).sum() / 3), gain, price))
        slope, cost = (1 + b2) / D, (1 + b2) * hit / D ** 2
        # Small steps: with whole steps the rule jumps to and fro and never settles.
        gain, price = 0.95 * gain + 0.05 * slope / slope[0], 0.95 * price + 0.05 * cost / slope[0]
    return max(history, key=lambda h: h[0])


def summary(rows):
    a = np.array(rows)
    return {m: {"average": float(a[:, :, i].mean()), "95% of repetitions": np.quantile(a[:, :, i].mean(1), [0.025, 0.975]).tolist(), "each fold": a[:, :, i].mean(0).tolist(),
                "spread of one fold": float(a[:, :, i].std(0, ddof=1).mean())} for i, m in enumerate(MEASURES)}


def gains(base, more):
    """Gain in each measure, how much one fold's gain varies, and how often it is above 0 on all folds."""
    g = np.array(more) - np.array(base)
    return {m: {"gain": float(g[:, :, i].mean()), "standard error": float(g[:, :, i].mean(1).std(ddof=1) / np.sqrt(len(g))), "spread of one fold's gain": float(g[:, :, i].std(0, ddof=1).mean()),
                "spread of the average gain": float(g[:, :, i].mean(1).std(ddof=1)), "higher on all folds": float((g[:, :, i] > 0).all(1).mean()), "higher on average": float((g[:, :, i].mean(1) > 0).mean()),
                "lower on all folds": float((g[:, :, i] < 0).all(1).mean())} for i, m in enumerate(MEASURES)}


def needed(curve, question, measure, share):
    """True ROC-AUC gain (of the question; of <30 for both) and urgency gain at which the share of passes is first reached, by straight lines between strengths."""
    name = {"whether": "ROC-AUC whether", "when": "ROC-AUC when", "both": "ROC-AUC <30"}[question]
    pts = [(0.0, 0.0, 0.0)] + [(curve[d][measure]["higher on all folds"], curve[d][name]["gain"], curve[d]["urgency"]["gain"]) for d in curve]
    for a, b in zip(pts, pts[1:]):
        if a[0] < share <= b[0]:
            t = (share - a[0]) / (b[0] - a[0])
            return {f"gain in {name}": a[1] + t * (b[1] - a[1]), "gain in urgency": a[2] + t * (b[2] - a[2])}
    return None


def repeat(back, early, fold, K, times, gen, real=None):
    """Paired repetitions: the same patients and classes, without and with evidence of every strength."""
    lb, le, base, edge = logit(back), logit(early), [], 0
    more = {q: {d: [] for d in [*STRENGTHS, "perfect"]} for q in QUESTIONS}
    for _ in range(times):
        y, soon = draw(back, early, gen)
        if real is not None:
            y, soon = real, torch.where(real > 0, real == 2, soon)      # when has no answer for NO: drawn from the model's chance
        base.append(judged(back, early, y, fold, K)[0])
        n1, n2 = (torch.randn(len(y), generator=gen, device=DEV, dtype=torch.float64) for _ in range(2))
        for d in STRENGTHS:
            b, e = torch.sigmoid(lb + evidence(y > 0, d, n1)), torch.sigmoid(le + evidence(soon, d, n2))
            for q, pair in {"whether": (b, early), "when": (back, e), "both": (b, e)}.items():
                s, steps = judged(*pair, y, fold, K)
                more[q][d].append(s)
                edge += int(((steps[:, 0] <= -20) | (steps[:, 0] >= 52) | (steps[:, 1] <= 0) | (steps[:, 1] >= 104)).sum())
        if len(more["both"]["perfect"]) < 20:
            b, e = torch.where(y > 0, 1 - 1e-9, 1e-9).double(), torch.where(soon, 1 - 1e-9, 1e-9).double()
            for q, pair in {"whether": (b, early), "when": (back, e), "both": (b, e)}.items():
                more[q]["perfect"].append(judged(*pair, y, fold, K)[0])
    return base, more, edge


def explore(X, y):
    saved = load(MODEL).loc[X.index]
    real = tensor([CLASSES.index(v) for v in y], torch.long)
    folds = np.unique(saved["fold"])
    K, fold = len(folds), tensor(np.searchsorted(folds, saved["fold"]), torch.long)
    p = tensor(saved[[f"score {c}" for c in CLASSES]].to_numpy())
    p = p / p.sum(1, keepdim=True)
    back, early = questions_of(p)
    quick = len(y) < 20000
    times, times_real = (4, 3) if quick else (REPEATS, REPEATS_REAL)
    gen = torch.Generator(device=DEV).manual_seed(SEED)
    out = {"device": DEV, "repetitions": [times, times_real]}

    # Does the simulation describe the real patients?
    here, steps = judged(back, early, real, fold, K)
    out["real classes, cut-offs chosen on the other folds"] = {m: here[:, i].tolist() for i, m in enumerate(MEASURES)}
    out["real classes, cut-offs chosen on the other folds, logarithms"] = (steps * STEP).tolist()
    out["real urgency as published, by fold"] = [all_scores(saved["real"][saved["fold"] == k], saved["predicted"][saved["fold"] == k])["urgency"] for k in folds]
    c = count(p, real, fold, COARSE, K)
    out["real urgency if each fold chose its own cut-offs (not honest, an upper limit for cut-offs)"] = score(c).max(0).values.tolist()
    shares = {}
    for name, chance, truth, asked in (("whether", back, real > 0, torch.ones_like(real, dtype=torch.bool)), ("when", early, real == 2, real > 0)):
        q, t = chance[asked], truth[asked].double()
        order = torch.argsort(q)
        shares[name] = {"expected and real share, tenths of patients by chance": [[float(q[i].mean()), float(t[i].mean())] for i in order.tensor_split(10)],
                        "expected and real share, all": [float(q.mean()), float(t.mean())]}
    out["calibration"] = shares

    # The best that these chances allow, if they are right.
    value, gain, price = best_rule(p)
    expected = []
    for a, b in COARSE:
        guess = (p * tensor([1.0, np.exp(a * STEP), np.exp(b * STEP)])).argmax(1)
        expected.append(float(score(torch.stack([p[guess == k].sum(0) for k in range(3)], 1))))
    guess, hits = (p * gain - price).argmax(1), []
    for k in range(K):
        _, g, c_ = best_rule(p[fold != k])
        m = fold == k
        said = (p[m] * g - c_).argmax(1)
        hits.append(float(score(torch.bincount(real[m] * 3 + said, minlength=9).view(3, 3).double())))
    out["best possible if the chances are right"] = {"expected urgency of the best rule": value, "gains and prices": [gain.tolist(), price.tolist()], "expected urgency of the best factors on a coarse grid": max(expected),
                                                     "share of classes said by the best rule": (torch.bincount(guess, minlength=3) / len(guess)).tolist(), "real urgency of that rule, learned from the chances of the other folds": hits}

    # Evidence, on drawn classes and on real ones.
    for name, labels, n in (("classes drawn from the model", None, times), ("real classes", real, times_real)):
        base, more, edge = repeat(back, early, fold, K, n, gen, labels)
        curves = {q: {str(d): gains(base[:len(v)], v) for d, v in e.items()} for q, e in more.items()}
        out[name] = {"without evidence": summary(base), "gains with evidence": curves, "cut-offs at the edge of the search": edge,
                     "needed for higher on all folds": {q: {m: {str(s): needed({d: v for d, v in curves[q].items() if d != "perfect"}, q, m, s) for s in (0.2, 0.5, 0.8)} for m in ("urgency", "ROC-AUC <30", "minus log loss")} for q in QUESTIONS},
                     "average with evidence": {q: {str(d): {m: float(np.array(v)[:, :, i].mean()) for i, m in enumerate(MEASURES)} for d, v in e.items()} for q, e in more.items()}}
    base = out["classes drawn from the model"]["without evidence"]
    out["real average inside 95% of the repetitions"] = {m: [float(here[:, i].mean()), *base[m]["95% of repetitions"], bool(base[m]["95% of repetitions"][0] <= here[:, i].mean() <= base[m]["95% of repetitions"][1])] for i, m in enumerate(MEASURES)}

    # Spreading the log-odds instead.
    ones, start = torch.ones_like(back), {"whether": true_auc(back, torch.ones_like(back)), "when": true_auc(early, back)}
    out["spread log-odds"] = {"ROC-AUC if the chances are right": start}
    for q in ("whether", "when"):
        rows = {}
        for g in SPREAD_GAINS:
            low, high = 1.0, 20.0
            for _ in range(40):
                s = (low + high) / 2
                now = true_auc(spread(back, s, ones), ones) if q == "whether" else true_auc(spread(early, s, back), back)
                low, high = (s, high) if now < start[q] + g else (low, s)
            b, e = (spread(back, s, ones), early) if q == "whether" else (back, spread(early, s, back))
            found = []
            for _ in range(max(times // 6, 2)):
                y_, _ = draw(b, e, gen)
                found.append(judged(b, e, y_, fold, K)[0])
            rows[str(g)] = {"times": s, "class shares": table(b, e).mean(0).tolist(), "average": {m: float(np.array(found)[:, :, i].mean()) for i, m in enumerate(MEASURES)}}
        out["spread log-odds"][q] = rows
    return out
