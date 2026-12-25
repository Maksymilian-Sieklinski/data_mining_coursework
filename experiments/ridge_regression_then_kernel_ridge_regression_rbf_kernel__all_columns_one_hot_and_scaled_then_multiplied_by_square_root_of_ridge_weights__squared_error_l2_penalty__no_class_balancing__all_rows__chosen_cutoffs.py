"""The weighted RBF kernel on all rows, with its width and penalty chosen by squared error on 3 inner splits and class cut-offs chosen
for the urgency score. Later kernels reuse the solver below and change only the similarity.

(K + penalty I) alpha = y is solved by conjugate gradients, so K is never stored. A rough copy of K built from 2,000 rows makes the steps
larger (preconditioning). It changes the speed, not the solution: `explain` checks the error that is left."""
import numpy as np
import torch
from sklearn.compose import make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from common.scores import urgency_score
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors

NAME = "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """The best kernel so far chose its width by the urgency score of a single inner split, and the winner jumped between 0.125 and 2. Any new
similarity compared with it would differ in this luck as well. So the general distance first gets a steadier choice and the cut-offs of the other
good models. This was more useful now than starting with a new similarity, because every later test is compared with this kernel."""
MODE = "BROAD"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than that of the same kernel whose width and penalty were chosen by urgency on one inner split.
Why: (1) the urgency score depends on which side of a cut-off a few hundred patients fall, so on one split it ranks settings partly by luck; the squared
error, which the method itself minimises, uses every patient, so three splits agree on the setting. (2) The settings that lost were the
narrow ones, which leave patients with 4 or more earlier inpatient visits without neighbours, so these patients gain most.
Wrong if: ROC-AUC of <30 is not higher on every fold. Reason 1 is wrong if the three inner splits taken alone disagree about the best width as
often when judged by squared error as when judged by urgency. Reason 2 is wrong if ROC-AUC of <30 among patients with 4 or more earlier
inpatient visits does not rise more than among the others."""
COMPARE_TO = ["ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share"]
LECTURES = [1, 2, 5, 6]
MEMORY_GB = 6
GPU = True

WEIGHT_PENALTY = 100.0                     # won in all 5 folds of ridge regression
WIDTHS = [0.125, 0.25, 0.5, 1.0, 2.0]      # sigma^2 as a multiple of the median squared distance between two training rows
PENALTIES = [1.0, 3.0, 10.0, 30.0, 100.0]
ROUGH_ROWS = 2000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NAMES = np.array(CLASSES)
KINDS = {"home": ["1"], "home with care": ["6", "8"], "nursing facility": ["3", "4", "24"], "rehabilitation": ["22"],
         "other hospital": ["2", "5", "9", "10", "15", "23", "27", "28", "29", "30"], "died, hospice, unknown or other": []}


# ---------- data ----------
def kind_of(X):
    """Position of the kind of discharge destination in KINDS."""
    out = np.full(len(X), len(KINDS) - 1)
    for i, codes in enumerate(KINDS.values()):
        out[X["discharge_disposition_id"].astype(str).isin(codes).to_numpy()] = i
    return out


def encoder(X):
    numbers = [c for c in X if X[c].dtype != object]
    texts = [c for c in X if X[c].dtype == object]
    return make_column_transformer(
        (StandardScaler(), numbers),
        (OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist", sparse_output=False), texts))


def targets(y):
    return np.column_stack([(np.asarray(y) == c).astype(float) for c in CLASSES])


def weight_sizes(A, T, penalty=WEIGHT_PENALTY):
    """One size per column: its ridge weights over all targets, each target scaled to spread 1."""
    w = Ridge(alpha=penalty).fit(A, T).coef_.reshape(T.shape[1], -1) / T.std(axis=0)[:, None]
    return np.sqrt((w ** 2).sum(axis=0))


def gpu(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=DEVICE)


def take(rows, which):
    return {k: v[which] for k, v in rows.items()}


def count(rows):
    return len(next(iter(rows.values())))


def split(rows, size):
    return [take(rows, slice(i, i + size)) for i in range(0, count(rows), size)]


def distances(A, B):
    d = A @ B.T
    d.mul_(-2).add_((A * A).sum(1)[:, None]).add_((B * B).sum(1)[None, :])
    return d.clamp_(min=0)


def typical_distance(A):
    rows = torch.as_tensor(np.random.default_rng(SEED).permutation(len(A))[:3000], device=A.device)
    d = distances(A[rows], A[rows])
    i, j = torch.triu_indices(len(d), len(d), 1, device=d.device)
    return d[i, j].median().item()


class OneDistance:
    """exp(-distance / 2 width): the same distance for every patient."""

    def fit(self, X, T):
        self.encoder = encoder(X).fit(X)
        A = self.encoder.transform(X)
        self.weights = np.sqrt(weight_sizes(A, T))
        self.typical = typical_distance(gpu(A * self.weights))
        return self

    def transform(self, X):
        return {"Z": gpu(self.encoder.transform(X) * self.weights)}

    def blocks(self, b, a, settings):
        """Yields the kernel matrix between rows b and a for every setting."""
        D = distances(b["Z"], a["Z"])
        for s in settings:
            yield s, torch.exp(D / (-2 * s[0] * self.typical))


# ---------- solver ----------
def times(sim, b, a, P, size=2000):
    """K(b, a) @ P[setting] for every setting in P."""
    out = {s: [] for s in P}
    for part in split(b, size):
        for s, K in sim.blocks(part, a, list(P)):
            out[s].append(K @ P[s])
    return {s: torch.cat(v) for s, v in out.items()}


def rough_copy(sim, a, settings):
    """K is close to U diag(e) U', from a random sample of rows."""
    n = count(a)
    m = min(ROUGH_ROWS, n // 2)
    chosen = torch.as_tensor(np.random.default_rng(SEED).permutation(n)[:m], device=DEVICE)
    few, out = take(a, chosen), {}
    sides = {s: [] for s in settings}
    for part in split(a, 8000):
        for s, K in sim.blocks(part, few, settings):
            sides[s].append(K)
    for s in settings:
        N = torch.cat(sides.pop(s))
        e, V = torch.linalg.eigh(N[chosen].double())
        keep = e > 1e-6 * e.max()
        G = N @ (V[:, keep] / e[keep].sqrt()).float()
        del N
        e, W = torch.linalg.eigh((G.T @ G).double())
        keep = e > 1e-3
        out[s] = (G @ (W[:, keep] / e[keep].sqrt()).float(), e[keep].float())
    return out


def solve(sim, a, T, settings, penalties, tolerance, most=300):
    """Row weights {setting: rows x (penalties x targets)}, number of steps, largest error left."""
    shift = gpu(np.repeat(penalties, T.shape[1]))
    b, rough = T.repeat(1, len(penalties)), rough_copy(sim, a, settings)

    def easier(s, r):
        U, e = rough[s]
        return r / shift + U @ ((1 / (e[:, None] + shift) - 1 / shift) * (U.T @ r))

    size = (b * b).sum(0).sqrt()
    x = {s: torch.zeros_like(b) for s in settings}
    r = {s: b.clone() for s in settings}
    p = {s: easier(s, r[s]) for s in settings}
    rz = {s: (r[s] * p[s]).sum(0) for s in settings}
    left, active = {}, list(settings)
    for step in range(1, most + 1):
        q = times(sim, a, a, {s: p[s] for s in active})
        for s in list(active):
            Q = q[s] + p[s] * shift
            c = rz[s] / (p[s] * Q).sum(0).clamp(min=1e-30)
            x[s] += c * p[s]
            r[s] -= c * Q
            left[s] = ((r[s] * r[s]).sum(0).sqrt() / size).max().item()
            if left[s] < tolerance:
                active.remove(s)
                continue
            z = easier(s, r[s])
            new = (r[s] * z).sum(0)
            p[s] = z + new / rz[s].clamp(min=1e-30) * p[s]
            rz[s] = new
        if not active:
            break
    return x, step, max(left.values())


# ---------- choosing and training ----------
def squared_error(T, S):
    """Share of the variation that is not explained, averaged over the targets. 1 = always predicting the class shares."""
    return float((((T - S) ** 2).mean(0) / T.var(0)).mean())


def train(X, y, make, setting, penalty):
    T = targets(y)
    sim = make().fit(X, T)
    a, shares = sim.transform(X), T.mean(0)
    x, step, left = solve(sim, a, gpu(T - shares), [setting], [penalty], 3e-4)
    return {"sim": sim, "rows": {k: v.cpu() for k, v in a.items()}, "alpha": x[setting].cpu(), "shares": shares,
            "setting": setting, "penalty": penalty, "steps": [step, left]}


def search(X, y, make, settings, penalties, n_splits=3):
    """For every setting and penalty, scores of each training row from a model that did not see its patient."""
    held_out, steps, parts = {}, [], np.zeros(len(X), int)
    for i, (train_, held) in enumerate(inner_splits(X, y, n_splits)):
        T = targets(y.iloc[train_])
        shares, sim = T.mean(0), make().fit(X.iloc[train_], T)
        a, h = sim.transform(X.iloc[train_]), sim.transform(X.iloc[held])
        x, step, left = {}, 0, 0.0
        for j in range(0, len(settings), 6):    # at most 6 settings at once, because of the memory of the graphics card
            found, k, e = solve(sim, a, gpu(T - shares), settings[j:j + 6], penalties, 2e-3)
            x, step, left = {**x, **found}, max(step, k), max(left, e)
        steps.append([step, left])
        parts[held] = i
        for s, v in times(sim, h, a, x).items():
            v = v.cpu().numpy()
            for j, p in enumerate(penalties):
                held_out.setdefault((s, p), np.zeros((len(X), 3)))[held] = v[:, 3 * j:3 * j + 3] + shares
        del a, h, x
        torch.cuda.empty_cache()
    return held_out, steps, parts


def fit_with(X, y, make, settings, penalties=PENALTIES):
    held_out, steps, parts = search(X, y, make, settings, penalties)
    T = targets(y)
    tried = {}
    for k, S in held_out.items():
        each = [parts == i for i in range(parts.max() + 1)]
        tried[k] = {"squared error": squared_error(T, S), "ROC-AUC": aucs(y, S),
                    "squared error of each split": [squared_error(T[u], S[u]) for u in each],
                    "urgency of each split, score divided by class share": [urgency_score(y[u], divided(S[u], T.mean(0))) for u in each]}
    best = min(tried, key=lambda k: tried[k]["squared error"])
    factors, inner = choose_factors(y, held_out[best])
    model = train(X, y, make, *best)
    return {**model, "factors": factors, "inner urgency": inner, "tried": tried, "inner steps": steps}


def raw(model, X, size=4000):
    a = {k: v.to(DEVICE) for k, v in model["rows"].items()}
    b, s = model["sim"].transform(X), model["setting"]
    return times(model["sim"], b, a, {s: model["alpha"].to(DEVICE)}, size)[s].cpu().numpy() + model["shares"]


def fit(X_train, y_train):
    return fit_with(X_train, y_train, OneDistance, [(w,) for w in WIDTHS])


def predict(model, X):
    s = raw(model, X)
    return NAMES[(s * model["factors"]).argmax(axis=1)], s


# ---------- checks ----------
def divided(s, shares):
    return NAMES[(s / shares).argmax(axis=1)]


def aucs(y, s):
    y = np.asarray(y)
    return [roc_auc_score(y == c, s[:, i]) if (y == c).any() else None for i, c in enumerate(CLASSES)]


def line(y, s, shares):
    """ROC-AUC of each class, of each pair of classes, and urgency with the score divided by the class share."""
    y, r = np.asarray(y), s / shares
    out = dict(zip(["NO", ">30", "<30"], aucs(y, s)))
    for a, b in ((2, 0), (2, 1), (1, 0)):
        keep = np.isin(y, [CLASSES[a], CLASSES[b]])
        out[f"{CLASSES[a]} against {CLASSES[b]}"] = roc_auc_score(y[keep] == CLASSES[a], r[keep, a] - r[keep, b])
    out["urgency, score divided by share"] = urgency_score(y, divided(s, shares))
    return out


def by_group(y, s, groups):
    """ROC-AUC of <30, and of <30 against >30, inside each group: {name: which rows}."""
    y, out = np.asarray(y), {}
    for name, g in groups.items():
        late, early = g & (y == ">30"), g & (y == "<30")
        if early.sum() >= 5 and late.sum() >= 5:
            keep = late | early
            out[name] = {"rows": int(g.sum()), "<30": roc_auc_score(y[g] == "<30", s[g, 2]), "NO": roc_auc_score(y[g] == "NO", s[g, 0]),
                         "<30 against >30": roc_auc_score(y[keep] == "<30", s[keep, 2] / s[:, 2].mean() - s[keep, 1] / s[:, 1].mean())}
    return out


def groups_of(X):
    k, n = kind_of(X), X["number_inpatient"].astype(float).to_numpy()
    return {**{name: k == i for i, name in enumerate(KINDS)},
            "no earlier inpatient visit": n == 0, "1 to 3": (n >= 1) & (n <= 3), "4 or more": n >= 4, "fewer than 4": n < 4}


def standard(f):
    """What every kernel of this direction reports."""
    m, s, y = f.model, f.class_scores, f.y_valid.to_numpy()
    training = raw(m, f.X_train)
    return {"chosen setting and penalty": [m["setting"], m["penalty"]], "factors": m["factors"], "steps and error left": m["steps"],
            "inner steps and error left": m["inner steps"], "tried": {str(k): v for k, v in m["tried"].items()},
            "ranking": line(y, s, m["shares"]), "squared error": squared_error(targets(y), s),
            "within groups": by_group(y, s, groups_of(f.X_valid)),
            "training": {"ranking": line(f.y_train, training, m["shares"]), "squared error": squared_error(targets(f.y_train), training)}}


def neighbours_by_kind(sim, setting, a, b, ka, kb):
    """Of all the similarity a patient has to training patients, which share goes to each kind of destination?"""
    K = gpu(np.eye(len(KINDS))[ka])
    share = times(sim, b, a, {setting: K})[setting].cpu().numpy()
    return {name: [float(kb.__eq__(i).sum()), *share[kb == i].sum(0) / share[kb == i].sum()] for i, name in enumerate(KINDS) if (kb == i).any()}


def explain(folds):
    before, out = load(COMPARE_TO[0]), {}
    for f in folds:
        m, y = f.model, f.y_valid.to_numpy()
        found = standard(f)
        old = before.loc[f.X_valid.index, [f"score {c}" for c in CLASSES]].to_numpy()
        found["compared kernel: ranking"] = line(y, old, m["shares"])
        found["compared kernel: within groups"] = by_group(y, old, groups_of(f.X_valid))

        # Reason 1: which setting would each inner split choose alone?
        tried, n = m["tried"], len(m["inner steps"])
        error, urgent = "squared error of each split", "urgency of each split, score divided by class share"
        found["winner of each inner split: by squared error"] = [min(tried, key=lambda k: tried[k][error][i]) for i in range(n)]
        found["winner of each inner split: by urgency"] = [max(tried, key=lambda k: tried[k][urgent][i]) for i in range(n)]

        # For the next tests: does the general distance already keep destinations apart?
        a = {k: v.to(DEVICE) for k, v in m["rows"].items()}
        ka, kb = kind_of(f.X_train), kind_of(f.X_valid)
        found["share of similarity by kind of destination (rows, then shares in the order of KINDS)"] = neighbours_by_kind(
            m["sim"], m["setting"], a, m["sim"].transform(f.X_valid), ka, kb)
        found["share of training rows by kind"] = np.bincount(ka, minlength=len(KINDS)) / len(ka)

        # Is the solution right? The error calculated anew.
        x, T = m["alpha"].to(DEVICE), gpu(targets(f.y_train) - m["shares"])
        r = T - times(m["sim"], a, a, {m["setting"]: x})[m["setting"]] - m["penalty"] * x
        found["solver error calculated anew"] = ((r * r).sum(0) / (T * T).sum(0)).sqrt().cpu().numpy()
        out[f"fold {f.number}"] = found
    return out
