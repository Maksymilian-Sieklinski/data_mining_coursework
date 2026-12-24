"""Which pairs of columns break the independence assumption of naive Bayes, and does it matter for <30?"""
import numpy as np

from common.data import CLASSES
from common.folds import SEED, outer_folds

NAME = "dependence_between_columns__within_each_class_by_shared_information_and_shared_evidence"
QUESTION = """Which pairs of columns depend on each other within a class, and which of these dependences make naive Bayes
count the same evidence for <30 twice? The first is measured by mutual information within the classes, the second by the
covariance of the two columns' evidence terms within the classes: if columns were independent it would be zero."""
MEMORY_GB = 4
BIN_SHARE, MERGE_BELOW, ALPHA = 0.02, 50, 1.0


def codes_of(X):
    """Same categories for the whole file: no class label is used. Category 0 holds rare values."""
    out = []
    for c in X:
        if X[c].dtype != object:
            values, counts = np.unique(X[c], return_counts=True)
            edges, inside = [], 0
            for v, n in zip(values, counts):
                inside += n
                if inside >= BIN_SHARE * len(X):
                    edges.append(v)
                    inside = 0
            out.append(np.searchsorted(np.array(edges[:-1] if inside == 0 else edges), X[c].to_numpy()))
        else:
            n = X[c].value_counts()
            out.append(X[c].map({v: i + 1 for i, v in enumerate(n.index[n >= MERGE_BELOW])}).fillna(0).to_numpy(int))
    return np.column_stack(out)


def information(a, b):
    """Mutual information in nats."""
    t = np.bincount(a * (b.max() + 1) + b, minlength=(a.max() + 1) * (b.max() + 1)).reshape(a.max() + 1, -1) / len(a)
    expected = t.sum(1, keepdims=True) * t.sum(0, keepdims=True)
    return float((t[t > 0] * np.log(t[t > 0] / expected[t > 0])).sum())


def entropy(a):
    p = np.bincount(a) / len(a)
    return float(-(p[p > 0] * np.log(p[p > 0])).sum())


def explore(X, y):
    k = np.array([CLASSES.index(v) for v in y])
    codes, names, rng = codes_of(X), list(X), np.random.default_rng(SEED)
    m, share = len(names), np.bincount(k) / len(k)

    # 1. Mutual information within classes, minus what shuffling gives (chance level for many categories).
    shuffled = codes.copy()
    for c in range(3):
        rows = np.flatnonzero(k == c)
        for j in range(m):
            shuffled[rows, j] = codes[rng.permutation(rows), j]
    info = {}
    for i in range(m):
        for j in range(i):
            real = sum(share[c] * information(codes[k == c, i], codes[k == c, j]) for c in range(3))
            chance = sum(share[c] * information(shuffled[k == c, i], shuffled[k == c, j]) for c in range(3))
            smallest = min(entropy(codes[:, i]), entropy(codes[:, j]))
            info[names[j], names[i]] = (real - chance, (real - chance) / smallest if smallest > 1e-9 else 0.0)

    # 2. Evidence for one class against another, learned on 4 folds and measured on the fifth.
    result = {}
    for label, a, b in (("<30 against NO", 2, 0), ("<30 against >30", 2, 1)):
        evidence = np.zeros(codes.shape)
        for train, valid in outer_folds(X, y):
            for j in range(m):
                n = np.bincount(codes[train, j] * 3 + k[train], minlength=3 * (codes[:, j].max() + 1)).reshape(-1, 3)
                table = np.log((n + ALPHA) / (n.sum(0) + ALPHA * len(n)))
                evidence[valid, j] = (table[:, a] - table[:, b])[codes[valid, j]]
        within = sum(share[c] * np.cov(evidence[k == c].T) for c in range(3))
        pairs = {(names[j], names[i]): 2 * within[i, j] for i in range(m) for j in range(i)}
        total = within.sum()
        single = np.diag(within)
        order = sorted(pairs, key=lambda q: -abs(pairs[q]))
        result[label] = {
            "variance of the summed evidence within classes": total,
            "variance if columns were independent": single.sum(),
            "ratio": total / single.sum(),
            "sum of positive pair terms": sum(v for v in pairs.values() if v > 0),
            "sum of negative pair terms": sum(v for v in pairs.values() if v < 0),
            "20 largest pair terms: value, correlation of evidence, mutual information": {
                " & ".join(q): [pairs[q], pairs[q] / 2 / np.sqrt(within[names.index(q[0])][names.index(q[0])]
                                                                 * within[names.index(q[1])][names.index(q[1])]),
                                info[q][0]] for q in order[:20]},
            "each column: own variance, added by its pairs (half of each pair), mean evidence of the first class minus the second": {
                names[j]: [single[j], within[j].sum() - single[j],
                           evidence[k == a, j].mean() - evidence[k == b, j].mean()] for j in np.argsort(-within.sum(1))}}
        real = np.array([abs(pairs[q]) for q in info])
        shared = np.array([info[q][0] for q in info])
        ranks = lambda v: np.argsort(np.argsort(v))
        result[label]["rank correlation of mutual information with size of pair term"] = np.corrcoef(ranks(real), ranks(shared))[0, 1]
    top = sorted(info, key=lambda q: -info[q][0])[:25]
    result["25 pairs with most mutual information within classes: nats above chance, share of the smaller entropy"] = {
        " & ".join(q): info[q] for q in top}
    relative = sorted(info, key=lambda q: -info[q][1])[:15]
    result["15 pairs by share of the smaller entropy"] = {" & ".join(q): info[q] for q in relative}
    result["pairs"] = len(info)
    result["pairs above 0.01 nats"] = sum(v[0] > 0.01 for v in info.values())
    return result
