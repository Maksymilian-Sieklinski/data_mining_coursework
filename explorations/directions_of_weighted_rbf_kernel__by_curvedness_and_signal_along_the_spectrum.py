"""Where along the spectrum of the weighted RBF kernel does the signal about readmission lie, and where the curved part of it?"""
import time

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from common.data import CLASSES
from common.folds import SEED, outer_folds
from common.scores import urgency_score
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share import (
    DEVICE, Weighted, aucs, choose, distances, gpu, sample, targets, typical_distance)

NAME = "directions_of_weighted_rbf_kernel__by_curvedness_and_signal_along_the_spectrum"
MOTIVATED_BY = """The weighted RBF kernel beats ridge by 0.012 urgency on the same 20,000 rows, and an earlier check says it does so through many small
combinations of two columns. Kernel ridge is ridge on all kernel principal components, so the complete spectrum can be opened before any
component is thrown away. More useful now than training kernel PCA straight away: one score would not say whether it failed because the
leading directions are only copies of the columns, or because the signal lies further down."""
MODE = "BROAD"
QUESTION = """Is the signal about each class, and above all the part that a linear model misses, found in a few leading directions of the kernel or
spread over many small ones? Are the leading directions curved at all? How does this depend on the width, and how does ordinary PCA on the
same weighted columns and rows compare?"""
MEMORY_GB = 5
GPU = True

WIDTHS = [0.125, 0.5, 2.0, 8.0]          # times the median squared distance; 0.125 to 2 won in kernel ridge
CUTS = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
PENALTIES = [0.0, 10.0]                  # 10 won in all folds of kernel ridge on these rows
LEADING, EXTRA = 2000, 1000              # directions calculated one by one, and helpers that make them converge faster
FOLDS = 5
MINUTES = 28                             # no new kernel is started after this


def eigen(K):
    """Eigenvalues from large to small, and eigenvectors."""
    values, V = torch.linalg.eigh(K)
    return values.flip(0), V.flip(1)


def leading(product, n, d, extra, most=60, tolerance=0.02):
    """The first d eigenvalues and eigenvectors, by multiplying a block of vectors with the kernel matrix again and again.
    Also returns the steps used and the largest relative error |K v - value v| / value among the first d."""
    size = min(d + extra, n)
    torch.manual_seed(SEED)
    Q = torch.linalg.qr(torch.randn(n, size, device=DEVICE))[0]
    for step in range(1, most + 1):
        P = product(Q)
        if step % 5 == 0:
            values, U = eigen(Q.T @ P)
            error = (((P @ U - Q @ U * values).norm(dim=0) / values.clamp(min=1e-6))[:d]).max().item()
            if error < tolerance or step == most:
                return values[:d], (Q @ U)[:, :d], step, error
        Q = torch.linalg.qr(P)[0]


def centred_kernel(A, width):
    """Kernel among training rows, centred, with the means needed to centre other rows."""
    K = distances(A, A).div_(-2 * width).exp_()
    mean, total = K.mean(0), K.mean()
    K.sub_(mean[None, :]).sub_(mean[:, None]).add_(total)
    return K, mean, total


def project(B, A, width, mean, total, P):
    """Centred kernel between other rows B and training rows A, times P, in blocks."""
    out = []
    for b in B.split(2000):
        Q = distances(b, A).div_(-2 * width).exp_()
        Q.sub_(Q.mean(1, keepdim=True)).sub_(mean[None, :]).add_(total)
        out.append(Q @ P)
    return torch.cat(out)


def bands(n):
    edges = [0, *[c for c in CUTS if c < n], n]
    return list(zip(edges[:-1], edges[1:]))


def squared_correlation(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    r = (a * b).sum(0) / ((a * a).sum(0) * (b * b).sum(0)).sqrt().clamp(min=1e-12)
    return (r * r.abs()).cpu().numpy()   # keeps the sign, so that a harmful direction is visible


def explained(design, Z, design_v, Z_v):
    """Share of each validation component that a regression on `design`, learned on training rows, explains."""
    G = design.T @ design
    G.diagonal().add_(1.0)
    W = torch.linalg.solve(G, design.T @ Z)
    left = ((Z_v - design_v @ W) ** 2).sum(0)
    return (1 - left / ((Z_v - Z.mean(0)) ** 2).sum(0).clamp(min=1e-12)).cpu().numpy()


def spectrum(values, V, Z_v, T, rest, T_v, rest_v, y_v, shares, trace=None, full=None):
    """V: training components with length 1. Z_v: validation components on the same scale.
    trace: sum of all eigenvalues. full: outputs of the complete kernel ridge with penalty 10 for T and for rest, if not all
    directions are given; what they add to the given directions is the part of all later ones."""
    n, out = len(values), {}
    share = (values / (values.sum() if trace is None else trace)).cpu().numpy()
    c, c_rest = V.T @ T, V.T @ rest
    out["share of variance held by the first"] = {d: float(share[:d].sum()) for d in [1, *CUTS] if d <= n}
    out["eigenvalue number"] = {d: float(values[d - 1]) for d in [1, *CUTS] if d <= n}
    for p in PENALTIES:
        shrink = (values / (values + p))[:, None] if p else torch.ones(n, 1, device=V.device)
        cuts, s, done = {}, torch.zeros_like(T_v), 0
        for a, b in bands(n):
            s = s + Z_v[:, a:b] @ (shrink[a:b] * c[a:b])
            z = s.cpu().numpy() + shares
            cuts[b] = [urgency_score(y_v, choose(z, shares)), *aucs(y_v, z)]
        out[f"cut after d, penalty {p}: urgency, ROC-AUC NO, >30, <30"] = cuts
    shrink = (values / (values + 10.0))[:, None]
    signal, curved = {}, {}
    for a, b in bands(n):
        signal[f"{a + 1}-{b}"] = squared_correlation(Z_v[:, a:b] @ (shrink[a:b] * c[a:b]), T_v)
        curved[f"{a + 1}-{b}"] = squared_correlation(Z_v[:, a:b] @ (shrink[a:b] * c_rest[a:b]), rest_v)
    if full is not None:
        tail, tail_rest = full[0] - Z_v @ (shrink * c), full[1] - Z_v @ (shrink * c_rest)
        signal[f"all after {n}"], curved[f"all after {n}"] = squared_correlation(tail, T_v), squared_correlation(tail_rest, rest_v)
        z = full[0].cpu().numpy() + shares
        out["all directions, penalty 10.0: urgency, ROC-AUC NO, >30, <30"] = [urgency_score(y_v, choose(z, shares)), *aucs(y_v, z)]
    out["signal of each part alone, penalty 10 (signed squared correlation with NO, >30, <30)"] = signal
    out["same for what ridge leaves over"] = curved
    return out


def by_band(x):
    return {f"{a + 1}-{b}": float(np.mean(x[a:b])) for a, b in bands(len(x))}


def explore(X, y):
    out, start = {"order of classes": CLASSES}, time.time()
    for number, (a, b) in enumerate(outer_folds(X, y)[:FOLDS], 1):
        X_t, y_t = sample(X.iloc[a], y.iloc[a], SEED)
        X_v, y_v = X.iloc[b], y.iloc[b].to_numpy()
        enc = Weighted(0.5).fit(X_t, y_t)
        A, B = gpu(enc.transform(X_t)), gpu(enc.transform(X_v))
        T, T_v = targets(y_t), targets(y_v)
        shares = T.mean(axis=0)
        plain, plain_v = enc.encoder.transform(X_t), enc.encoder.transform(X_v)
        ridge = Ridge(alpha=100.0).fit(plain, T)
        s = ridge.predict(plain_v)
        found = {"ridge on the same rows: urgency, ROC-AUC NO, >30, <30": [urgency_score(y_v, choose(s, shares)), *aucs(y_v, s)]}
        rest, rest_v = gpu(T - ridge.predict(plain)), gpu(T_v - s)
        T, T_v = gpu(T - shares), gpu(T_v - shares)

        # One column per value of each number as well, so that curves of single columns count as explained.
        numbers = [c for c in X_t if X_t[c].dtype != object]
        levels = OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist", sparse_output=False).fit(X_t[numbers])
        one, one_v = torch.ones(len(A), 1, device=DEVICE), torch.ones(len(B), 1, device=DEVICE)
        L, L_v = torch.cat([gpu(plain), one], 1), torch.cat([gpu(plain_v), one_v], 1)
        C, C_v = torch.cat([L, gpu(levels.transform(X_t[numbers]))], 1), torch.cat([L_v, gpu(levels.transform(X_v[numbers]))], 1)
        names = np.array([n.split("__", 1)[1] for n in enc.encoder.get_feature_names_out()])
        S = L[:, :-1] - L[:, :-1].mean(0)
        S = S / S.norm(dim=0).clamp(min=1e-6)

        # Ordinary PCA on the same weighted columns.
        mean = A.mean(0)
        values, W = eigen((A - mean).T @ (A - mean))
        keep = values > 1e-3 * values.mean()
        values, W = values[keep], W[:, keep]
        root = values.sqrt()
        pca, pca_v = (A - mean) @ W / root, (B - mean) @ W / root
        found["ordinary PCA"] = spectrum(values, pca, pca_v, T, rest, T_v, rest_v, y_v, shares)

        typical = typical_distance(A)
        for w in WIDTHS:
            if time.time() - start > 60 * MINUTES:
                found[f"kernel, width {w}"] = "skipped: out of time"
                continue
            begin = time.time()
            K, mean, total = centred_kernel(A, w * typical)
            trace = K.trace()
            m = min(LEADING, len(A) // 2)
            values, V, steps, error = leading(lambda P: K @ P, len(A), m, EXTRA)
            K.diagonal().add_(10.0)
            K = torch.linalg.cholesky(K)
            weights = torch.cholesky_solve(torch.cat([T, rest], 1), K)
            del K
            Z_v = project(B, A, w * typical, mean, total, torch.cat([V / values, weights], 1))
            Z_v, full = Z_v[:, :m], (Z_v[:, m:m + 3], Z_v[:, m + 3:])
            here = spectrum(values, V, Z_v, T, rest, T_v, rest_v, y_v, shares, trace, full)
            here["steps and largest relative error of a direction"] = [steps, error]
            linear, additive = explained(L, V[:, :m], L_v, Z_v[:, :m]), explained(C, V[:, :m], C_v, Z_v[:, :m])
            here["share explained by the columns, mean over directions"] = by_band(linear)
            here["share explained by the columns and one column per number value"] = by_band(additive)
            here["same, first 10 one by one"] = [linear[:10], additive[:10]]
            overlap = (pca[:, :m].T @ V[:, :10]).abs()
            here["closest ordinary component of the first 10: number, correlation"] = [
                [int(i) + 1, float(overlap[i, j])] for j, i in enumerate(overlap.argmax(0))]
            link = S.T @ V[:, :10]
            here["columns most correlated with the first 10"] = [
                [f"{names[i]} {link[i, j]:.2f}" for i in link[:, j].abs().argsort(descending=True)[:4].cpu().numpy()] for j in range(10)]
            found[f"kernel, width {w}"] = here
            here["seconds"] = time.time() - begin
            here["graphics memory, GB"] = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else 0
            del V, Z_v
        torch.cuda.empty_cache()
        out[f"fold {number}"] = found
    return out
