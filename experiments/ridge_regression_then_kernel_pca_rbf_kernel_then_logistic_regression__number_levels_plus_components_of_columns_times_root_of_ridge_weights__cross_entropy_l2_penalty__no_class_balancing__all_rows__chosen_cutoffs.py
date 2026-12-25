"""Logistic regression on number levels plus the components of kernel PCA: a classifier that kernel ridge regression cannot be."""
import numpy as np
import torch

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments.ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__number_levels_plus_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    DEVICE, NAMES, Components, Joint, back, by_group, choose_factors, gpu, groups_of, line, prepare, single, targets)

NAME = "ridge_regression_then_kernel_pca_rbf_kernel_then_logistic_regression__number_levels_plus_components_of_columns_times_root_of_ridge_weights__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__number_levels_plus_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
gains 0.007 urgency over the additive model but stays below kernel ridge, whose shrinking of all directions makes cutting them off pointless for
ridge. The one thing kernel PCA offers beyond kernel ridge is that its components are ordinary columns, which any taught classifier can use. Logistic
regression is the first to try, because it only changes the loss. More useful now than another kernel, which would repeat the same comparison."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than with ridge regression on the same components.
Why: (a) <30 is rare, and squared error on 0/1 targets treats an error of 0.1 the same for a patient with a chance of 0.05 and one with 0.5, while cross-entropy
expects less scatter near 0 and so weighs the evidence for a rare class better; (b) this matters more with components than without, because
combinations are fitted from few patients each.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason (a) is wrong if >30, which is not rare, gains as much as <30. Reason (b) is wrong if
the same change of loss gains as much in the additive model without components."""
COMPARE_TO = ["ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__number_levels_plus_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 3, 5, 6, 8]
MEMORY_GB = 8
GPU = True

WIDTH, SIZE = 0.25, 1000             # chosen by the compared experiment in all 5 folds
MAINS = [30.0, 100.0, 300.0, 1000.0]    # penalties of the single columns; 300 and 1000 were added because 100, then the largest, won in all folds
PENALTIES = [1.0, 3.0, 10.0]          # penalties of the components; 0.3 lost in all folds before


def features(F, Z, root, main, penalty):
    """Columns divided by the root of their penalty, so that one common penalty of 1 does the rest. The last column of F is the constant."""
    parts = [F[:, :-1] / main ** 0.5, F[:, -1:]]
    if penalty is not None:
        parts.append(Z * (root / penalty ** 0.5))
    return torch.cat(parts, 1)


def logistic(D, Y, start=None, most=600):
    """Multinomial logistic regression: sum of cross-entropy + half the squared size of the weights. Returns weights, size of the gradient."""
    w = torch.zeros(D.shape[1], 3, device=DEVICE) if start is None else start.clone()
    w.requires_grad_(True)
    n = len(D)
    solver = torch.optim.LBFGS([w], max_iter=most, history_size=20, tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn="strong_wolfe")

    def loss():
        solver.zero_grad()
        value = (-(torch.log_softmax(D @ w, 1) * Y).sum() + 0.5 * (w ** 2).sum()) / n
        value.backward()
        return value

    solver.step(loss)
    loss()
    return w.detach(), w.grad.abs().max().item()


def chances(D, w):
    return torch.softmax(D @ w, 1).cpu().numpy().astype(float)


def cross_entropy(y, p):
    return float(-np.log(np.maximum((targets(y) * p).sum(1), 1e-12)).mean())


def fit(X_train, y_train):
    X, y, held_out, gradients = X_train, y_train, {}, []
    for a, b in inner_splits(X, y, 3):
        sim, columns, Z, F, T = prepare(X.iloc[a], y.iloc[a])
        F_v = single(columns, X.iloc[b])
        space = Components(WIDTH, False).fit(sim, Z, F, min(SIZE, len(Z) // 3))
        C, root, Y = space.place(sim.transform(X.iloc[b])["Z"], F_v), space.values.clamp(min=1e-6).sqrt(), gpu(T)
        for main in MAINS:
            for p in PENALTIES:
                w, g = logistic(features(F, space.V, root, main, p), Y, most=300)
                gradients.append(g)
                held_out.setdefault((main, p), np.zeros((len(X), 3)))[b] = chances(features(F_v, C, root, main, p), w)
        del space, C, Z, F, F_v
        torch.cuda.empty_cache()
    tried = {k: cross_entropy(y, p) for k, p in held_out.items()}
    best = min(tried, key=tried.get)
    factors, inner = choose_factors(y, held_out[best])
    sim, columns, Z, F, T = prepare(X, y)
    space = Components(WIDTH, False).fit(sim, Z, F, min(SIZE, len(Z) // 3))
    root = space.values.clamp(min=1e-6).sqrt()
    w, g = logistic(features(F, space.V, root, *best), gpu(T), most=1500)
    for name in ("Z", "F", "V"):
        setattr(space, name, getattr(space, name).cpu())
    return {"sim": sim, "columns": columns, "space": space, "root": root, "w": w, "best": best, "factors": factors, "tried": tried,
            "inner urgency": inner, "gradients": [max(gradients), g], "shares": T.mean(0)}


def place(m, X):
    space, F = back(m["space"]), single(m["columns"], X)
    return F, space.place(m["sim"].transform(X)["Z"], F)


def predict(m, X):
    F, C = place(m, X)
    p = chances(features(F, C, m["root"], *m["best"]), m["w"])
    for name in ("Z", "F", "V"):
        setattr(m["space"], name, getattr(m["space"], name).cpu())
    return NAMES[(p * m["factors"]).argmax(axis=1)], p


def explain(folds):
    saved, out = {name: load(full) for name, full in zip(("ridge on the same components", "kernel ridge"), COMPARE_TO)}, {}
    columns = [f"score {c}" for c in CLASSES]
    for f in folds:
        m, y, T = f.model, f.y_valid.to_numpy(), targets(f.y_train)
        F_v, C = place(m, f.X_valid)
        space, F, root = m["space"], single(m["columns"], f.X_train), m["root"]
        groups = groups_of(f.X_valid)
        found = {"penalties of columns and components": m["best"], "factors": m["factors"], "largest gradient, inner and final": m["gradients"],
                 "inner cross-entropy": {str(k): v for k, v in m["tried"].items()}, "inner urgency": m["inner urgency"],
                 "training": line(f.y_train, chances(features(F, space.V, root, *m["best"]), m["w"]), m["shares"])}
        for name, s in (("this model", f.class_scores), *((n, t.loc[f.X_valid.index, columns].to_numpy()) for n, t in saved.items())):
            found[f"{name}: ranking"] = line(y, s, m["shares"])
            found[f"{name}: within groups"] = by_group(y, s, groups)

        # Reason (b): the same change of loss without components.
        joint = Joint(F, space.V, space.values, gpu(T))
        found["without components, ridge: ranking"] = line(y, joint.outputs(joint.solve(0, 1.0), F_v, C), m["shares"])
        w, g = logistic(features(F, None, None, m["best"][0], None), gpu(T))
        found["without components, logistic: ranking"] = line(y, chances(features(F_v, None, None, m["best"][0], None), w), m["shares"])

        # Another thing kernel ridge cannot do with one matrix: ask the two questions one after the other, on the same components.
        D, D_v, y_t = features(F, space.V, root, *m["best"]), features(F_v, C, root, *m["best"]), f.y_train.to_numpy()
        back_ = y_t != "NO"

        def yes(rows, labels):
            """Chance of yes for validation patients, from logistic regression with two classes trained on the given rows."""
            w = torch.zeros(D.shape[1], 1, device=DEVICE, requires_grad=True)
            A, t = D[rows], gpu(labels.astype(float))[:, None]
            solver = torch.optim.LBFGS([w], max_iter=600, history_size=20, tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn="strong_wolfe")

            def loss():
                solver.zero_grad()
                value = (torch.nn.functional.binary_cross_entropy_with_logits(A @ w, t, reduction="sum") + 0.5 * (w ** 2).sum()) / len(A)
                value.backward()
                return value

            solver.step(loss)
            return torch.sigmoid(D_v @ w.detach())[:, 0].cpu().numpy().astype(float)

        everyone = torch.arange(len(D), device=DEVICE)
        returns = yes(everyone, back_)
        early = yes(torch.as_tensor(np.flatnonzero(back_), device=DEVICE), y_t[back_] == "<30")
        found["two questions on the same components: ranking"] = line(
            y, np.column_stack([1 - returns, returns * (1 - early), returns * early]), m["shares"])
        del F, C, D, D_v, joint
        torch.cuda.empty_cache()
        out[f"fold {f.number}"] = found
    return out
