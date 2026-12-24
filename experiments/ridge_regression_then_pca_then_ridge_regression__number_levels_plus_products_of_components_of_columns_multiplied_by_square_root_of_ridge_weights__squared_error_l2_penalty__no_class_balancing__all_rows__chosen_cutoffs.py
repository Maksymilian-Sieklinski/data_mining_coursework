"""Products of principal components, where columns that matter for readmission count more in the PCA."""
import numpy as np

from experiments.pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    CLASSES, Space, choose, describe, fit_products, gains, outputs, targets)

NAME = "ridge_regression_then_pca_then_ridge_regression__number_levels_plus_products_of_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than with products of plain principal components.
Why: PCA keeps what is common, not what matters. Died and rehabilitation are rare (2% of visits each), so 50 components keep about a tenth of
their variance, although they caused most of the loss for <30 under compression. Multiplying each column by the square root of its
ridge weight, which already helped the RBF kernel, makes such columns large, so they enter the leading components and
their products with other columns become available.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if the chosen components do not keep at least half of the
variance of both codes, if the same weights given to the wrong columns gain as much, or if adding products of the
discharge codes with the components still raises <30 by 0.002 or more."""
COMPARE_TO = ["pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 3, 5, 6, 8]
MEMORY_GB = 10
GPU = True


def fit(X_train, y_train):
    return fit_products(X_train, y_train, 0.5)


def predict(model, X):
    s = outputs(model, X)
    return choose(s, model["factors"]), s


def explain(folds):
    out = {}
    for f in folds:
        found, y, T = describe(f), f.y_valid.to_numpy(), targets(f.y_train)
        found["gain with weights given to the wrong columns"] = gains(Space(0.5, "shuffled weights").fit(f.X_train, T), f, T, y)[0]
        found["gain with the full weight instead of its square root"] = gains(Space(1.0).fit(f.X_train, T), f, T, y)[0]
        size = f.model["space"].size
        names = np.array(f.model["space"].columns.names)
        found["columns made largest"] = [f"{names[j]} {size[j]:.1f}" for j in np.argsort(-size)[:15]]
        out[f"fold {f.number}"] = found
    return out
