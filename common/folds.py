"""Splits that keep all visits of a patient together and class shares similar."""
import numpy as np

from common.data import CLASSES, patients_of

SEED = 0


def assign_folds(patients, y, n_folds, seed=SEED):
    """Returns the fold number of every row.

    Patients are shuffled, sorted by how many visits of each class they have, and dealt out like
    cards. Patients with the same history of classes are thus spread evenly over the folds.
    """
    patients, y = np.asarray(patients), np.asarray(y)
    unique, patient = np.unique(patients, return_inverse=True)
    visits = np.zeros((len(unique), len(CLASSES)), dtype=int)
    for column, name in enumerate(CLASSES):
        np.add.at(visits[:, column], patient[y == name], 1)
    order = np.random.default_rng(seed).permutation(len(unique))
    order = order[np.lexsort(visits[order].T)]
    fold = np.empty(len(unique), dtype=int)
    fold[order] = np.arange(len(unique)) % n_folds
    return fold[patient]


def _positions(fold, n_folds):
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(n_folds)]


def outer_folds(X, y):
    """The 5 folds of every experiment, as (training positions, validation positions).

    X and y must be the complete training data, as given by `load_training`.
    """
    return _positions(assign_folds(patients_of(X), y, 5), 5)


def inner_splits(X_train, y_train, n_splits=5):
    """Splits for model selection inside `fit`, as (training positions, validation positions).

    Use them with .iloc. X_train must still have its original index. Split first and oversample
    afterwards, only in the training part.
    """
    # Another seed than the outer folds, so that the two splits are unrelated.
    return _positions(assign_folds(patients_of(X_train), y_train, n_splits, SEED + 1), n_splits)
