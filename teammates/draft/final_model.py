"""The complete final model of the report, in one file. It needs only the two data files.

    python final_model.py

1. Turn every visit into 38 inputs. Only the visit's own record is used.
2. Train two models: repaired naive Bayes (Section 3.3) and two kernel models, for whether and for when (Section 3.4).
3. Join them with one small logistic regression per question (Section 3.5). It learns from predictions for training patients that the two models had not seen.
4. Choose one factor per class with the best macro-F1 on the same predictions, never on the test file.
5. Train both models on all training visits and write predictions_test.csv.

The outcomes of the test file are not read. checks/test_scores.py calculates the scores.
A graphics card with 8 GB is recommended: 10,000 sampled patients take several minutes there."""
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'Dataset'
SEED = 0
CLASSES = ['NO', '>30', '<30']
DIED = [11, 19, 20, 21]          # discharge codes of patients who died: always answered NO
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# The settings, chosen inside the training folds (Section 4.5)
RARE = 20                        # values seen in fewer visits are merged into one
BINS = 50                        # ranges per number in naive Bayes
PAIRS = 300                      # pairs of columns in naive Bayes
SAMPLE = int(os.environ.get('SAMPLE', 10_000))     # training patients that the kernels compare with
FACTORS = np.arange(0.4, 4.05, 0.1)


# ---------------------------------------------------------------- 1. inputs

def load(name):
    """Read one file. Only '?' is missing: 'None' in a test column means that no test was done."""
    return pd.read_csv(DATA / name, na_values='?', keep_default_na=False, low_memory=False)


DIAGNOSES = ['diag_1', 'diag_2', 'diag_3']
DIAGNOSIS_GROUPS = {   # Ranges of ICD-9 codes
    'Circulatory': [(390, 459), (785, 785)], 'Respiratory': [(460, 519), (786, 786)],
    'Digestive': [(520, 579), (787, 787)], 'Genitourinary': [(580, 629), (788, 788)],
    'Musculoskeletal': [(710, 739)], 'Cancer': [(140, 239)], 'Injury': [(800, 999)], 'Diabetes': [(250, 250)],
}


def diagnosis_group(codes):
    """Broad group of each diagnosis code. Codes outside all ranges become 'Other'."""
    number = pd.to_numeric(codes, errors='coerce')
    group = pd.Series('Other', index=codes.index)
    for name, ranges in DIAGNOSIS_GROUPS.items():
        for low, high in ranges:
            group[(number >= low) & (number < high + 1)] = name
    return group


def build_columns(data):
    """28 of the 38 model inputs. Each row uses only that encounter's own record."""
    numbers = pd.DataFrame({
        'age': data.age.str.extract(r'(\d+)', expand=False).astype(int) + 5,   # Middle of the ten-year range
        'inpatient visits': data.number_inpatient, 'emergency visits': data.number_emergency,
        'outpatient visits': data.number_outpatient, 'days in hospital': data.time_in_hospital,
        'lab tests': data.num_lab_procedures, 'procedures': data.num_procedures,
        'medications': data.num_medications, 'number of diagnoses': data.number_diagnoses,
    }).astype(float)
    categories = pd.DataFrame({
        'gender': data.gender, 'race': data.race, 'weight recorded': data.weight.notna(),
        'HbA1c': data.A1Cresult, 'glucose test': data.max_glu_serum,
        'insulin': data.insulin, 'metformin': data.metformin,
        'medication changed': data.change, 'on diabetes medication': data.diabetesMed,
        'complications': data[DIAGNOSES].apply(lambda code: code.str.contains(r'^250\.[4-8]', na=False)).any(axis=1),
        'admission type': data.admission_type_id, 'admission source': data.admission_source_id,
        'discharge': data.discharge_disposition_id, 'payer': data.payer_code, 'specialty': data.medical_specialty,
        'diagnosis group': diagnosis_group(data.diag_1),
        'diagnosis 1': data.diag_1, 'diagnosis 2': data.diag_2, 'diagnosis 3': data.diag_3,
    })
    categories = categories.astype(object).where(categories.notna(), 'missing').astype(str)
    # The patient number becomes the row label: it keeps patients together in the folds and is never an input
    return numbers.join(categories).set_index(data.patient_nbr)


def disease_columns(data):
    """Ten yes/no inputs: does a disease appear in any of the three diagnoses?"""
    groups = pd.DataFrame({d: diagnosis_group(data[d]) for d in DIAGNOSES})
    codes = data[DIAGNOSES].apply(lambda column: pd.to_numeric(column, errors='coerce'))

    def code(low, high):
        return ((codes >= low) & (codes < high)).any(axis=1).astype(str).to_numpy()

    def group(name):
        return (groups == name).any(axis=1).astype(str).to_numpy()

    return {'heart_failure': code(428, 429), 'circulatory': group('Circulatory'), 'respiratory': group('Respiratory'),
            'genitourinary': group('Genitourinary'), 'neoplasm': group('Cancer'), 'mental': code(290, 320),
            'injury': group('Injury'), 'diabetes': group('Diabetes'), 'skin': code(680, 710), 'infection': code(1, 140)}


def inputs(data):
    """All 38 inputs. Numbers must come first: the kernel for when finds the destination by its place."""
    return build_columns(data).assign(**disease_columns(data))


def died(X):
    return X.discharge.isin([str(code) for code in DIED]).to_numpy()


# ---------------------------------------------------------------- 2a. repaired naive Bayes

def as_categories(bins=BINS, rare=RARE):
    """Cut numbers into ranges and give every category value a code."""
    return make_column_transformer(
        (KBinsDiscretizer(bins, encode='ordinal', strategy='quantile', quantile_method='averaged_inverted_cdf',
                          subsample=None), make_column_selector(dtype_include='number')),
        (OrdinalEncoder(min_frequency=rare, handle_unknown='use_encoded_value', unknown_value=-1),
         make_column_selector(dtype_exclude='number')))


def tensor(values, dtype=torch.float32):
    return torch.as_tensor(values, dtype=dtype, device=DEVICE)


def count(codes, y, size):
    """Encounters with each code (rows) in each class (columns)."""
    return torch.bincount(codes * 3 + y, minlength=size * 3).reshape(size, 3).double()


def centred(parts):
    """Stack to encounters x inputs x classes. Only differences between classes matter, so centre them."""
    evidence = torch.stack(parts, dim=1)
    return (evidence - evidence.mean(dim=2, keepdim=True)).float()


def value_evidence(codes, y, new, smooth=3):
    """Log of how common each value is within each class."""
    codes, y, new = (tensor(values, torch.long) for values in (codes, y, new))
    shares, parts = torch.bincount(y) / len(y), []
    for column in range(codes.shape[1]):
        seen = count(codes[:, column], y, int(max(codes[:, column].max(), new[:, column].max())) + 1) + smooth * shares
        parts.append(torch.log(seen / seen.sum(dim=0))[new[:, column]])
    return centred(parts)


def pair_evidence(codes, y, new, pairs, smooth=10):
    """Log of how much more often two values occur together in a class than if they were unrelated."""
    codes, y, new = (tensor(values, torch.long) for values in (codes, y, new))
    sizes, parts = (torch.maximum(codes.amax(dim=0), new.amax(dim=0)) + 1).tolist(), []
    for a, b in pairs:
        seen = count(codes[:, a] * sizes[b] + codes[:, b], y, sizes[a] * sizes[b]).reshape(sizes[a], sizes[b], 3)
        expected = seen.sum(dim=1, keepdim=True) * seen.sum(dim=0, keepdim=True) / seen.sum(dim=(0, 1))
        parts.append(torch.log((seen + smooth) / (expected + smooth))[new[:, a], new[:, b]])
    return centred(parts)


def patient_parts(patients, parts=5):
    """Split rows into parts that keep each patient together."""
    return list(GroupKFold(parts, shuffle=True, random_state=SEED + 1).split(patients, groups=patients))


def held_out(evidence, codes, y, patients):
    """Evidence of the training rows, each counted without its own fifth of the patients."""
    rows, parts = [], []
    for rest, own in patient_parts(patients):
        rows.append(own)
        parts.append(evidence(codes[rest], y[rest], codes[own]))
    return torch.cat(parts)[np.argsort(np.concatenate(rows))]


def learn_weights(evidence, y, start, penalty):
    """One weight per input, shared by the classes, and one constant per class. Minimises cross-entropy."""
    y = tensor(y, torch.long)
    weights = start.clone().requires_grad_()
    constants = torch.log(torch.bincount(y) / len(y)).requires_grad_()
    optimiser = torch.optim.LBFGS([weights, constants], max_iter=500, history_size=30, line_search_fn='strong_wolfe')

    def loss():
        optimiser.zero_grad()
        total = torch.einsum('njk,j->nk', evidence, weights) + constants
        value = torch.nn.functional.cross_entropy(total, y) + (penalty * (weights - start) ** 2).sum() / 2
        value.backward()
        return value

    optimiser.step(loss)
    return weights.detach(), constants.detach()


def probabilities(evidence, weights, constants):
    total = torch.einsum('njk,j->nk', evidence, weights) + constants
    return total.double().softmax(dim=1).cpu().numpy()


def pair_scores(evidence, errors, codes, y, patients):
    """How consistently does the evidence of each pair push towards correcting the errors? (a z-value)"""
    pairs, errors = list(combinations(range(codes.shape[1]), 2)), tensor(errors)
    total = squares = 0
    for rest, own in patient_parts(patients):
        push = torch.einsum('njk,nk->nj', evidence(codes[rest], y[rest], codes[own], pairs), errors[own])
        total, squares = total + push.sum(dim=0), squares + push.square().sum(dim=0)
    return pd.Series((total / squares.sqrt()).cpu(), index=pd.MultiIndex.from_tuples(pairs))


class NaiveBayes:
    """Naive Bayes on categories, with two optional repairs: a weight per column, and evidence for pairs of columns."""
    def __init__(self, weighted=True, n_pairs=PAIRS, bins=BINS, rare=RARE, smooth=3, pair_smooth=10,
                 column_penalty=1e-5, pair_penalty=1e-3):
        self.weighted, self.n_pairs, self.penalties = weighted, n_pairs, (column_penalty, pair_penalty)
        self.categories = as_categories(bins, rare)
        self.values = lambda *args: value_evidence(*args, smooth=smooth)
        self.joint = lambda *args: pair_evidence(*args, smooth=pair_smooth)

    def encode(self, X):
        return self.categories.transform(X).astype(int) + 1   # 0 is kept for values never seen in training

    def fit(self, X, y):
        self.categories.fit(X)
        self.codes, self.y, self.pairs = self.encode(X), y, []
        self.weights = torch.ones(X.shape[1], device=DEVICE)   # Every column counts fully in basic naive Bayes
        self.constants = tensor(np.log(np.bincount(y) / len(y)))
        if self.weighted:
            self.repair(X.index)
        return self

    def repair(self, patients):
        """Learn the column weights, then add the pairs that best correct the remaining errors."""
        evidence = held_out(self.values, self.codes, self.y, patients)
        columns = len(self.weights)
        self.weights, self.constants = learn_weights(evidence, self.y, self.weights, self.penalties[0])
        self.fitted = probabilities(evidence, self.weights, self.constants)
        if self.n_pairs:
            self.scores = pair_scores(self.joint, np.eye(3)[self.y] - self.fitted, self.codes, self.y, patients)
            self.pairs = list(self.scores.nlargest(self.n_pairs).index)
            joint = held_out(lambda *args: self.joint(*args, self.pairs), self.codes, self.y, patients)
            # A pair starts from no effect and needs evidence to earn a weight
            start = torch.cat([torch.ones(columns, device=DEVICE), torch.zeros(self.n_pairs, device=DEVICE)])
            penalty = torch.where(start == 1, self.penalties[0], self.penalties[1])
            self.weights, self.constants = learn_weights(torch.cat([evidence, joint], dim=1), self.y, start, penalty)

    def predict_proba(self, X):
        new = self.encode(X)
        evidence = self.values(self.codes, self.y, new)
        if self.pairs:
            evidence = torch.cat([evidence, self.joint(self.codes, self.y, new, self.pairs)], dim=1)
        return probabilities(evidence, self.weights, self.constants)


# ---------------------------------------------------------------- 2b. kernels

def indicators(rare=RARE):
    """Scaled numbers, and one 0/1 column per category value. Values with fewer than `rare` rows share a column."""
    return make_column_transformer(
        (StandardScaler(), make_column_selector(dtype_include='number')),
        (OneHotEncoder(min_frequency=rare, handle_unknown='infrequent_if_exist', dtype=np.float32),
         make_column_selector(dtype_exclude='number')))


class StretchedColumns:
    """Scaled numbers and 0/1 columns, each multiplied by its importance to the given power."""
    def __init__(self, destination_pairs=False, power=0.5, ridge=100, rare=RARE):
        self.destination_pairs, self.power, self.ridge = destination_pairs, power, ridge
        self.table = indicators(rare)
        self.categories = as_categories()

    def fit_transform(self, X, y):
        Z = self.table.fit_transform(X).toarray()
        if self.destination_pairs:
            self.codes, self.y = self.categories.fit_transform(X).astype(int) + 1, y
            place = list(X).index('discharge')
            self.pairs = [(column, place) for column in range(X.shape[1]) if column != place]
            evidence = held_out(lambda *args: pair_evidence(*args, self.pairs), self.codes, y, X.index)
            self.scale = StandardScaler().fit(self.contrasts(evidence))
            Z = np.hstack([Z, self.scale.transform(self.contrasts(evidence))])
        targets = StandardScaler().fit_transform(np.eye(3)[y])
        importance = np.linalg.norm(Ridge(alpha=self.ridge).fit(Z, targets).coef_, axis=0)
        self.stretch = (importance ** self.power).astype(np.float32)
        return Z.astype(np.float32) * self.stretch

    def transform(self, X):
        Z = self.table.transform(X).toarray()
        if self.destination_pairs:
            evidence = pair_evidence(self.codes, self.y, self.categories.transform(X).astype(int) + 1, self.pairs)
            Z = np.hstack([Z, self.scale.transform(self.contrasts(evidence))])
        return Z.astype(np.float32) * self.stretch

    @staticmethod
    def contrasts(evidence):
        """Evidence for <30 over >30, and for >30 over NO."""
        return (evidence[:, :, 1:] - evidence[:, :, :2]).flatten(start_dim=1).cpu().numpy()


class KernelRidge:
    """Ridge regression on the similarity of each patient to a random sample of training patients (Nystrom)."""
    def __init__(self, width, penalty, sample=SAMPLE, seed=SEED):
        self.width, self.penalty, self.size, self.seed = width, penalty, sample, seed

    def fit(self, Z, target):
        chosen = np.random.default_rng(self.seed).choice(len(Z), min(self.size, len(Z)), replace=False)
        self.sample = tensor(Z[chosen])
        self.scale = 2 * self.width * torch.pdist(self.sample[:3000]).square().median()
        # Rewrite the similarities as ordinary features. Tiny eigenvalues are rounding error, so they are dropped
        values, vectors = torch.linalg.eigh(self.similarity(self.sample.double()))
        keep = values > 1e-6 * values.max()
        self.to_features = (vectors[:, keep] / values[keep].sqrt()).float()
        self.mean, products, cross = target.mean(), 0, 0
        for rows in self.batches(Z):
            features = self.similarity(tensor(Z[rows])) @ self.to_features
            products = products + (features.T @ features).double()
            cross = cross + (features.T @ tensor(target[rows] - self.mean)).double()
        penalty = self.penalty * torch.eye(len(products), device=DEVICE, dtype=torch.float64)
        self.weights = self.to_features @ torch.linalg.solve(products + penalty, cross).float()
        return self

    def similarity(self, Z):
        """1 for identical patients, falling towards 0 as they differ."""
        return torch.exp(-torch.cdist(Z, self.sample.to(Z.dtype)).square() / self.scale)

    @staticmethod
    def batches(Z, size=8000):
        return [slice(start, start + size) for start in range(0, len(Z), size)]

    def predict(self, Z):
        outputs = [self.similarity(tensor(Z[rows])) @ self.weights for rows in self.batches(Z)]
        return self.mean + torch.cat(outputs).double().cpu().numpy()


class TwoKernels:
    """One kernel model for whether a patient returns, and one for when, joined into three probabilities."""
    def __init__(self, whether=(0.5, 3), when=(2, 3), sample=SAMPLE, limit=0.01, seed=SEED,
                 whether_pairs=False, when_pairs=True, **columns):
        self.limit = limit
        self.columns = {'whether': StretchedColumns(whether_pairs, **columns), 'when': StretchedColumns(when_pairs, **columns)}
        self.models = {'whether': KernelRidge(*whether, sample, seed), 'when': KernelRidge(*when, sample, seed)}

    def fit(self, X, y):
        back = y > 0
        self.models['whether'].fit(self.columns['whether'].fit_transform(X, y), back.astype(float))
        self.models['when'].fit(self.columns['when'].fit_transform(X, y)[back], (y[back] == 2).astype(float))
        return self

    def outputs(self, X):
        return {question: self.models[question].predict(self.columns[question].transform(X)) for question in self.models}

    def predict_proba(self, X):
        whether, when = (np.clip(output, self.limit, 1 - self.limit) for output in self.outputs(X).values())
        return np.column_stack([1 - whether, whether * (1 - when), whether * when])


# ---------------------------------------------------------------- 3. joining, 4. factors

def fit_predict(model, X, y, X_new):
    """Fit to the patients who lived, then predict. Patients who died always get NO."""
    model.fit(X[~died(X)], y[~died(X)])
    P = model.predict_proba(X_new)
    P[died(X_new)] = [1, 0, 0]
    return P


def two_questions(P):
    """Log-odds of whether and of when, from three probabilities."""
    P = np.clip(P, 1e-6, 1)
    return np.log((P[:, 1] + P[:, 2]) / P[:, 0]), np.log(P[:, 2] / P[:, 1])


class Join:
    """One small logistic regression per question, with one weight for each model."""
    def questions(self, predictions):
        both = [two_questions(P) for P in predictions]
        return [np.column_stack([model[question] for model in both]) for question in (0, 1)]

    def fit(self, predictions, y):
        whether, when = self.questions(predictions)
        back = y > 0
        self.whether = LogisticRegression(C=1e6).fit(whether, back)
        self.when = LogisticRegression(C=1e6).fit(when[back], y[back] == 2)
        return self

    def predict_proba(self, predictions):
        whether, when = self.questions(predictions)
        p, q = self.whether.predict_proba(whether)[:, 1], self.when.predict_proba(when)[:, 1]
        return np.column_stack([1 - p, p * (1 - q), p * q])


def macro_f1(y, chosen):
    """Mean F1 of the three classes. Written with counts because the search below calls it thousands of times."""
    table = np.bincount(3 * y + chosen, minlength=9).reshape(3, 3)
    return np.mean(2 * table.diagonal() / (table.sum(axis=0) + table.sum(axis=1)))


def best_factors(y, P):
    options = [(1, late, early) for late in FACTORS for early in FACTORS]
    return np.round(max(options, key=lambda factors: macro_f1(y, (P * factors).argmax(axis=1))), 1)


# ---------------------------------------------------------------- 5. the complete run

def main():
    train, test = load('diabetic_data_training.csv'), load('diabetic_data_test.csv').drop(columns='readmitted')
    X, y, X_test = inputs(train), train.readmitted.map(CLASSES.index).to_numpy(), inputs(test)
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, groups=X.index))

    unseen, new = [], []
    for make in (NaiveBayes, TwoKernels):
        P = np.empty((len(y), 3))
        for fit, held in folds:
            P[held] = fit_predict(make(), X.iloc[fit], y[fit], X.iloc[held])
        unseen.append(P)
        new.append(fit_predict(make(), X, y, X_test))
        print(make.__name__, 'trained', flush=True)

    alive = ~died(X)
    join = Join().fit([P[alive] for P in unseen], y[alive])
    P_train, P_test = join.predict_proba(unseen), join.predict_proba(new)
    P_train[~alive], P_test[died(X_test)] = [1, 0, 0], [1, 0, 0]
    factors = best_factors(y, P_train)
    print('weights for whether', join.whether.coef_[0].round(3), 'and for when', join.when.coef_[0].round(3), 'factors', factors)

    answers = np.array(CLASSES)[(P_test * factors).argmax(axis=1)]
    table = pd.DataFrame(P_test, columns=[f'P({c})' for c in CLASSES]).assign(answer=answers)
    table.insert(0, 'encounter_id', test.encounter_id.to_numpy())
    table.to_csv(HERE / 'predictions_test.csv', index=False)


if __name__ == '__main__':
    main()
