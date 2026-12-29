"""All models of the report with the final inputs (38), on the five folds. Every prediction is saved in final_run/.
python final_run.py <merge limit> <number of pairs> <job> ...      jobs are the keys of JOBS"""
import sys, time, json
import meyer_model as M
from columns import *
from sklearn.linear_model import LogisticRegression
import os
RARE, PAIRS, SAMPLE = int(sys.argv[1]), int(sys.argv[2]), int(os.environ.get('SAMPLE', 10000))
data = VARIANTS['ten disease flags'](); M.X = data
M.indicators.__defaults__ = (RARE,); M.as_categories.__defaults__ = (50, RARE)
OUT = HERE / 'final_run'; OUT.mkdir(exist_ok=True)
nb = lambda **k: NaiveBayes(**{'rare': RARE, 'n_pairs': PAIRS, **k})
def kernels(**k):
    model = TwoKernels(**{'rare': RARE, 'sample': SAMPLE, **k})
    for part in model.columns.values(): part.categories = as_categories(50, RARE)
    return model

def two_questions(P):
    """Log-odds of whether and of when, from three probabilities."""
    P = np.clip(P, 1e-6, 1); return np.log((P[:, 1] + P[:, 2]) / P[:, 0]), np.log(P[:, 2] / P[:, 1])

class Joined:
    """Naive Bayes and the kernels, joined by one small logistic regression for whether and one for when.
    It learns from training patients that neither part was trained on (three splits by patient)."""
    weights = []
    def make(self): return [nb(), kernels()]
    def inputs(self, parts, X):
        pairs = [two_questions(p.predict_proba(X)) for p in parts]; return [np.column_stack([a[k] for a in pairs]) for k in (0, 1)]
    def fit(self, X, y):
        seen = [np.empty((len(y), 2)) for _ in range(2)]
        for rest, own in patient_parts(X.index, parts=3):
            parts = [p.fit(X.iloc[rest], y[rest]) for p in self.make()]
            for whole, new in zip(seen, self.inputs(parts, X.iloc[own])): whole[own] = new
        back = y > 0
        self.join = [LogisticRegression(C=1e6).fit(seen[0], back), LogisticRegression(C=1e6).fit(seen[1][back], y[back] == 2)]
        Joined.weights.append([[*j.coef_[0].tolist(), float(j.intercept_[0])] for j in self.join])
        self.parts = [p.fit(X, y) for p in self.make()]
        return self
    def predict_proba(self, X):
        p, q = (j.predict_proba(v)[:, 1] for j, v in zip(self.join, self.inputs(self.parts, X)))
        return np.column_stack([1 - p, p * (1 - q), p * q])

def random_pairs(seed):
    """Naive Bayes whose pairs are drawn at random instead of chosen."""
    def run():
        real, rng = M.pair_scores, np.random.default_rng(seed)
        M.pair_scores = lambda evidence, errors, codes, *_: (lambda p: pd.Series(rng.random(len(p)), index=pd.MultiIndex.from_tuples(p)))(list(M.combinations(range(codes.shape[1]), 2)))
        try: return cross_validate(nb, data)
        finally: M.pair_scores = real
    return run

cv = lambda make: lambda: cross_validate(make, data)
JOBS = {'logistic': cv(logistic), 'logistic_balanced': cv(lambda: logistic(class_weight='balanced')),
        'nb_basic': cv(lambda: nb(weighted=False)), 'nb_weights': cv(lambda: nb(n_pairs=0)), 'nb_pairs': cv(nb),
        **{f'nb_random_{s}': random_pairs(s) for s in range(5)},
        'networks': cv(networks), 'kernels': cv(kernels), 'joined': cv(Joined),
        'kernels_other': cv(lambda: kernels(whether=(1, 3), when=(4, 3), power=0.75, when_pairs=False)),
        'kernels_neither': cv(lambda: kernels(when_pairs=False)), 'kernels_whether': cv(lambda: kernels(whether_pairs=True, when_pairs=False)),
        'kernels_both': cv(lambda: kernels(whether_pairs=True)), **{f'kernels_power_{p}': cv(lambda p=p: kernels(power=p)) for p in (0, 0.25, 0.5, 0.75, 1)}}
if __name__ == '__main__':
    for job in sys.argv[3:]:
        path, start = OUT / (f'{job}.npy' if SAMPLE == 10000 else f'{job}_sample_{SAMPLE}.npy'), time.time()
        if path.exists(): print(job, 'already done'); continue
        P = JOBS[job](); np.save(path, P.astype(np.float64))
        if job == 'joined': json.dump(Joined.weights, open(OUT / 'joined_weights.json', 'w'))
        print(job, round(losses(P).mean(), 5), losses(P).round(5).tolist(), f'{time.time() - start:.0f}s', flush=True)
