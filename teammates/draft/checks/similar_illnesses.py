"""Similar illnesses share evidence, in the final model (38 inputs). Max's idea: two illnesses are similar if their patients are.
Naive Bayes gets the group of each diagnosis (20 groups), and the kernel for when gets each illness's place on the similarity scales.
Learned from the training rows only, without outcomes. Joined by a plain average, so the change is easy to see.
python similar_illnesses.py <merge limit> <pairs> <version> ...     without, similar, swapped (the same places dealt to the wrong illnesses)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.argv, ARGS = [sys.argv[0], *sys.argv[1:3]], sys.argv[3:]
from final_run import *
from diagnoses import Groups, Illness
SHARE = 0.2      # share of the typical squared distance that comes from the illness scales. Max's model chose 0.2 in four of five folds
raw = lambda X: X.rename(columns={f'diagnosis {i}': f'diag_{i}' for i in (1, 2, 3)}).replace('missing', '?')

class WithScales(StretchedColumns):
    """The columns of the kernel for when, plus the illness scales."""
    def __init__(self, deal): super().__init__(True, rare=RARE); self.deal = deal; self.categories = as_categories(50, RARE)
    def fit_transform(self, X, y):
        self.scales = Illness(raw(X).reset_index(drop=True), by_place=False, deal=self.deal)
        Z, S = super().fit_transform(X, y), self.scales(raw(X).reset_index(drop=True)).toarray()
        # twice the total variance is the mean squared distance between two patients
        self.size = np.sqrt(SHARE / (1 - SHARE) * Z.var(axis=0).sum() / S.var(axis=0).sum())
        return np.hstack([Z, S * self.size]).astype(np.float32)
    def transform(self, X):
        return np.hstack([super().transform(X), self.scales(raw(X).reset_index(drop=True)).toarray() * self.size]).astype(np.float32)

class Average:
    def __init__(self, version): self.deal, self.told = (1 if version == 'swapped' else None), version != 'without'
    def add(self, X): return X.assign(**{f'group {i}': self.groups(raw(X))[f'diag_{i} group'].to_numpy() for i in (1, 2, 3)}) if self.told else X
    def fit(self, X, y):
        if self.told: self.groups = Groups(raw(X).reset_index(drop=True), deal=self.deal)
        self.nb, self.k = nb().fit(self.add(X), y), kernels()
        if self.told: self.k.columns['when'] = WithScales(self.deal)
        self.k.fit(X, y); return self
    def predict_proba(self, X):
        self.both = self.nb.predict_proba(self.add(X)), self.k.predict_proba(X); return np.mean(self.both, axis=0)

if __name__ == '__main__':
    for version in ARGS:
        path, start = OUT / f'illnesses_{version}.npy', time.time()
        if path.exists(): print(version, 'already done'); continue
        P = cross_validate(lambda: Average(version), data); np.save(path, P)
        back = y > 0; q = P[:, 2] / P[:, 1:].sum(1)
        when = [log_loss(y[h][back[h]] == 2, q[h][back[h]]) for _, h in FOLDS]
        print(version, round(losses(P).mean(), 5), losses(P).round(5).tolist(), 'when', np.round(when, 5).tolist(), f'{time.time() - start:.0f}s', flush=True)
