"""20 stable groups of patients (k-means on stretched columns, learned on training rows) as one more column:
for logistic regression on ranges instead of numbers, and for our naive Bayes with pairs. Each against itself without the groups."""
import sys; sys.argv = ['x', '20', '300']
from final_run import *
ranges = lambda: logistic(make_pipeline(as_categories(50, RARE), OneHotEncoder(handle_unknown='ignore', dtype=np.float32)))
class WithGroups:
    def __init__(self, make): self.make = make
    def fit(self, X, y):
        self.S = StretchedColumns(rare=RARE); self.g = KMeans(20, n_init=3, random_state=SEED).fit(self.S.fit_transform(X, y)); self.m = self.make(); self.m.fit(self.add(X), y); return self
    def add(self, X): return X.assign(**{'patient group': self.g.predict(self.S.transform(X)).astype(str)})
    def predict_proba(self, X): return self.m.predict_proba(self.add(X))
a = losses(cross_validate(ranges, data)); print('logistic on ranges', a.mean().round(5), flush=True)
b = losses(cross_validate(lambda: WithGroups(ranges), data)); print('  with groups', (b - a).mean().round(5), (b - a).round(5).tolist(), flush=True)
c = losses(np.load(OUT / 'nb_pairs.npy')); P = cross_validate(lambda: WithGroups(nb), data); np.save(OUT / 'nb_pairs_groups.npy', P); d = losses(P); print('naive Bayes with groups', (d - c).mean().round(5), (d - c).round(5).tolist(), flush=True)
