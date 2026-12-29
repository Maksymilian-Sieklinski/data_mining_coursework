"""How the numbers are cut into ranges for naive Bayes: which values share a range."""
from meyer_model import *
t = as_categories(); codes = t.fit_transform(X)
for i, c in enumerate(X.select_dtypes('number').columns):
    g = pd.DataFrame({'v': X[c].to_numpy(), 'r': codes[:, i]}).groupby('r').v.agg(['min', 'max', 'size'])
    print(c, len(g), [(f"{int(a)}" if a == b else f"{int(a)}-{int(b)}") + f" {n/len(X):.0%}" for a, b, n in g.itertuples(index=False)][:14])
print('kinds of complication', {k: int(train[DIAGNOSES].apply(lambda s: s.str.startswith(f'250.{k}', na=False)).any(axis=1).sum()) for k in '45678'})
