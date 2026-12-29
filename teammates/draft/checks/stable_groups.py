"""Do groups of patients on columns stretched by importance help logistic regression? And what are the groups made of?"""
import sys; sys.argv = ['x', '20', '300']
from final_run import *
from scipy import sparse
ref, r = losses(np.load(OUT / 'logistic.npy')), {k: np.empty((len(y), 3)) for k in (2, 8, 20)}; r_own = []
for f, h in FOLDS:
    f = f[~died(data.iloc[f])]; S = StretchedColumns(rare=RARE); A, B = S.fit_transform(data.iloc[f], y[f]), S.transform(data.iloc[h]); I = indicators(RARE).fit(data.iloc[f]); U, V = I.transform(data.iloc[f]), I.transform(data.iloc[h])
    for k in r:
        g = KMeans(k, n_init=3, random_state=SEED).fit(A); one = np.eye(k); P = LogisticRegression(C=0.03, max_iter=1000).fit(sparse.hstack([U, one[g.predict(A)]]).tocsr(), y[f]).predict_proba(sparse.hstack([V, one[g.predict(B)]]).tocsr())
        P[died(data.iloc[h])] = [1, 0, 0]; r[k][h] = P
        if k == 2 and not r_own:
            c = g.cluster_centers_; d = (c[0] - c[1]) ** 2; n = S.table.get_feature_names_out(); r_own = [(n[i], round(d[i] / d.sum(), 2)) for i in np.argsort(-d)[:5]]
json.dump({k: (losses(P) - ref).tolist() for k, P in r.items()}, open(OUT / 'redo_stable_groups.json', 'w'))
for k, P in r.items(): print(k, 'groups: change', (losses(P) - ref).mean().round(5), (losses(P) - ref).round(5).tolist())
print('what separates the two groups', r_own)
