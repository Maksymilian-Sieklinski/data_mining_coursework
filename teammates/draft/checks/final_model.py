"""The final model on the five folds: naive Bayes, the two kernels, and the learned join. Saves after every fold, so it can be stopped and continued.
python final_model.py 20 300"""
from final_run import *
if __name__ == '__main__':
    (OUT / 'folds').mkdir(exist_ok=True)
    for k, (fit, held) in enumerate(FOLDS):
        path, start = OUT / 'folds' / f'{k}.npz', time.time()
        if path.exists(): continue
        rows = fit[~died(data.iloc[fit])]; A, a, B = data.iloc[rows], y[rows], data.iloc[held]
        def parts(X, t, new):
            """Probabilities of both models for new patients, and the kernels' outputs before they are limited."""
            k = kernels().fit(X, t); raw = k.outputs(new); p, q = (np.clip(raw[c], k.limit, 1 - k.limit) for c in ('whether', 'when'))
            return nb().fit(X, t).predict_proba(new), np.column_stack([1 - p, p * (1 - q), p * q]), np.column_stack([raw['whether'], raw['when']])
        seen = [np.empty((len(a), 3)) for _ in range(2)]        # training patients, predicted by models that were not trained on them
        for rest, own in patient_parts(A.index, parts=3):
            for whole, new in zip(seen, parts(A.iloc[rest], a[rest], A.iloc[own])): whole[own] = new
        inputs = lambda Ps: [np.column_stack([two_questions(P)[c] for P in Ps]) for c in (0, 1)]
        back, (v0, v1) = a > 0, inputs(seen)
        join = [LogisticRegression(C=1e6).fit(v0, back), LogisticRegression(C=1e6).fit(v1[back], a[back] == 2)]
        P_nb, P_k, raw = parts(A, a, B)
        p, q = (j.predict_proba(v)[:, 1] for j, v in zip(join, inputs([P_nb, P_k])))
        P = np.column_stack([1 - p, p * (1 - q), p * q])
        for Q in (P, P_nb, P_k): Q[died(B)] = [1, 0, 0]
        np.savez(path, joined=P, nb=P_nb, kernels=P_k, raw=raw, weights=np.array([[*j.coef_[0], j.intercept_[0]] for j in join]))
        L = lambda Q: round(log_loss(y[held], Q, labels=[0, 1, 2]), 5)
        print('fold', k + 1, 'nb', L(P_nb), 'kernels', L(P_k), 'average', L((P_nb + P_k) / 2), 'joined', L(P), 'weights', np.round([j.coef_[0] for j in join], 3).tolist(), f'{time.time() - start:.0f}s', flush=True)
    folds = [np.load(OUT / 'folds' / f'{k}.npz') for k in range(5)]
    for name in ('joined', 'kernels'):
        whole = np.empty((len(y), 3))
        for (_, held), f in zip(FOLDS, folds): whole[held] = f[name]
        np.save(OUT / f'{name}.npy', whole)
    json.dump([f['weights'].tolist() for f in folds], open(OUT / 'joined_weights.json', 'w'))
    raw = np.concatenate([f['raw'] for f in folds]); print('outside 0 to 1', ((raw < 0) | (raw > 1)).mean(axis=0))
