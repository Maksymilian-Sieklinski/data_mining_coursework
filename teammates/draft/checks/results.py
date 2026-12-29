"""Everything the Results and Test sections quote. Cross-validation: naive Bayes and the kernels on five folds, joined by a logistic regression per question
that is learned from the predictions for the other four folds. Test file: the predictions of test_run.py."""
import sys; sys.argv = ['x', '20', '300']
from final_run import *
GRID = M.GRID = np.arange(0.4, 4.05, 0.1)
F = OUT / 'kernels.npy' if (OUT / 'kernels.npy').exists() else OUT / 'kernels_from_pc.npy'
nbP, kP = np.load(OUT / 'nb_pairs.npy'), np.load(F); J, W = np.empty_like(nbP), []
alive = ~died(data); V = [np.column_stack([two_questions(P)[c] for P in (nbP, kP)]) for c in (0, 1)]
for f, h in FOLDS:
    f = f[alive[f]]; g = f[y[f] > 0]; js = [LogisticRegression(C=1e6).fit(V[0][f], y[f] > 0), LogisticRegression(C=1e6).fit(V[1][g], y[g] == 2)]
    p, q = (j.predict_proba(v[h])[:, 1] for j, v in zip(js, V)); J[h] = np.column_stack([1 - p, p * (1 - q), p * q]); W.append([j.coef_[0].round(3).tolist() for j in js])
J[~alive] = [1, 0, 0]; np.save(OUT / 'final_joined_quick.npy', J)
def scores(t, P, chosen=None):
    b = t > 0; r = {'log-loss': log_loss(t, P, labels=[0, 1, 2]), 'macro AUC': roc_auc_score(t, P, multi_class='ovr'), '<30 AUC': roc_auc_score(t == 2, P[:, 2]), 'whether': roc_auc_score(b, 1 - P[:, 0]), 'when': roc_auc_score(t[b] == 2, P[b, 2] / P[b, 1:].sum(1))}
    if chosen is not None: r.update({k: float(v) for k, v in judge(t, chosen).items()})
    return r
if __name__ == '__main__':
    L = np.load(OUT / 'logistic.npy'); av = (nbP + kP) / 2; shares = np.empty((len(y), 3))
    for f, h in FOLDS: shares[h] = np.bincount(y[f]) / len(f)
    print('weights', W); tab = {}
    for n, P in {'shares': shares, 'logistic': L, 'nb': nbP, 'kernels': kP, 'networks': np.load(OUT / 'networks.npy'), 'average': av, 'joined': J}.items():
        d = [scores(y[h], P[h]) for _, h in FOLDS]; w, fac = decide(P); tab[n] = {**pd.DataFrame(d).mean().to_dict(), **judge(y, w), 'factors': fac[0].tolist()}
    print(pd.DataFrame(tab).T.to_string(float_format=lambda v: f'{v:.4f}'))
    for a, b in (('average', av), ('kernels', kP), ('nb', nbP), ('logistic', L)): print('joined minus', a, (losses(J) - losses(b)).mean().round(5), (losses(J) - losses(b)).round(5).tolist())
    print('average minus kernels', (losses(av) - losses(kP)).round(5).tolist())
    w, fac = decide(J); print('factors', [x.tolist() for x in fac], 'likeliest', judge(y, J.argmax(1))); print('confusion %\n', confusion_matrix(y, w, normalize='true').round(3)); print(confusion_matrix(y, J.argmax(1), normalize='true').round(3))
    home, past = (data.discharge == '1').to_numpy(), data['inpatient visits'].to_numpy()
    for n, m in {'none, home': (past == 0) & home, 'none, elsewhere': (past == 0) & ~home, '1-3': (past >= 1) & (past <= 3), '4+': past >= 4}.items():
        b = m & (y > 0); q = J[:, 2] / J[:, 1:].sum(1).clip(1e-9); print(n, '<30', (m & (y == 2)).sum(), 'found', ((w == 2) & m & (y == 2)).sum(), 'recall', (w[m & (y == 2)] == 2).mean().round(3), 'precision', (y[m & (w == 2)] == 2).mean().round(3), 'when AUC', roc_auc_score(y[b] == 2, q[b]), 'whether', roc_auc_score(y[m] > 0, 1 - J[m, 0]))
    o, p = calibration_curve(y[alive] == 2, J[alive, 2], n_bins=10, strategy='quantile'); print('calibration <30', p.round(3), o.round(3))
    risk = 1 - J[:, 0]; k = pd.qcut(risk[alive], 10, labels=False); print('returned by tenth of risk', [(y[alive][k == i] > 0).mean().round(2) for i in range(10)])
    for name, col in {'sex': data.gender, 'race': data.race, 'age': pd.cut(data.age, [0, 50, 70, 100]).astype(str)}.items():
        for g, idx in pd.Series(range(len(y))).groupby(col.to_numpy()): 
            i = idx.to_numpy()
            if (y[i] == 2).sum() >= 100: print(name, g, len(i), '<30 AUC', roc_auc_score(y[i] == 2, J[i, 2]), 'recall', (w[i][y[i] == 2] == 2).mean().round(3), 'share answered <30', (w[i] == 2).mean().round(3), 'share <30', (y[i] == 2).mean().round(3))
