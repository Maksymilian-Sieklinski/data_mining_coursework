"""Every score of the merged report, from the predictions saved in final_run/. Trains nothing big."""
import sys; sys.argv = ['x', '20', '300']
from final_run import *
GRID = M.GRID = np.arange(0.4, 4.05, 0.1)
P = {p.stem: np.load(p) for p in sorted(OUT.glob('*.npy'))}
if 'kernels' in P: P['average'] = (P['nb_pairs'] + P['kernels']) / 2
S = lambda k: f'kernels_{k}_sample_5000'
if S('power_0.5') in P and S('other') in P: P['two kernel models'] = (P[S('power_0.5')] + P[S('other')]) / 2
if 'joined' in P and 'networks' in P: P['joined + networks'] = (2 * P['joined'] + P['networks']) / 3
back = y > 0; m = lambda f: np.mean([f(h) for _, h in FOLDS])
when = lambda Q: Q[:, 2] / Q[:, 1:].sum(1)
shares = np.empty((len(y), 3))
for f, h in FOLDS: shares[h] = np.bincount(y[f]) / len(f)
P['class shares'] = shares
rows = {k: {'log-loss': losses(Q).mean(), 'macro AUC': m(lambda h: roc_auc_score(y[h], Q[h], multi_class='ovr')), '<30 AUC': m(lambda h: roc_auc_score(y[h] == 2, Q[h, 2])),
            'whether': m(lambda h: roc_auc_score(back[h], 1 - Q[h, 0])), 'when': m(lambda h: roc_auc_score(y[h][back[h]] == 2, when(Q)[h][back[h]])),
            'when by risk of returning': m(lambda h: roc_auc_score(y[h][back[h]] == 2, 1 - Q[h, 0][back[h]]))} for k, Q in P.items()}
print(pd.DataFrame(rows).T.round(4).to_string())
def versus(a, b):
    if a in P and b in P: d = losses(P[a]) - losses(P[b]); print(f'{a} - {b}: {d.mean():+.5f}', d.round(5).tolist())
for a, b in [('nb_weights', 'nb_basic'), ('nb_pairs', 'nb_weights'), ('nb_pairs', 'logistic'), ('average', 'kernels'), ('average', 'nb_pairs'), ('joined', 'average'), ('joined', 'kernels'), ('joined', 'nb_pairs'),
             ('two kernel models', S('power_0.5')), ('joined + networks', 'joined'), ('illnesses_similar', 'average'), ('illnesses_swapped', 'average'),
             *[(f'nb_random_{i}', 'nb_pairs') for i in range(5)], *[(S(f'power_{p}'), S('power_0')) for p in (0.25, 0.5, 0.75, 1)], *[(a, S('neither')) for a in (S('power_0.5'), S('whether'), S('both'))]]: versus(a, b)
for k in ('logistic', 'logistic_balanced', 'joined', 'average'):
    if k in P:
        w, f = decide(P[k]); print(k, 'factors', [x.tolist() for x in f], '| likeliest', {a: round(float(b), 3) for a, b in judge(y, P[k].argmax(1)).items()}, '| factors', {a: round(float(b), 3) for a, b in judge(y, w).items()}, '| mean P(<30)', P[k][:, 2].mean().round(3))
if (OUT / 'joined_weights.json').exists(): print('join weights', np.round(json.load(open(OUT / 'joined_weights.json')), 3).tolist())
