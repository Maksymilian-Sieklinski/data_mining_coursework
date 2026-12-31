"""Does averaging help because the two models are of different kinds? Uses only the saved cross-validation predictions.
For every pair of models: log-loss of their plain average minus that of the better of the two, on each fold.
Also how differently the two predict (mean absolute difference of the probabilities).      python two_kinds.py"""
import json
from itertools import combinations
from meyer_model import *
OUT = HERE / 'final_run'
S = '_sample_5000'
KINDS = {'naive Bayes': ['nb_pairs'] + [f'nb_random_{s}' for s in range(5)],
         'kernels': [f'kernels_{k}{S}' for k in ('power_0.25', 'power_0.5', 'power_0.75', 'power_1', 'other', 'neither', 'both', 'whether')]}
P = {m: np.load(OUT / f'{m}.npy') for ms in KINDS.values() for m in ms}
P['kernels_from_pc'] = np.load(OUT / 'kernels_from_pc.npy'); P['networks'] = np.load(OUT / 'networks.npy')
kind = {m: k for k, ms in KINDS.items() for m in ms}

def fold_losses(p):
    own = -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)); return np.array([own[h].mean() for _, h in FOLDS])

def pair(a, b):
    A, B = fold_losses(P[a]), fold_losses(P[b]); better = A if A.mean() < B.mean() else B
    return {'pair': [a, b], 'alone': [A.mean(), B.mean()], 'gain': (better - fold_losses((P[a] + P[b]) / 2)).tolist(), 'difference': float(np.abs(P[a] - P[b]).mean())}

if __name__ == '__main__':
    r = {'naive Bayes and naive Bayes': [], 'kernels and kernels': [], 'naive Bayes and kernels': []}
    for a, b in combinations(kind, 2):
        r[f'{kind[a]} and {kind[b]}'].append(pair(a, b))
    r['main'] = [pair('nb_pairs', 'kernels_from_pc'), pair('nb_pairs', 'networks'), pair('kernels_from_pc', 'networks')]
    json.dump(r, open(OUT / 'two_kinds.json', 'w'), indent=1)
    for k, v in r.items():
        g = [np.mean(x['gain']) for x in v]
        print(f"{k}: {len(v)} pairs, gain {min(g):+.4f} to {max(g):+.4f}, mean {np.mean(g):+.4f}; better in all folds: {sum(min(x['gain']) > 0 for x in v)}; difference {min(x['difference'] for x in v):.4f} to {max(x['difference'] for x in v):.4f}")
        for x in sorted(v, key=lambda x: -np.mean(x['gain']))[:4 if k != 'main' else 3]:
            print('   ', x['pair'], np.round(x['alone'], 4), f"{np.mean(x['gain']):+.4f}", np.round(x['gain'], 4), f"diff {x['difference']:.4f}")
