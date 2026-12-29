"""Why do columns calculated from existing ones make the final model worse, instead of changing nothing?
Three calculated columns: all earlier visits, medications per day, laboratory tests per day. Scored on the five folds, naive Bayes and kernels apart.
Hypotheses, written before running:
- repeating: they count facts we already have once more. Then exact copies of three existing columns (inpatient visits, medications, lab tests) do similar harm.
- chance: any extra column brings chance patterns. Then the calculated columns dealt to random visits, which say nothing, do similar harm.
SAMPLE=5000 python why_extra_columns_hurt.py 20 300"""
from final_run import *
number = lambda c: data[c].to_numpy(float)
visits = number('inpatient visits') + number('emergency visits') + number('outpatient visits'); days = number('days in hospital')
new = {'all visits': visits, 'medications per day': number('medications') / days, 'lab tests per day': number('lab tests') / days}
deal = np.random.default_rng(SEED).permutation(len(data))
VERSIONS = {'calculated': new, 'copies': {f'{c} again': number(c) for c in ('inpatient visits', 'medications', 'lab tests')}, 'shuffled': {k: v[deal] for k, v in new.items()}}
def detail(P):
    b = y > 0; q = (P[:, 2] / P[:, 1:].sum(1).clip(1e-9)).clip(1e-6, 1 - 1e-6); p = (1 - P[:, 0]).clip(1e-6, 1 - 1e-6)
    return losses(P), np.array([log_loss(y[h] > 0, p[h]) for _, h in FOLDS]), np.array([log_loss(y[h][b[h]] == 2, q[h][b[h]]) for _, h in FOLDS])
if __name__ == '__main__':
    base = {'nb': np.load(OUT / 'nb_pairs.npy'), 'kernels': np.load(OUT / 'kernels_power_0.5_sample_5000.npy')}; base['average'] = (base['nb'] + base['kernels']) / 2
    for name, columns in VERSIONS.items():
        start, X_ = time.time(), numbers_first(data.assign(**columns)); P = {}
        for part, make in (('nb', nb), ('kernels', kernels)):
            path = OUT / f'extra_{name}_{part}.npy'
            if not path.exists(): np.save(path, cross_validate(make, X_))
            P[part] = np.load(path)
        P['average'] = (P['nb'] + P['kernels']) / 2
        for part in P:
            for what, a, b in zip(('log-loss', 'whether', 'when'), detail(P[part]), detail(base[part])): print(name, part, what, f'{(a - b).mean():+.5f}', (a - b).round(5).tolist(), flush=True)
        print(name, f'{time.time() - start:.0f}s', flush=True)
