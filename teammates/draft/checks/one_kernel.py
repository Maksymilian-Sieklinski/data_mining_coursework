"""Is it better to ask two questions than to predict the three classes with one kernel model?
One kernel ridge regression with three 0/1 outcomes, on the same patients, columns, folds and sample of 5,000 as the two-question kernels.
Hypothesis, written before running: the two-question kernels have a lower log-loss in all five folds, with and without the evidence of the
destination pairs. The one-kernel model gets the best of nine settings on the scored folds, which favours it.
SAMPLE=5000 python one_kernel.py 20 300"""
from final_run import *
WIDTHS, PENALTIES = (0.5, 1, 2), (1, 3, 10)

def fit_all(Z, targets, Znew):
    """Predictions of one kernel ridge regression for every width and penalty."""
    chosen = np.random.default_rng(SEED).choice(len(Z), min(SAMPLE, len(Z)), replace=False)
    S = torch.as_tensor(Z[chosen], device=DEVICE, dtype=torch.float32)
    typical = torch.pdist(S[:3000]).square().median(); mean = targets.mean(axis=0); out = {}
    for w in WIDTHS:
        similarity = lambda A: torch.exp(-torch.cdist(A, S.to(A.dtype)).square() / (2 * w * typical))
        values, vectors = torch.linalg.eigh(similarity(S.double())); keep = values > 1e-6 * values.max()
        T = (vectors[:, keep] / values[keep].sqrt()).float()
        feats = lambda A: torch.cat([similarity(torch.as_tensor(A[i:i + 8000], device=DEVICE, dtype=torch.float32)) @ T for i in range(0, len(A), 8000)])
        F, G = feats(Z), feats(Znew); K = (F.T @ F).double()
        cross = (F.T @ torch.as_tensor(targets - mean, device=DEVICE, dtype=torch.float32)).double()
        for p in PENALTIES:
            W = torch.linalg.solve(K + p * torch.eye(len(K), device=DEVICE, dtype=torch.float64), cross).float()
            out[w, p] = mean + (G @ W).double().cpu().numpy()
    return out

if __name__ == '__main__':
    start, r = time.time(), {}
    gone = died(data)
    P = {(e, w, p): np.tile([1., 0, 0], (len(y), 1)) for e in (False, True) for w in WIDTHS for p in PENALTIES}
    for f, h in FOLDS:
        f, h = f[~gone[f]], h[~gone[h]]
        for e in (False, True):
            columns = StretchedColumns(e, rare=RARE); columns.categories = as_categories(50, RARE)
            Z = columns.fit_transform(data.iloc[f], y[f])
            for (w, p), q in fit_all(Z, np.eye(3)[y[f]], columns.transform(data.iloc[h])).items():
                q = q.clip(0.01, 0.99); P[e, w, p][h] = q / q.sum(axis=1, keepdims=True)
        print(f'fold done {time.time() - start:.0f}s', flush=True)
    two = {False: np.load(OUT / 'kernels_neither_sample_5000.npy'), True: np.load(OUT / 'kernels_power_0.5_sample_5000.npy')}
    for e in (False, True):
        L = {k[1:]: losses(v) for k, v in P.items() if k[0] == e}; best = min(L, key=lambda k: np.mean(L[k])); d = np.asarray(L[best]) - np.asarray(losses(two[e]))
        r['destination pairs' if e else 'no pairs'] = {'one kernel, all settings': {str(k): float(np.mean(v)) for k, v in L.items()}, 'best': str(best),
            'two questions': float(np.mean(losses(two[e]))), 'one minus two, each fold': d.tolist()}
        print('destination pairs' if e else 'no pairs', {k: round(float(np.mean(v)), 4) for k, v in L.items()}, '| two questions', round(float(np.mean(losses(two[e]))), 4), '| best one minus two', d.round(4), round(d.mean(), 5))
        np.save(OUT / f'one_kernel_{"pairs" if e else "no_pairs"}.npy', P[(e, *best)])
    json.dump(r, open(OUT / 'one_kernel.json', 'w'), indent=1)
