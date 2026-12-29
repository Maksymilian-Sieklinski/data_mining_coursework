"""Tests that so far were only done on an earlier version of the model, now with the final inputs.
SAMPLE=5000 python redo.py 20 300 <test> ...        results in final_run/redo_<test>.json or .npy"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.argv, TESTS = sys.argv[:3], sys.argv[3:]
from final_run import *
from sklearn.metrics import adjusted_rand_score
auc = lambda t, s: float(roc_auc_score(t, s))

def one_weight():
    """Naive Bayes with a single learned weight shared by all columns."""
    class Shared(NaiveBayes):
        def repair(self, patients):
            E = held_out(self.values, self.codes, self.y, patients).sum(dim=1, keepdim=True)
            w, self.constants = learn_weights(E, self.y, torch.ones(1, device=DEVICE), 1e-5); self.weights = w.repeat(len(self.weights)); print('  shared weight', w.item())
    return cross_validate(lambda: Shared(rare=RARE), data)

def risk_scale():
    """AUC of <30 against >30: by the risk of returning, by that risk and the destination, and by the logistic regression itself."""
    P, back = np.load(OUT / 'logistic.npy'), y > 0; risk = np.log((1 - P[:, 0]).clip(1e-6) / P[:, 0].clip(1e-6))[:, None]; r = {'risk': [], 'risk and destination': [], 'three classes': []}
    for f, h in FOLDS:
        f, h = f[back[f]], h[back[h]]; enc = OneHotEncoder(min_frequency=RARE, handle_unknown='infrequent_if_exist', sparse_output=False).fit(data[['discharge']].iloc[f])
        Z = lambda i: np.hstack([risk[i], enc.transform(data[['discharge']].iloc[i])]); m = LogisticRegression(C=1, max_iter=1000).fit(Z(f), y[f] == 2)
        for k, s in {'risk': risk[h, 0], 'risk and destination': m.predict_proba(Z(h))[:, 1], 'three classes': P[h, 2] / P[h, 1:].sum(1)}.items(): r[k].append(auc(y[h] == 2, s))
    return r

def overconfident():
    r = {}
    for k in ('nb_basic', 'nb_weights', 'redo_one_weight', 'logistic'):
        if (OUT / f'{k}.npy').exists():
            Q, a = np.load(OUT / f'{k}.npy')[:, 2], ~died(data); top = a & (Q >= np.quantile(Q[a], 0.9)); r[k] = [float(Q[top].mean()), float((y[top] == 2).mean())]
    return r

def groups():
    """k-means on two separate halves of the training patients: do both put the same new patients into the same groups? 1 is perfect, 0 is chance."""
    r = {}
    for stretched in (False, True):
        for k in (2, 3, 5, 8, 20):
            out = []
            for f, h in FOLDS:
                f, rng = f[~died(data.iloc[f])], np.random.default_rng(SEED); people = rng.permutation(data.index[f].unique()); first = data.index[f].isin(people[:len(people) // 2])
                Z = StretchedColumns(rare=RARE) if stretched else make_pipeline(indicators(RARE), StandardScaler(with_mean=False))
                if stretched: A, B = Z.fit_transform(data.iloc[f], y[f]), Z.transform(data.iloc[h])
                else: A, B = Z.fit_transform(data.iloc[f]), Z.transform(data.iloc[h])
                out.append(adjusted_rand_score(*[KMeans(k, n_init=3, random_state=SEED).fit(A[part]).predict(B) for part in (first, ~first)]))
            r[f"{'columns stretched by importance' if stretched else 'scaled columns'}, {k} groups"] = out
    return r

def neighbours():
    """Effect of each main diagnosis code on <30, learned on two separate halves of the patients: does a code agree with itself, and with its section of the code book?"""
    from diagnoses import SECTIONS, group
    r = {'itself': [], 'its neighbours': [], 'codes': []}
    for f, _ in FOLDS:
        f = f[~died(data.iloc[f])]; people = np.random.default_rng(SEED).permutation(data.index[f].unique()); first = data.index[f].isin(people[:len(people) // 2]); W = []
        n = data['diagnosis 1'].iloc[f].value_counts(); names = [c for c in n.index[n >= 50] if c != 'missing']
        for part in (first, ~first):
            m = logistic(make_column_transformer((StandardScaler(), make_column_selector(dtype_include='number')), (OneHotEncoder(categories=[names], handle_unknown='ignore'), ['diagnosis 1']),
                         (OneHotEncoder(min_frequency=RARE, handle_unknown='infrequent_if_exist'), [c for c in data.columns if data[c].dtype.kind not in 'fi' and c not in ('diagnosis 1', 'diagnosis group')])), C=0.1)
            m.fit(data.iloc[f[part]], y[f[part]]); c = m[-1].coef_; numbers = data.select_dtypes('number').shape[1]; W.append((c[2] - c[1])[numbers:numbers + len(names)])
        s = np.array([group(c, SECTIONS) for c in names]); near = [np.flatnonzero((s == s[i]) & (np.arange(len(s)) != i)) for i in range(len(s))]; ok = [i for i in range(len(s)) if len(near[i])]
        r['itself'].append(np.corrcoef(W[0], W[1])[0, 1]); r['codes'].append(len(ok))
        r['its neighbours'].append(np.mean([np.corrcoef(W[a][ok], [W[b][near[i]].mean() for i in ok])[0, 1] for a, b in ((0, 1), (1, 0))]))
    return r

class CutKernel(KernelRidge):
    """The similarity is exp(-|a|^2/s) exp(-|b|^2/s) exp(2ab/s). The last factor is the sum 1 + t + t^2/2 + ..., where t adds up single columns,
    t^2 multiplies two of them, and so on. We stop after t (single columns) or t^2 (pairs)."""
    degree = 1
    def similarity(self, Z):
        if not hasattr(self, 'middle'): self.middle = self.sample.mean(dim=0)
        a, b = Z - self.middle.to(Z.dtype), (self.sample - self.middle).to(Z.dtype); t = 2 * (a @ b.T) / self.scale; total, term = 1 + t, t
        for j in range(2, self.degree + 1): term = term * t / j; total = total + term
        return total * torch.exp(-a.square().sum(1) / self.scale)[:, None] * torch.exp(-b.square().sum(1) / self.scale)[None, :]
def cut(degree, penalty):
    def run():
        kind = type('Cut', (CutKernel,), {'degree': degree})
        def make():
            m = kernels(); m.models = {'whether': kind(0.5, penalty, SAMPLE), 'when': kind(2, penalty, SAMPLE)}; return m
        return cross_validate(make, data)
    return run

def tenth():
    """Evidence of pairs given to the kernel for whether, but counting only a tenth as much in the squared distance."""
    class Light(StretchedColumns):
        def light(self, Z): Z = Z.copy(); Z[:, -2 * len(self.pairs):] *= np.sqrt(0.1); return Z
        def fit_transform(self, X, y): return self.light(super().fit_transform(X, y))
        def transform(self, X): return self.light(super().transform(X))
    def make():
        m = kernels(whether_pairs=True, when_pairs=False); light = Light(True, rare=RARE); light.categories = as_categories(50, RARE); m.columns['whether'] = light; return m
    return cross_validate(make, data)

if __name__ == '__main__':
    CUTS = {f'cut_{d}_penalty_{p}': cut(d, p) for d in (1, 2, 3) for p in (1, 3, 10)}
    for name in TESTS:
        start, r = time.time(), {**globals(), **CUTS}[name]()
        if isinstance(r, np.ndarray):
            np.save(OUT / f'redo_{name}.npy', r); r = {'log-loss': losses(r).round(5).tolist(), 'mean': losses(r).mean(), '<30 AUC': np.mean([auc(y[h] == 2, r[h, 2]) for _, h in FOLDS])}
        else: json.dump(r, open(OUT / f'redo_{name}.json', 'w'), indent=1, default=float)
        print(name, {k: (np.round(np.mean(v, axis=0) if np.ndim(v) and name != 'overconfident' else v, 5).tolist()) for k, v in r.items()}, f'{time.time() - start:.0f}s', flush=True)
