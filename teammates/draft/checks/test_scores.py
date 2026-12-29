"""Scores the saved predictions for the test file, and writes them into sections/6_test.tex. No model is trained or changed here."""
from results import *
D = np.load(OUT / 'test_predictions.npz'); raw = pd.read_csv(HERE.parents[2] / 'Dataset' / 'diabetic_data_test.csv', na_values='?', keep_default_na=False, low_memory=False)
t = raw.readmitted.map(CLASSES.index).to_numpy(); people = raw.patient_nbr.to_numpy()
f = best_weights(y, D['training']); fl = best_weights(y, np.load(OUT / 'logistic.npy')); P, L = D['joined'], D['logistic']; w, wl = (P * f).argmax(1), (L * fl).argmax(1)
A, B = scores(t, P, w), scores(t, L, wl); J = np.load(OUT / 'final_joined_quick.npy'); cw, _ = decide(J); C = {**pd.DataFrame([scores(y[h], J[h]) for _, h in FOLDS]).mean().to_dict(), **judge(y, cw)}
rows = list(pd.RangeIndex(len(t)).groupby(people).values()); rng = np.random.default_rng(SEED); S, G = [], []
for _ in range(1000):
    i = np.concatenate([rows[k] for k in rng.integers(len(rows), size=len(rows))]); S.append(scores(t[i], P[i], w[i])); G.append((S[-1]['log-loss'] - log_loss(t[i], L[i], labels=[0, 1, 2]), S[-1]['macro-F1'] - macro_f1(t[i], wl[i])))
S = pd.DataFrame(S); lo, hi = S.quantile(.025), S.quantile(.975); G = np.quantile(G, [.025, .975], axis=0)
known = np.isin(people, data.index); r = {'final': A, 'logistic': B, 'cv': C, 'low': lo.to_dict(), 'high': hi.to_dict(), 'factors': f.tolist(), 'factors logistic': fl.tolist(), 'gain over logistic, 95%: log-loss, macro-F1': G.tolist(), 'known share': known.mean(),
     **{n: {'log-loss': log_loss(t[m], P[m], labels=[0, 1, 2]), '<30 AUC': roc_auc_score(t[m] == 2, P[m, 2]), 'returned': (t[m] > 0).mean()} for n, m in {'new': ~known, 'known': known}.items()},
     **{n: scores(t, D[n]) for n in ('nb', 'kernels')}, 'answered <30': int((w == 2).sum()), 'found': int(((w == 2) & (t == 2)).sum()), '<30': int((t == 2).sum()), 'join weights': D['weights'].tolist()}
json.dump(r, open(OUT / 'test_scores.json', 'w'), indent=1, default=float); print(json.dumps(r, indent=1, default=float))
a, b = confusion_matrix(t, P.argmax(1), normalize='true'), confusion_matrix(t, w, normalize='true')
fmt = lambda k, v: f'{v:.0%}'.replace('%', '\\%') if k in ('accuracy', '<30 recall', '<30 precision') else f'{v:.3f}'
names = {'log-loss': 'Log-loss', '<30 AUC': 'AUC \\early', 'whether': 'AUC \\emph{whether}', 'when': 'AUC \\emph{when}', 'macro-F1': 'Macro-F1', '<30 recall': '\\early{} patients found', '<30 precision': '\\early{} answers that are right', 'accuracy': 'Accuracy'}
table = '\n'.join(f'    {n} & {fmt(k, B[k])} & \\textbf{{{fmt(k, A[k])}}} & {fmt(k, lo[k])} to {fmt(k, hi[k])} & {fmt(k, C[k])}\\\\' for k, n in names.items())
conf = '\n'.join('    ' + c + ' & ' + ' & '.join(f'{v:.0%}'.replace('%', '\\%') for v in [*a[i], *b[i]]) + '\\\\' for i, c in enumerate(['\\no', '\\late', '\\early']))
s = open(HERE.parent / 'sections' / '6_test.template').read()
for k, v in {'F2': f'{f[1]:g}', 'F3': f'{f[2]:g}', 'ROWS': table, 'CONF': conf, 'SHARED': f'{known.mean() * 100:.0f}', 'LLNEW': f"{r['new']['log-loss']:.3f}", 'AUCNEW': f"{r['new']['<30 AUC']:.3f}", 'LLOLD': f"{r['known']['log-loss']:.3f}", 'AUCOLD': f"{r['known']['<30 AUC']:.3f}"}.items(): s = s.replace(f'<<{k}>>', v)
open(HERE.parent / 'sections' / '6_test.tex', 'w').write(s)
