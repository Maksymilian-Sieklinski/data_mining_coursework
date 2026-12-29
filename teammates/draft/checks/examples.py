"""Real numbers for the worked examples in Methodology: evidence of one value, and one patient's way through the final model (Meyer's settings, fold 1)."""
from meyer_model import *
import joblib
lived = ~died(X)
for c, v in (('discharge', '22'), ('discharge', '1')):
    print(c, v, {CLASSES[k]: round(((X[c] == v) & lived & (y == k)).sum() / (lived & (y == k)).sum(), 4) for k in range(3)})
f, h = FOLDS[0]; f = f[lived[f]]
m = FinalModel().fit(X.iloc[f], y[f]); nb, tk = m.parts
parts = [p.predict_proba(X.iloc[h]) for p in m.parts]; P = np.mean(parts, axis=0); P[died(X.iloc[h])] = [1, 0, 0]
q = tk.outputs(X.iloc[h]); w = np.array([1, 1.4, 3.3])
joblib.dump((h, parts, q, P), '/tmp/claude-1000/s/367007065139/scratchpad/fold1.joblib')
print('fold 1 log-loss', log_loss(y[h], P))
pick = np.flatnonzero((y[h] == 2) & (P.argmax(1) == 0) & ((P * w).argmax(1) == 2) & (X.discharge.iloc[h] == '22').to_numpy() & (X['inpatient visits'].iloc[h] == 0).to_numpy())
print(len(pick))
for i in pick[:6]:
    r = X.iloc[h[i]]; print(dict(age=r.age, sex=r.gender, visits=r['inpatient visits'], diag=r['diagnosis 1'], group=r['diagnosis group'], days=r['days in hospital']), 'NB', parts[0][i].round(3), 'K', parts[1][i].round(3), 'whether/when', round(q['whether'][i], 3), round(q['when'][i], 3), 'avg', P[i].round(3), 'x', (P[i] * w).round(3))
