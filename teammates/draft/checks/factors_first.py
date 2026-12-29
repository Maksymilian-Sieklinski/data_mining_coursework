"""Factors on logistic regression, the first model: answers with and without them, and the example patient. Meyer's settings, 28 inputs."""
from meyer_model import *
from sklearn.calibration import calibration_curve
GRID = np.arange(0.4, 4.05, 0.1)
__import__("sys").modules["meyer_model"].GRID = GRID   # used by best_weights
P = cross_validate(logistic)
print('log-loss', round(losses(P).mean(), 4))
w, f = decide(P); print('factors by fold', [x.tolist() for x in f])
print('likeliest', {k: round(v, 3) for k, v in judge(y, P.argmax(1)).items()}); print('factors  ', {k: round(v, 3) for k, v in judge(y, w).items()})
a = ~died(X); o, p = calibration_curve(y[a] == 2, P[a, 2], n_bins=10, strategy='quantile'); print('riskiest tenth: predicted', p[-1].round(3), 'observed', o[-1].round(3))
h = FOLDS[0][1]; x = X.iloc[h]
m = (y[h] == 2) & (P[h].argmax(1) == 0) & (w[h] == 2) & (x.discharge == '22').to_numpy() & (x['inpatient visits'] == 0).to_numpy()
for i in np.flatnonzero(m)[:60]:
    r = x.iloc[i]
    if r['diagnosis 1'] in ('715', '293', '447'): print(r.age, r.gender, r['diagnosis 1'], P[h][i].round(3), (P[h][i] * f[0]).round(3))
