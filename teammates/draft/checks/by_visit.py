"""The plain average of naive Bayes and the kernels on folds made from single visits: does sharing patients flatter the score?
SAMPLE=5000 python by_visit.py 20 300"""
from final_run import *
from sklearn.model_selection import StratifiedKFold
folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(data, y))
shared = np.mean(np.concatenate([data.index[h].isin(data.index[f]) for f, h in folds]))
P = (cross_validate(nb, data, folds) + cross_validate(kernels, data, folds)) / 2
by_patient = (np.load(OUT / 'nb_pairs.npy') + np.load(OUT / 'kernels_power_0.5_sample_5000.npy')) / 2
r = {'shared': float(shared), 'by visit': losses(P, folds).mean(), 'by patient': losses(by_patient).mean()}
json.dump(r, open(OUT / 'by_visit.json', 'w')); print(r)
