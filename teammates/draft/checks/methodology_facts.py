"""Counts quoted in Methodology: pair evidence for all classes, and whether <30 patients are simply those at the highest risk."""
from meyer_model import *
import joblib
from sklearn.metrics import roc_auc_score
lived = ~died(X); v = X['inpatient visits'].clip(upper=4).astype(int); reh = X.discharge == '22'
for k in range(3):
    g = lived & (y == k); share = reh[g].mean()
    seen = v[g & reh].value_counts().sort_index(); exp = v[g].value_counts().sort_index() * share
    print(CLASSES[k], 'seen', seen.tolist(), 'expected', exp.round(0).tolist())
    print('   log((seen+10)/(expected+10))', np.log((seen + 10) / (exp + 10)).round(2).tolist())
print('codes per diagnosis column, share of <30 in the riskiest tenth: see report')
f = '/tmp/claude-1000/s/367007065139/scratchpad/fold1.joblib'
h, parts, q, P = joblib.load(f)
b = y[h] > 0
print('fold 1 only, <30 against >30: ranked by the chance of returning', round(roc_auc_score(y[h][b] == 2, 1 - P[b, 0]), 3), 'by when', round(roc_auc_score(y[h][b] == 2, P[b, 2] / P[b, 1:].sum(1)), 3))
print('correlation of the two models, P(<30)', np.corrcoef(parts[0][:, 2], parts[1][:, 2])[0, 1].round(3))
