"""Seconds to train the parts of the final model once with 38 inputs, with 5,000 and 10,000 sampled patients."""
from columns import *
import time, faulthandler
faulthandler.dump_traceback_later(25, repeat=True)   # shows where a slow run is
start = time.time()
data = VARIANTS['ten disease flags'](); f, h = FOLDS[0]; f = f[~died(data.iloc[f])]
print('loaded', len(f), data.shape, flush=True)
for name, make in {'naive Bayes': lambda: NaiveBayes(rare=20), 'kernels 5000': lambda: TwoKernels(rare=20), 'kernels 10000': lambda: TwoKernels(rare=20, sample=10000)}.items():
    t = time.time(); make().fit(data.iloc[f], y[f]).predict_proba(data.iloc[h]); print(name, round(time.time() - t, 1), 's', flush=True)
