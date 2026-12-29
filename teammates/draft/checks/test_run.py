"""The final model, trained once on the whole training file, predicts the test file. The outcomes of the test file are not in the input file.
Fixed before this run: 38 inputs, merge limit 20, 300 pairs, 10,000 sampled patients, learned join.
python test_run.py 20 300 <test file without outcomes>"""
import sys
TEST = sys.argv.pop(3)
from final_run import *

def with_flags(raw):
    """The 28 columns of Meyer's notebook and the ten disease columns, for any file."""
    B, g = build_columns(raw), pd.DataFrame({d: diagnosis_group(raw[d]) for d in DIAGNOSES}); c = raw[DIAGNOSES].apply(lambda s: pd.to_numeric(s, errors='coerce'))
    code = lambda low, high: ((c >= low) & (c < high)).any(axis=1).astype(str).to_numpy(); group = lambda name: (g == name).any(axis=1).astype(str).to_numpy()
    return B.assign(heart_failure=code(428, 429), circulatory=group('Circulatory'), respiratory=group('Respiratory'), genitourinary=group('Genitourinary'), neoplasm=group('Cancer'),
                    mental=code(290, 320), injury=group('Injury'), diabetes=group('Diabetes'), skin=code(680, 710), infection=code(1, 140))
assert with_flags(train).equals(data), 'the inputs of the training file must come out exactly as before'
raw = pd.read_csv(TEST, na_values='?', keep_default_na=False, low_memory=False); assert 'readmitted' not in raw
new = with_flags(raw); assert list(new) == list(data); print('test visits', new.shape, 'columns with other types', [c for c in data if new[c].dtype != data[c].dtype], flush=True)
rows = ~died(data); A, a = data[rows], y[rows]; start = time.time()

def parts(X, t, *news):
    n, k = nb().fit(X, t), kernels().fit(X, t); out = [(n.predict_proba(v), k.predict_proba(v)) for v in news]; print('trained', len(X), f'{time.time() - start:.0f}s', flush=True); return out
inputs = lambda Ps: [np.column_stack([two_questions(P)[c] for P in Ps]) for c in (0, 1)]
# Predictions for the training patients from the cross-validation: each made by models that were not trained on that patient
seen = [np.load(OUT / 'nb_pairs.npy')[rows], np.load(OUT / 'kernels_from_pc.npy')[rows]]
back, v = a > 0, inputs(seen); join = [LogisticRegression(C=1e6).fit(v[0], back), LogisticRegression(C=1e6).fit(v[1][back], a[back] == 2)]
def joined(Ps): p, q = (j.predict_proba(x)[:, 1] for j, x in zip(join, inputs(Ps))); return np.column_stack([1 - p, p * (1 - q), p * q])
order = np.random.default_rng(SEED).permutation(len(new))
first, again = parts(A, a, new, new.iloc[order])
out = {'nb': first[0], 'kernels': first[1], 'joined': joined(first)}; change = np.abs(out['joined'][order] - joined(again)).max()
out['logistic'] = logistic().fit(A, a).predict_proba(new)
for P in out.values(): P[died(new)] = [1, 0, 0]
whole = np.tile([1.0, 0, 0], (len(y), 1)); whole[rows] = joined(seen)      # training patients, by models not trained on them: used for the factors
np.savez(OUT / 'test_predictions.npz', **out, training=whole, weights=np.array([[*j.coef_[0], j.intercept_[0]] for j in join]))
print('largest change when the rows are shuffled', change, 'join', np.round([j.coef_[0] for j in join], 3).tolist(), f'{time.time() - start:.0f}s', flush=True)
