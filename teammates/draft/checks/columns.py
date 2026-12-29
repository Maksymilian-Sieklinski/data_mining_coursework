"""Do Ali's extra columns, or filling in missing values, improve our final model? Same test as Meyer's Table 6:
log-loss of the final model on three inner splits of each training part. Scored folds are not used.
Hypotheses, written before running:
- each group of Ali's columns: adding it lowers log-loss in all five folds
- filling missing values with the most common value: raises log-loss in all five folds"""
import sys, time
from meyer_model import *

DRUGS = [d for d in train.loc[:, 'metformin':'metformin-pioglitazone']]
drugs = train[DRUGS]
index = X.index
def numbers_first(Z):
    """The kernel for when finds the destination by its place among the columns, and the encoder puts all numbers first. So the table must do the same."""
    return Z[[*Z.select_dtypes('number'), *Z.select_dtypes(exclude='number')]]
def add(**columns): return numbers_first(X.assign(**{k: np.asarray(v) for k, v in columns.items()}))
all_groups = pd.DataFrame({d: diagnosis_group(train[d]) for d in DIAGNOSES})
codes = train[DIAGNOSES].apply(lambda c: pd.to_numeric(c, errors='coerce'))
between = lambda low, high: ((codes >= low) & (codes < high)).any(axis=1).astype(str)
visits = train.number_inpatient + train.number_emergency + train.number_outpatient

def filled():
    out = X.copy()
    for c in ['race', 'payer', 'specialty', 'diagnosis 1', 'diagnosis 2', 'diagnosis 3']:
        out[c] = out[c].where(out[c] != 'missing', out[c][out[c] != 'missing'].mode()[0])
    return out

VARIANTS = {
    'drug summary: number of drugs, doses up, doses down': lambda: add(n_drugs=(drugs != 'No').sum(axis=1).astype(float),
        n_up=(drugs == 'Up').sum(axis=1).astype(float), n_down=(drugs == 'Down').sum(axis=1).astype(float)),
    'ten disease flags': lambda: add(heart_failure=between(428, 429), circulatory=(all_groups == 'Circulatory').any(axis=1).astype(str),
        respiratory=(all_groups == 'Respiratory').any(axis=1).astype(str), genitourinary=(all_groups == 'Genitourinary').any(axis=1).astype(str),
        neoplasm=(all_groups == 'Cancer').any(axis=1).astype(str), mental=between(290, 320), injury=(all_groups == 'Injury').any(axis=1).astype(str),
        diabetes=(all_groups == 'Diabetes').any(axis=1).astype(str), skin=between(680, 710), infection=between(1, 140)),
    'intensity of the stay: medications and tests per day': lambda: add(meds_per_day=(train.num_medications / train.time_in_hospital),
        labs_per_day=(train.num_lab_procedures / train.time_in_hospital)),
    'total earlier visits': lambda: add(total_visits=visits.astype(float)),
    'curves: logs of visit counts, any-visit flags, age squared': lambda: add(**{f'log_{c}': np.log1p(train[c]) for c in ['number_inpatient', 'number_emergency', 'number_outpatient']},
        **{f'any_{c}': (train[c] > 0).astype(str) for c in ['number_inpatient', 'number_emergency', 'number_outpatient']}, age_sq=((X.age - 60) / 10).to_numpy() ** 2),
    'groups of diagnoses 2 and 3': lambda: add(group_2=all_groups.diag_2, group_3=all_groups.diag_3),
    'missing values filled with the most common value': filled,
    'without insulin and metformin': lambda: X.drop(columns=['insulin', 'metformin']),
    'age as ten categories instead of a number': lambda: X.assign(age=train.age.to_numpy()),
}

if __name__ == '__main__':
    # python columns.py <number> ...   0 is the columns as used, then the variants in order. One result file each.
    names = ['columns as used', *VARIANTS]
    (HERE / 'columns').mkdir(exist_ok=True)
    for number in map(int, sys.argv[1:]):
        path, start = HERE / 'columns' / f'{number}.json', time.time()
        if path.exists(): continue
        name = names[number]
        losses_ = inner_losses(FinalModel, VARIANTS[name]() if number else X).tolist()
        json.dump({'name': name, 'log-loss of each fold': losses_}, open(path, 'w'), indent=1)
        print(f'{number} {name}: {np.mean(losses_):.5f} ({time.time()-start:.0f}s)', flush=True)
