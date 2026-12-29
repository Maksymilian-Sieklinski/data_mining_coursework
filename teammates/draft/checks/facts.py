"""The numbers quoted in the Data section, from the training file only."""
from meyer_model import *
back = y > 0
print('dead', died(X).sum(), back[died(X)].sum(), '| hospice', train.discharge_disposition_id.isin(HOSPICE).sum(), back[train.discharge_disposition_id.isin(HOSPICE)].mean())
print('patients', train.patient_nbr.nunique(), 'more than one', (train.patient_nbr.value_counts() > 1).sum())
for c in ['payer_code', 'medical_specialty', 'race']:
    gap = train[c].isna(); v = train[c].mode()[0]
    print(c, 'missing', f'{gap.mean():.1%}', 'returns if missing', f'{back[gap].mean():.1%}', 'if known', f'{back[~gap].mean():.1%}', '| most common', v, f'{(train[c]==v).mean():.1%} returns {back[train[c]==v].mean():.1%}')
all_codes = pd.unique(train[DIAGNOSES].values.ravel()); print('different diagnosis codes', pd.Series(all_codes).notna().sum())
for d in DIAGNOSES:
    n = train[d].value_counts(); print(d, len(n), 'codes', (n < 50).sum(), 'rare codes covering', f'{n[n<50].sum()/len(train):.1%} of visits')
for n in (10, 50, 100, 200): print('error of an 11% rate from', n, 'rows', f'{(0.112*0.888/n)**.5:.1%}')
drugs = train.loc[:, 'metformin':'metformin-pioglitazone']; used = (drugs != 'No').mean().sort_values(ascending=False); print(used.map('{:.2%}'.format).to_dict())
o = drugs[OTHER_DRUGS]; print('other drugs: any', f'{(o!="No").any(axis=1).mean():.1%}', 'under 2%', (used < .02).sum(), 'never', (used == 0).sum())
visits = train.number_inpatient.clip(upper=4)
for name, codes in {'home': [1], 'rehabilitation': [22]}.items():
    m = train.discharge_disposition_id.isin(codes)
    print(name, 'share <30 among those who return, by past visits', {k: (round((y[m & back & (visits == k)] == 2).mean(), 3), int((m & back & (visits == k)).sum())) for k in range(5)},
          'share <30 of all', {k: round((y[m & (visits == k)] == 2).mean(), 3) for k in range(5)})
rng = np.random.default_rng(0); held = rng.random(len(train)) < .1
print('random 10% of visits: share whose patient is also in the other 90%', f'{train.patient_nbr[held].isin(train.patient_nbr[~held]).mean():.1%}')
b = KBinsDiscretizer(50, encode='ordinal', strategy='quantile', quantile_method='averaged_inverted_cdf', subsample=None).fit(X.select_dtypes('number')); print('ranges', dict(zip(X.columns, b.n_bins_)))
print('group diag 1', diagnosis_group(train.diag_1).value_counts(normalize=True).round(3).to_dict(), 'complications', X.complications.value_counts(normalize=True).to_dict())
print('returns with complications', back[X.complications == 'True'].mean(), back[X.complications == 'False'].mean())
