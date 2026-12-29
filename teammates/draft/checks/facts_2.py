"""More numbers for the Data section."""
from meyer_model import *
back = y > 0; past = train.number_inpatient.clip(upper=4)
for name, code in {'home': 1, 'rehab': 22}.items():
    m = train.discharge_disposition_id == code
    print(name, {k: (f'{(y[m & (past==k)]==2).mean():.1%}', int((m & (past==k)).sum())) for k in range(5)})
g = diagnosis_group(train.diag_1); lived = ~died(X)
for c, sub in train[lived & (g == 'Circulatory')].groupby('diag_1'):
    if len(sub) >= 1500: r = back[sub.index]; print('circulatory', c, len(sub), f'return {r.mean():.1%} early {(y[sub.index]==2).mean():.1%}')
m = lived & (g == 'Circulatory'); print('all circulatory', f'{back[m].mean():.1%} {(y[m]==2).mean():.1%}')
n = train.diag_1.value_counts(); print('codes of main diagnosis with exactly 10 visits', {c: f'{(y[train.diag_1==c]==2).mean():.0%}' for c in n[n == 10].index})
o = train.sort_values('encounter_id'); gr = o.groupby('patient_nbr'); prev = gr.readmitted.shift()
print('previous <30: share with no inpatient visit recorded', (o.number_inpatient[prev=='<30']==0).mean(), (prev=='<30').sum())
