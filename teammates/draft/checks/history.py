"""Counts for the leakage section, on all training rows (Ali counted on 80% of the patients)."""
from meyer_model import *
o = train.sort_values('encounter_id'); g = o.groupby('patient_nbr'); prev = g.readmitted.shift(); fell = o.number_inpatient < g.number_inpatient.shift(); back = o.readmitted != 'NO'
later = g.cumcount(ascending=False) > 0
print('later visit exists', later.sum(), back[later].mean(), 'none', back[~later].mean())
no = prev == 'NO'; print('after NO', no.sum(), 'return', back[no].mean(), 'count falls', fell[no].mean())
bad = (prev == '<30') & (o.number_inpatient == 0); print('after <30 with no inpatient visit in past year', bad.sum(), 'return', back[bad].mean())
