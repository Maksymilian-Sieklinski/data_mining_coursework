"""The 408 visits that follow a NO: a real example, and whether reversing the order would repair them."""
from meyer_model import *
o = train.sort_values(['patient_nbr', 'encounter_id']).reset_index(drop=True); g = o.groupby('patient_nbr')
o['prev'], o['prev_n'], o['prev_id'], o['visits'] = g.readmitted.shift(), g.number_inpatient.shift(), g.encounter_id.shift(), g.encounter_id.transform('size')
o['prev_age'] = g.age.shift()
c = o[o.prev == 'NO']; fall, same, rise = [(f(c.number_inpatient, c.prev_n)).sum() for f in (pd.Series.lt, pd.Series.eq, pd.Series.gt)]
print(len(c), 'falls', fall, 'same', same, 'rises', rise, '| labels', c.readmitted.value_counts().to_dict(), '| only two visits', (c.visits == 2).sum())
print('younger afterwards', (c.age.str[1:3] < c.prev_age.str[1:3]).sum(), 'older', (c.age.str[1:3] > c.prev_age.str[1:3]).sum())
print('NO after NO', (c.readmitted == 'NO').sum(), '- impossible in either order')
e = c[(c.visits == 2) & (c.prev_n == 1) & (c.number_inpatient == 0) & (c.readmitted == '<30')]
print('like the example', len(e)); print(e[['prev_id', 'prev', 'prev_n', 'prev_age', 'encounter_id', 'readmitted', 'number_inpatient', 'age']].head(4).to_string())
for lab in ('>30', '<30'):
    d = o[o.prev == lab]; print('after', lab, 'count falls', (d.number_inpatient < d.prev_n).sum(), 'of', len(d))
