"""Figure: whether patients return, and when, by earlier inpatient visits and by discharge destination."""
from meyer_model import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.titlesize': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
back, lived = y > 0, ~died(X)
past = train.number_inpatient.clip(upper=4).map(lambda n: '4 or more' if n == 4 else str(n)).to_numpy()
names = {'home': [1], 'home with care': [6, 8], 'nursing facility': [3, 4, 24], 'rehabilitation': [22]}
sent = train.discharge_disposition_id.map({c: n for n, cs in names.items() for c in cs}).to_numpy()
fig, axes = plt.subplots(2, 2, figsize=(6.5, 3.0), layout='constrained', sharex=True)
for row, (groups, order, label) in enumerate([(past, ['0', '1', '2', '3', '4 or more'], 'earlier inpatient visits'), (sent, list(names), 'discharge destination')]):
    for col, (mask, outcome, colour) in enumerate([(lived, back, '#2F6DB3'), (lived & back, y == 2, '#C0392B')]):
        ax = axes[row, col]; share = [outcome[mask & (groups == g)].mean() for g in order]; n = [(mask & (groups == g)).sum() for g in order]
        bars = ax.barh(order, share, xerr=[1.96 * (s * (1 - s) / k) ** .5 for s, k in zip(share, n)], color=colour, height=.65, error_kw={'lw': .7, 'ecolor': '#555555'})
        for i, s in enumerate(share): ax.text(s + .025, i, f'{s:.0%}', va='center', fontsize=7.5)
        ax.invert_yaxis(); ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        if col: ax.set_yticklabels([])
        else: ax.set_ylabel(label)
        print(label, 'when' if col else 'whether', dict(zip(order, np.round(share, 3))), n)
axes[0, 0].set_title('Whether: share of all patients who return'); axes[0, 1].set_title('When: share of returns within 30 days')
fig.savefig(HERE.parent / 'figures' / 'whether_when.pdf'); fig.savefig('/tmp/claude-1000/s/367007065139/scratchpad/f.png', dpi=110)
