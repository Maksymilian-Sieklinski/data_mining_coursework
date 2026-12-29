"""Prints the change in log-loss of every tested column change, against the columns as used."""
import json
from pathlib import Path
r = {int(f.stem): json.loads(f.read_text()) for f in (Path(__file__).parent / 'columns').glob('*.json')}
for k in sorted(r):
    d = [a - b for a, b in zip(r[k]['log-loss of each fold'], r[0]['log-loss of each fold'])]
    print(k, r[k]['name'], f'{sum(d)/5:+.5f}', [round(x, 5) for x in d])
