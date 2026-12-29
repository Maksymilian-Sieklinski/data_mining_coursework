"""Every setting of the two models, one at a time, with the final inputs, on the inner splits (as in choices.py).
SAMPLE=5000 python settings.py 20 300 <group> ...     change against the value we use, in settings/<setting>.json"""
import sys
sys.argv, GROUPS_ = sys.argv[:3], sys.argv[3:]
from final_run import *
SETTINGS = {
 'nb': [('smooth', nb, 3, [1, 10, 30]), ('pair_smooth', nb, 10, [3, 30]), ('column_penalty', nb, 1e-5, [1e-6, 1e-4, 1e-3]), ('pair_penalty', nb, 1e-3, [1e-4, 1e-2]), ('bins', nb, 50, [10, 20, 100])],
 'whether': [('width whether', lambda v: kernels(whether=(v, 3)), 0.5, [0.25, 1]), ('penalty whether', lambda v: kernels(whether=(0.5, v)), 3, [1, 10])],
 'when': [('width when', lambda v: kernels(when=(v, 3)), 2, [1, 4]), ('penalty when', lambda v: kernels(when=(2, v)), 3, [1, 10]), ('ridge', lambda v: kernels(ridge=v), 100, [10, 1000])],
 'logistic': [('C', lambda v: logistic(C=v), 0.03, [0.01, 0.1])]}
F = HERE / 'settings'; F.mkdir(exist_ok=True); base = {}
for g in GROUPS_:
    for name, make, used, tried in SETTINGS[g]:
        build = (lambda v: make(**{name: v})) if make is nb else make; kind = 'logistic' if g == 'logistic' else 'nb' if make is nb else 'kernels'
        if kind not in base: base[kind] = inner_losses(lambda: build(used), data)
        for v in tried:
            path = F / f'{name}_{v:g}.json'
            if path.exists(): continue
            t = time.time(); d = inner_losses(lambda: build(v), data) - base[kind]; json.dump({'used': used, 'tried': v, 'change': d.tolist()}, open(path, 'w'))
            print(name, f'{v:g} instead of {used:g}: {d.mean():+.5f}', d.round(5).tolist(), f'{time.time() - t:.0f}s', flush=True)
