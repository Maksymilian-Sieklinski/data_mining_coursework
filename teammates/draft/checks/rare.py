"""Merge limit for rare values, in the final model with the ten disease columns. Same test as columns.py."""
import sys, time
from columns import *
class Merged(FinalModel):
    def __init__(self, rare): self.parts = [NaiveBayes(rare=rare), TwoKernels(rare=rare)]
data = VARIANTS['ten disease flags']()
(HERE / 'rare').mkdir(exist_ok=True)
for rare in map(int, sys.argv[1:]):
    r = inner_losses(lambda: Merged(rare), data).tolist()
    json.dump({'merge below': rare, 'log-loss of each fold': r}, open(HERE / 'rare' / f'{rare}.json', 'w'), indent=1); print(rare, np.mean(r), flush=True)
