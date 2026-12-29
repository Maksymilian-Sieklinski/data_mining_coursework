"""Choices the final model depends on, with 38 inputs. Inner splits only, as in columns.py.
python choices.py rare 5 10 20      final model, values seen in fewer rows are merged
python choices.py pairs 100 200     naive Bayes, number of pairs (merge limit 20)"""
from columns import *
data = VARIANTS['ten disease flags']()
class Merged(FinalModel):
    def __init__(self, rare): self.parts = [NaiveBayes(rare=rare), TwoKernels(rare=rare)]
MAKE = {'rare': Merged, 'pairs': lambda n: NaiveBayes(rare=20, n_pairs=n)}
(HERE / 'choices').mkdir(exist_ok=True)
for value in map(int, sys.argv[2:]):
    start = time.time(); r = inner_losses(lambda: MAKE[sys.argv[1]](value), data).tolist()
    json.dump({sys.argv[1]: value, 'log-loss of each fold': r}, open(HERE / 'choices' / f'{sys.argv[1]}_{value}.json', 'w'), indent=1)
    print(sys.argv[1], value, round(np.mean(r), 5), [round(v, 5) for v in r], f'{time.time() - start:.0f}s', flush=True)
