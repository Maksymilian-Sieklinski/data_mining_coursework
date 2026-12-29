"""The other numbers quoted in Methodology, with the final inputs and settings. Uses the functions of Meyer's notebook unchanged.
python final_facts.py <merge limit> <pairs> <fact> ...     results in final_run/facts_<fact>.json"""
import sys
sys.argv, FACTS = sys.argv[:3], sys.argv[3:]
from final_run import *
M.NaiveBayes.__init__.__defaults__ = (True, PAIRS, 50, RARE, 3, 10, 1e-5, 1e-3)
M.StretchedColumns.__init__.__defaults__ = (False, 0.5, 100, RARE)
d = list(M.TwoKernels.__init__.__defaults__); d[2] = SAMPLE; M.TwoKernels.__init__.__defaults__ = tuple(d)

def shuffle():
    r = {}
    for name, columns in {'real': data, 'shuffled': shuffled_within_class()}.items():
        r[name] = {'naive Bayes': losses(cross_validate(lambda: NaiveBayes(weighted=False), columns)).tolist(),
                   'logistic regression': losses(cross_validate(logistic_on_ranges, columns)).tolist()}
    return r
def curve(): return learning_curve().groupby('share')[['encounters', 'training', 'unseen']].mean().round(5).to_dict()
def training(): return training_losses().tolist()
def weights(): return column_weights().round(3).to_dict()
def chance():
    real, made_up = pairs_against_chance()
    return {'pairs': len(real), 'above 3': int((real > 3).sum()), 'above 3 on made-up outcomes': (made_up > 3).sum(axis=1).tolist(),
            'strongest': {' x '.join(data.columns[i] for i in p): round(v, 1) for p, v in real.nlargest(8).items()}}
def outside(): return outside_range().to_dict()
def alternatives():
    make = {'groups': lambda: logistic(make_union(indicators(), make_pipeline(indicators(), StandardScaler(with_mean=False), PatientGroups(8, n_init=3, random_state=SEED)))),
            'pca': lambda: logistic(components()),
            'pca and destination': lambda: logistic(make_union(components(), make_column_transformer((OneHotEncoder(min_frequency=RARE, handle_unknown='infrequent_if_exist'), ['discharge']))))}
    r = {}
    for name, m in make.items():
        P = cross_validate(m, data); r[name] = {'log-loss': losses(P).tolist(), '<30 AUC': [roc_auc_score(y[h] == 2, P[h, 2]) for _, h in FOLDS]}
    return r
if __name__ == '__main__':
    for fact in FACTS:
        start = time.time(); r = globals()[fact](); json.dump(r, open(OUT / f'facts_{fact}.json', 'w'), indent=1, default=float)
        print(fact, json.dumps(r, default=float)[:1500], f'{time.time() - start:.0f}s', flush=True)
