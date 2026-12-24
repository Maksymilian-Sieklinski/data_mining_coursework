"""Why does an unrecorded payer go with early returns after a transfer but not after going home?"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from common.folds import SEED, inner_splits, outer_folds
from explorations.effects_of_columns_on_whether_and_when__by_kind_of_discharge_destination import KINDS, describe, diagnosis_group, slope

NAME = "empty_payer_field_and_early_return__after_transfer_compared_with_home"
QUESTION = """After a nursing facility or another hospital, returning patients whose payer was not recorded come back within 30 days much more
often (0.37 against 0.26, and 0.42 against 0.32); after going home the payer field makes no difference. (1) Is this a different mix of
patients, or does it stay when illness, age and history are held fixed, and inside each group of diagnoses? (2) Does it concern only when, or
also whether they return? (3) If the empty field stands for a group of hospitals, then the whole way of recording a visit should tell more about
timing after a transfer than the columns one by one, and hardly anything after going home. (4) If the early return is the next step of care
recorded as a new visit, ways of recording with many arrivals from another facility should have many early returns after a transfer, not after home."""
MEMORY_GB = 4
PLACES = {**{k: v for k, v in KINDS.items()}, "any transfer": [c for k, v in KINDS.items() if k not in ("home", "home with care") for c in v]}


def explore(X, y):
    y = y.to_numpy()
    back, soon, empty = y != "NO", y == "<30", (X["payer_code"] == "?").to_numpy()
    G = X["diag_1"].map(diagnosis_group).to_numpy()
    place = {k: X["discharge_disposition_id"].isin(c).to_numpy() for k, c in PLACES.items()}
    out = {}

    # 1 and 2: the effect of the empty payer field, alone and with the patient held fixed.
    D = describe(X).drop(columns=["payer not recorded", "specialty not recorded"])
    groups = pd.get_dummies(pd.Series(G)).astype(float)
    groups = groups.loc[:, groups.sum() >= min(1500, len(X) // 60)].drop(columns=["other"], errors="ignore")
    other_records = np.column_stack([X["medical_specialty"] == "?", X["admission_type_id"].isin(["5", "6", "8"]), X["admission_source_id"].isin(["9", "17", "20"]),
                                     X["weight"] == "?", X["race"] == "?"]).astype(float)
    # Named specialties and admission sources with enough rows may differ between hospitals as well as between patients.
    encoder = OneHotEncoder(min_frequency=min(1000, len(X) // 50), handle_unknown="infrequent_if_exist", sparse_output=False)
    named = encoder.fit_transform(X[["medical_specialty", "admission_source_id", "admission_type_id"]])
    for q, rows, target in (("whether", np.ones(len(y), bool), back), ("when", back, soon)):
        out[f"empty payer field, {q}: [share if recorded, share if empty, slope alone, error, slope with the patient fixed, error, also with other empty fields fixed, error, also with specialty, source and type fixed, error]"] = table = {}
        for k, at in place.items():
            use = rows & at
            e = empty[use].astype(float)[:, None]
            row = [float(target[use & ~empty].mean()), float(target[use & empty].mean())]
            for extra in ([], [D, groups], [D, groups, other_records], [D, groups, other_records, named]):
                w, s = slope(np.column_stack([e, *(np.asarray(a, float)[use] for a in extra)]), target[use], False)
                row += [float(w[0]), float(s[0])]
            table[k] = row
    out["any transfer, by first diagnosis: share <30 among returning if payer recorded, if empty, returning rows"] = {
        g: [float(soon[a].mean()), float(soon[b].mean()), int(a.sum()), int(b.sum())] for g in np.unique(G)
        for a, b in [((G == g) & back & place["any transfer"] & ~empty, (G == g) & back & place["any transfer"] & empty)] if min(a.sum(), b.sum()) >= 40}
    code = X["discharge_disposition_id"].to_numpy()
    out["by discharge code: share returning and share <30 among returning, if recorded, if empty, returning rows"] = {
        c: [float(back[(code == c) & ~empty].mean()), float(back[(code == c) & empty].mean()), float(soon[a].mean()), float(soon[b].mean()), int(a.sum()), int(b.sum())]
        for c in np.unique(code) for a, b in [((code == c) & back & ~empty, (code == c) & back & empty)] if min(a.sum(), b.sum()) >= 40}

    # 3: timing from the administrative columns one by one, from their combinations, and from groups found by k-means without labels.
    records = pd.DataFrame({"payer": X["payer_code"], "specialty": X["medical_specialty"], "type": X["admission_type_id"], "source": X["admission_source_id"],
                            "weight": (X["weight"] == "?").astype(str), "race": (X["race"] == "?").astype(str)})
    cell = (records["payer"] + "|" + (records["specialty"] == "?").astype(str) + "|" + records["type"] + "|" + records["source"] + "|" + records["weight"]).to_numpy()
    scores = {n: np.full(len(y), np.nan) for n in ("columns one by one", "exact combinations", "columns plus 10 k-means groups", "columns plus 30 k-means groups", "all products of two columns")}
    arrivals = np.full(len(y), np.nan)
    from_facility = X["admission_source_id"].isin(["4", "5", "6", "22"]).to_numpy()
    home_or_transfer = {"home": place["home"], "any transfer": place["any transfer"]}
    cell_of_hospital = (records["payer"] + "|" + (records["specialty"] == "?").astype(str) + "|" + records["weight"]).to_numpy()
    for train, held in outer_folds(X, y):
        encoder = OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist").fit(records.iloc[train])
        R = encoder.transform(records).tocsr()
        dense = np.asarray(R.todense())
        found = {k: KMeans(k, n_init=5, random_state=SEED).fit(dense[train]).predict(dense) for k in (10, 30)}
        names = np.array(encoder.get_feature_names_out())
        owner = np.array([n.split("_")[0] for n in names])
        # Products of two one-hot columns of different original columns, with at least 100 training rows.
        products = [R[:, i].multiply(R[:, j]) for i in range(R.shape[1]) for j in range(i + 1, R.shape[1]) if owner[i] != owner[j] and R[train][:, i].multiply(R[train][:, j]).sum() >= 100]
        P = sp.hstack([R, *products]).tocsr()
        rate = pd.Series(from_facility[train]).groupby(cell_of_hospital[train]).agg(["sum", "size"])
        rate = (rate["sum"] + 50 * from_facility[train].mean()) / (rate["size"] + 50)
        arrivals[held] = pd.Series(cell_of_hospital[held]).map(rate).fillna(from_facility[train].mean())
        for at in home_or_transfer.values():
            a, b = train[back[train] & at[train]], held[back[held] & at[held]]
            base = soon[a].mean()
            t = pd.Series(soon[a]).groupby(cell[a]).agg(["sum", "size"])
            scores["exact combinations"][b] = pd.Series(cell[b]).map((t["sum"] + 20 * base) / (t["size"] + 20)).fillna(base)
            for n, M in (("columns one by one", R), ("columns plus 10 k-means groups", sp.hstack([R, sp.csr_matrix(np.eye(10)[found[10]])]).tocsr()),
                         ("columns plus 30 k-means groups", sp.hstack([R, sp.csr_matrix(np.eye(30)[found[30]])]).tocsr()), ("all products of two columns", P)):
                loss = {}
                for C in (0.01, 0.03, 0.1, 0.3):
                    loss[C] = 0
                    for i, j in inner_splits(X.iloc[a], pd.Series(y[a], index=X.index[a]), 3):
                        q = LogisticRegression(C=C, max_iter=3000).fit(M[a[i]], soon[a[i]]).predict_proba(M[a[j]])[:, 1]
                        loss[C] -= np.log(np.where(soon[a[j]], q, 1 - q)).sum()
                scores[n][b] = LogisticRegression(C=min(loss, key=loss.get), max_iter=3000).fit(M[a], soon[a]).predict_proba(M[b])[:, 1]
    fold_of = np.zeros(len(y), int)
    for k, (_, held) in enumerate(outer_folds(X, y)):
        fold_of[held] = k
    out["ROC-AUC of <30 against >30 among returning patients, by fold, from the way of recording"] = {
        w: {n: [float(roc_auc_score(soon[u], s[u])) for g in range(5) for u in [back & at & (fold_of == g)] if u.any()] for n, s in scores.items()} for w, at in home_or_transfer.items()}

    # 4: do ways of recording with many arrivals from another facility have many early returns after a transfer?
    out["ROC-AUC of <30 against >30 by the rate of arrivals from a facility in the same way of recording, by fold"] = {
        w: [float(roc_auc_score(soon[u], arrivals[u])) for g in range(5) for u in [back & at & (fold_of == g)]] for w, at in {"home": place["home"], "any transfer": place["any transfer"],
            "nursing facility": place["nursing facility"], "other hospital": place["other hospital"], "rehabilitation": place["rehabilitation"]}.items()}
    table = {}
    for c in np.unique(cell_of_hospital):
        u = cell_of_hospital == c
        if (u & back & place["any transfer"]).sum() >= 60:
            table[c] = {"rows": int(u.sum()), "share arriving from a facility": float(from_facility[u].mean()), "share <30 among returning after transfer": float(soon[u & back & place["any transfer"]].mean()),
                        "after home": float(soon[u & back & place["home"]].mean()), "returning after transfer": int((u & back & place["any transfer"]).sum())}
    out["ways of recording: payer | specialty missing | weight missing"] = table
    out["who has an empty payer field: averages if recorded, if empty"] = {c: [float(v[~empty].mean()), float(v[empty].mean())] for c, v in {
        "days in hospital": X["time_in_hospital"].to_numpy(), "number of diagnoses": X["number_diagnoses"].to_numpy(), "earlier inpatient visits": X["number_inpatient"].to_numpy(),
        "earlier outpatient visits": X["number_outpatient"].to_numpy(), "arrived from a facility": from_facility, "transferred": place["any transfer"], "any earlier visit": ((X["number_inpatient"] + X["number_emergency"] + X["number_outpatient"]) > 0).to_numpy()}.items()}
    return out
