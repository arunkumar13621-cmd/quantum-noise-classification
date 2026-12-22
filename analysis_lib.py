"""Analysis helpers: condition-grouped splits, three classifiers, ablations, difficulty maps."""
import os, json, time
import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold

STAGES = ["stage1_single_qubit", "stage2_grover", "stage2_superdense", "stage3_teleportation"]
STAGE_TITLES = {"stage1_single_qubit": "Single qubit", "stage2_grover": "Grover (2 qubits)",
                "stage2_superdense": "Superdense coding (2 qubits)", "stage3_teleportation": "Teleportation (3 qubits)"}
CLASSES = ["depolarizing", "amplitude_damping", "phase_damping"]
MODELS = ["Gaussian Naive Bayes", "Random Forest", "Neural network (MLP)"]


def load(stage, folder="data"):
    return pd.read_csv(f"{folder}/{stage}.csv.gz")


def feature_cols(df):
    return [c for c in df.columns if c.startswith("f_")]


def cell_id(df):
    """One id per (strength, shots) condition. Splits keep all rows of a cell together."""
    return df["strength"].astype(str) + "_" + df["shots"].astype(str)


def split_cells(df, rng):
    cells = np.array(sorted(cell_id(df).unique()))
    rng.shuffle(cells)
    return set(cells[:21]), set(cells[21:28]), set(cells[28:])


def make_model(name, seed, param):
    if name == "Gaussian Naive Bayes":
        return GaussianNB()
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=param, n_jobs=2, random_state=seed)
    if name == "Neural network (MLP)":
        return MLPClassifier(hidden_layer_sizes=(64, 32, 16), alpha=param, early_stopping=True,
                             n_iter_no_change=10, max_iter=300, random_state=seed)
    raise ValueError(name)


GRIDS = {"Gaussian Naive Bayes": [None], "Random Forest": [1, 5], "Neural network (MLP)": [1e-4, 1e-2]}


def evaluate(df, cols, n_splits=5, seed=0, models=MODELS, grids=GRIDS):
    """Repeat n_splits random 21/7/7 splits of the 35 (strength, shots) cells.
    Scaling is fit on train cells only; hyperparameters are chosen on validation cells; test cells are
    scored once. Returns per-split metrics and pooled test predictions."""
    cid = cell_id(df)
    y = df["noise"].values
    X = df[cols].values
    rows, preds = [], {m: ([], []) for m in models}
    for k in range(n_splits):
        rng = np.random.default_rng(seed + k)
        tr, va, te = split_cells(df, rng)
        mtr, mva, mte = cid.isin(tr).values, cid.isin(va).values, cid.isin(te).values
        sc = StandardScaler().fit(X[mtr])
        Xtr, Xva, Xte = sc.transform(X[mtr]), sc.transform(X[mva]), sc.transform(X[mte])
        for name in models:
            best = None
            for p in grids[name]:
                mdl = make_model(name, seed + k, p).fit(Xtr, y[mtr])
                f_val = f1_score(y[mva], mdl.predict(Xva), average="macro")
                if best is None or f_val > best[0]:
                    best = (f_val, p, mdl)
            f_val, p, mdl = best
            yp = mdl.predict(Xte)
            rows.append(dict(model=name, split=k, param=p, val_macro_f1=f_val,
                             test_macro_f1=f1_score(y[mte], yp, average="macro"),
                             test_accuracy=accuracy_score(y[mte], yp)))
            preds[name][0].extend(y[mte]); preds[name][1].extend(yp)
    return pd.DataFrame(rows), preds


def confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return pd.DataFrame(cm / cm.sum(axis=1, keepdims=True), index=CLASSES, columns=CLASSES)


def subsets(stage, cols):
    """Feature subsets for the ablation: one setting, same-basis settings, everything."""
    if stage == "stage1_single_qubit":
        return {"One setting (|0>, Z)": ["f_0_Z"],
                "Four Z settings": ["f_0_Z", "f_1_Z", "f_+_Z", "f_+i_Z"],
                f"All {len(cols)} settings": cols}
    n = 3 if stage == "stage3_teleportation" else 2
    pick = lambda prefixes: [c for c in cols if any(c.startswith(f"f_{p}_") for p in prefixes)]
    return {f"{'Z'*n} only": pick(["Z" * n]),
            f"{'Z'*n}, {'X'*n}, {'Y'*n}": pick(["Z" * n, "X" * n, "Y" * n]),
            f"All {3**n} settings": cols}


def ablation(df, stage, n_splits=5, seed=0):
    out = []
    for name, cols in subsets(stage, feature_cols(df)).items():
        res, _ = evaluate(df, cols, n_splits, seed, models=["Random Forest"],
                          grids={"Random Forest": [1]})
        out.append(dict(subset=name, n_features=len(cols), mean_macro_f1=res.test_macro_f1.mean(),
                        sd_macro_f1=res.test_macro_f1.std()))
    return pd.DataFrame(out)


def difficulty_map(df, n_folds=5, seed=0):
    """Random Forest accuracy per (strength, shots) cell, each cell scored by a model that never saw it."""
    cols = feature_cols(df)
    cid = cell_id(df)
    X, y = df[cols].values, df["noise"].values
    pred = np.empty(len(df), dtype=object)
    for tr, te in GroupKFold(n_splits=n_folds).split(X, y, groups=cid):
        mdl = RandomForestClassifier(n_estimators=100, n_jobs=2, random_state=seed).fit(X[tr], y[tr])
        pred[te] = mdl.predict(X[te])
    d = df[["strength", "shots"]].copy(); d["ok"] = (pred == y)
    return d.pivot_table(index="strength", columns="shots", values="ok", aggfunc="mean")


def per_noise_by_strength(df, n_folds=5, seed=0):
    """Per-noise-type recall of the grouped-CV Random Forest, by strength (all shot counts pooled)."""
    cols = feature_cols(df); cid = cell_id(df)
    X, y = df[cols].values, df["noise"].values
    pred = np.empty(len(df), dtype=object)
    for tr, te in GroupKFold(n_splits=n_folds).split(X, y, groups=cid):
        pred[te] = RandomForestClassifier(n_estimators=100, n_jobs=2, random_state=seed).fit(X[tr], y[tr]).predict(X[te])
    d = df[["noise", "strength"]].copy(); d["ok"] = (pred == y)
    return d.pivot_table(index="strength", columns="noise", values="ok", aggfunc="mean")[CLASSES]


def run_stage(stage, folder="data", out="results", n_splits=5, force=False):
    os.makedirs(out, exist_ok=True)
    f = f"{out}/{stage}_summary.json"
    if os.path.exists(f) and not force:
        return
    t = time.time()
    df = load(stage, folder)
    res, preds = evaluate(df, feature_cols(df), n_splits)
    res.to_csv(f"{out}/{stage}_models.csv", index=False)
    for m in MODELS:
        confusion(*preds[m]).to_csv(f"{out}/{stage}_confusion_{MODELS.index(m)}.csv")
    ablation(df, stage, n_splits).to_csv(f"{out}/{stage}_ablation.csv", index=False)
    difficulty_map(df).to_csv(f"{out}/{stage}_difficulty.csv")
    per_noise_by_strength(df).to_csv(f"{out}/{stage}_recall_by_strength.csv")
    json.dump(dict(stage=stage, seconds=round(time.time() - t), rows=len(df)), open(f, "w"))
