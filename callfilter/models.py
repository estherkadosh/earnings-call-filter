"""Models: the notebook's classifier zoo, recall-floor threshold, and three checks it did not run."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# 1- settings from the notebook
SEED = 42
RECALL_FLOOR = 0.96  # substantive recall: losing real content costs more than reading a stock phrase
GRID = np.round(np.arange(0.05, 0.95, 0.01), 2)
BP, SUB = "boilerplate", "substantive"


def split(gold: pd.DataFrame, seed: int = SEED) -> pd.Series:
    """60/20/20, stratified by label."""
    train, temp = train_test_split(gold.index, test_size=0.4, random_state=seed, stratify=gold["label"])
    val, test = train_test_split(temp, test_size=0.5, random_state=seed, stratify=gold.loc[temp, "label"])
    out = pd.Series("train", index=gold.index)
    out[val], out[test] = "val", "test"
    return out


# 2- metrics on boilerplate scores
def scores(y: np.ndarray, p_bp: np.ndarray, thr: float) -> dict:
    """Confusion counts and rates when 'boilerplate' means p_bp >= thr."""
    pred = np.where(p_bp >= thr, BP, SUB)
    (tp, fn), (fp, tn) = confusion_matrix(y, pred, labels=[BP, SUB])  # rows: true bp, true sub
    sub_recall = tn / max(tn + fp, 1)
    bp_recall = tp / max(tp + fn, 1)
    bp_precision = tp / max(tp + fp, 1)
    return {
        "thr": float(thr), "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
        "sub_recall": round(float(sub_recall), 4), "bp_recall": round(float(bp_recall), 4),
        "bp_precision": round(float(bp_precision), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro", labels=[BP, SUB], zero_division=0)), 4),
        "skipped": round(float((pred == BP).mean()), 4),
    }


def best_threshold(y: np.ndarray, p_bp: np.ndarray, floor: float = RECALL_FLOOR) -> float:
    """Highest macro-F1 on the grid among thresholds that keep substantive recall at the floor."""
    rows = [scores(y, p_bp, t) for t in GRID]
    ok = [r for r in rows if r["sub_recall"] >= floor] or rows
    return max(ok, key=lambda r: (r["macro_f1"], r["thr"]))["thr"]


# 3- the zoo
def zoo() -> dict:
    from sklearn.calibration import CalibratedClassifierCV  # estimators load late: some hosts block their compiled parts
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC

    return {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0),
        "linear_svm": CalibratedClassifierCV(LinearSVC(max_iter=2000, class_weight="balanced")),
        "random_forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=200, random_state=SEED),
        "naive_bayes": make_pipeline(MinMaxScaler(), MultinomialNB()),
    }


def final_model():
    """The notebook's pick: scaled features, calibrated linear SVM."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import LinearSVC

    return make_pipeline(MinMaxScaler(), CalibratedClassifierCV(LinearSVC(max_iter=2000, class_weight="balanced")))


def p_boiler(model, X) -> np.ndarray:
    classes = list(model.classes_)
    return model.predict_proba(X)[:, classes.index(BP)]


def leaderboard(X: pd.DataFrame, y: pd.Series, part: pd.Series) -> list[dict]:
    tr, te = part == "train", part == "test"
    rows = []
    for name, model in zoo().items():
        model.fit(X[tr].values, y[tr].values)
        r = scores(y[te].values, p_boiler(model, X[te].values), 0.5)
        rows.append({"model": name, **{k: r[k] for k in ("macro_f1", "sub_recall", "bp_recall", "bp_precision")}})
    return sorted(rows, key=lambda r: -r["macro_f1"])


# 4- the tuned model: threshold on validation, scores on test
def tuned(X: pd.DataFrame, y: pd.Series, part: pd.Series) -> dict:
    tr, va, te = part == "train", part == "val", part == "test"
    model = final_model().fit(X[tr].values, y[tr].values)
    p_val, p_test = p_boiler(model, X[va].values), p_boiler(model, X[te].values)
    thr = best_threshold(y[va].values, p_val)
    return {
        "model": model, "thr": thr, "p_test": p_test,
        "val": scores(y[va].values, p_val, thr),
        "test": scores(y[te].values, p_test, thr),
        "test_default": scores(y[te].values, p_test, 0.5),
        "sweep": [scores(y[te].values, p_test, t) for t in GRID],
    }


# 5- check 1: which feature groups carry the result
def ablation(blocks: dict[str, pd.DataFrame], y: pd.Series, part: pd.Series) -> list[dict]:
    rows = []
    for name, X in blocks.items():
        r = tuned(X, y, part)
        rows.append({"features": name, "n": X.shape[1], "thr": r["thr"], **{k: r["test"][k] for k in
                     ("macro_f1", "sub_recall", "bp_recall", "bp_precision")}})
    return rows


# 6- check 2: a company the model never saw
def leave_one_company_out(X: pd.DataFrame, y: pd.Series, company: pd.Series, seed: int = SEED) -> list[dict]:
    rows = []
    for c in sorted(company.unique()):
        held = company == c
        idx = X.index[~held]
        tr, va = train_test_split(idx, test_size=0.25, random_state=seed, stratify=y[idx])
        model = final_model().fit(X.loc[tr].values, y[tr].values)
        thr = best_threshold(y[va].values, p_boiler(model, X.loc[va].values))
        r = scores(y[held].values, p_boiler(model, X[held].values), thr)
        rows.append({"company": c, "n": int(held.sum()), "bp": int((y[held] == BP).sum()), **r})
    return rows


# 7- check 3: how sure the test numbers are
def bootstrap(y: np.ndarray, p_bp: np.ndarray, thr: float, n: int = 2000, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    f1s, recs = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        r = scores(y[i], p_bp[i], thr)
        f1s.append(r["macro_f1"])
        recs.append(r["sub_recall"])
    q = lambda a: [round(float(np.quantile(a, 0.025)), 4), round(float(np.quantile(a, 0.975)), 4)]  # noqa: E731
    return {"macro_f1": q(f1s), "sub_recall": q(recs), "n": n}
