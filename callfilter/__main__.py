"""python -m callfilter [all | label | --quick]"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from . import data, features, gold, models

# 1- output places
OUT = data.ROOT / "results"
QUICK = data.ROOT / "results-quick"


def write(folder, name, obj):
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")


# 2- per-call share of boilerplate, from the final model over every sentence
def call_shares(sents: pd.DataFrame, p_bp: np.ndarray, thr: float) -> list[dict]:
    s = sents.assign(bp=p_bp >= thr)
    rows = []
    for (tk, d), g in s.groupby(["ticker", "date"]):
        rows.append({
            "ticker": tk, "date": d, "n": len(g), "share": round(float(g["bp"].mean()), 4),
            "prepared": round(float(g.loc[g.section == "prepared", "bp"].mean()), 4),
            "qa": round(float(g.loc[g.section == "qa", "bp"].mean()), 4),
        })
    return rows


def errors(g: pd.DataFrame, y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = np.where(p >= thr, models.BP, models.SUB)
    fn = g[(y == models.BP) & (pred == models.SUB)]
    fp = g[(y == models.SUB) & (pred == models.BP)]
    return {"missed_boilerplate": {"n": len(fn), "by_role": fn["role"].value_counts().to_dict()},
            "flagged_substantive": {"n": len(fp), "by_role": fp["role"].value_counts().to_dict()}}


# 3- the full run
def run(quick: bool = False):
    t0 = time.time()
    sents = data.load_sentences()
    g = gold.load_gold(sents)
    y = g["label"]
    part = models.split(g)
    rx, tn = features.regex_matrix(g), features.turn_features(g)
    blocks = {"regex": rx, "regex+turn": pd.concat([rx, tn], axis=1)}
    if not quick:
        enc = features.Encoder()
        em = features.embeddings(g, enc)
        blocks |= {"embeddings": em, "regex+embeddings": pd.concat([rx, em], axis=1),
                   "regex+embeddings+turn": pd.concat([rx, em, tn], axis=1)}
    base = "regex" if quick else "regex+embeddings"  # the notebook's feature set
    final = "regex+turn" if quick else "regex+embeddings+turn"

    res = {
        "data": {"dataset": data.DATASET, "revision": data.REVISION, "calls": int(sents[["ticker", "date"]].drop_duplicates().shape[0]),
                 "companies": int(sents["ticker"].nunique()), "sentences": len(sents), "first": sents["date"].min(),
                 "last": sents["date"].max()},
        "gold": {"n": len(g), "boilerplate": int((y == models.BP).sum()), "agree_12": round(float((g.judge1 == g.judge2).mean()), 4),
                 "to_judge3": int((g.judge1 != g.judge2).sum()), "split": part.value_counts().to_dict(),
                 "by_role": g.groupby("role")["label"].apply(lambda s: round(float((s == models.BP).mean()), 4)).to_dict()},
        "leaderboard": models.leaderboard(blocks[base], y, part),
    }
    t_base, t_final = models.tuned(blocks[base], y, part), models.tuned(blocks[final], y, part)
    te = (part == "test").values
    for key, t in (("notebook_model", t_base), ("final_model", t_final)):
        res[key] = {"features": base if key == "notebook_model" else final, "thr": t["thr"], "val": t["val"], "test": t["test"],
                    "test_default": t["test_default"], "errors": errors(g[te], y[te].values, t["p_test"], t["thr"])}
    res["final_model"]["bootstrap"] = models.bootstrap(y[te].values, t_final["p_test"], t_final["thr"])
    res["ablation"] = models.ablation(blocks, y, part)
    res["loco"] = models.leave_one_company_out(blocks[final], y, g["ticker"])
    test_scores = {"thr": t_final["thr"], "floor": models.RECALL_FLOOR, "y": [int(v == models.BP) for v in y[te]],
                   "p": [round(float(v), 4) for v in t_final["p_test"]], "sweep": t_final["sweep"]}

    if not quick:  # every sentence of every call through the final model
        X_all = pd.concat([features.regex_matrix(sents), features.embeddings(sents, enc), features.turn_features(sents)], axis=1)
        p_all = models.p_boiler(t_final["model"], X_all[blocks[final].columns].values)
        calls = call_shares(sents, p_all, t_final["thr"])
        sh = np.array([c["share"] for c in calls])
        res["corpus"] = {"share_mean": round(float(sh.mean()), 4), "share_min": round(float(sh.min()), 4),
                         "share_max": round(float(sh.max()), 4),
                         "prepared": round(float(np.mean([c["prepared"] for c in calls])), 4),
                         "qa": round(float(np.mean([c["qa"] for c in calls])), 4),
                         "by_role": {r: round(float((p_all[(sents.role == r).values] >= t_final["thr"]).mean()), 4)
                                     for r in ("operator", "company", "analyst")}}
        write(OUT, "calls.json", calls)
    res["seconds"] = round(time.time() - t0, 1)
    folder = QUICK if quick else OUT
    write(folder, "results.json", res)
    write(folder, "test_scores.json", test_scores)
    print(json.dumps({k: res[k] for k in ("data", "gold")}, indent=1))
    print("notebook model", res["notebook_model"]["test"], "\nfinal model", res["final_model"]["test"])


# 4- entry
if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["label"]:
        gold.label(data.load_sentences())
    else:
        run(quick="--quick" in args)
