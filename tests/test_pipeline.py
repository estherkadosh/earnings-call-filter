import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix, f1_score

from callfilter import data, features, gold, models

# 1- a made-up call in the source's layout (no real transcript text)
CALL = """\r
Thomson Reuters StreetEvents Event Transcript\r
E D I T E D   V E R S I O N\r
\r
Q1 2019 Example Corp Earnings Call\r
================================================================================\r
Corporate Participants\r
================================================================================\r
 * Ann Lee\r
   Example Corp - CFO\r
================================================================================\r
Conference Call Participiants\r
================================================================================\r
 * Bo Chan\r
   Some Bank - Analyst\r
================================================================================\r
Presentation\r
--------------------------------------------------------------------------------\r
Operator    [1]\r
--------------------------------------------------------------------------------\r
Good day, and welcome to the Example Corp first quarter call. Short line.\r
\r
--------------------------------------------------------------------------------\r
Ann Lee,  Example Corp - CFO    [2]\r
--------------------------------------------------------------------------------\r
Revenue grew 12% year over year to $3.4 billion in the quarter.  \r
Gross margin was 41%, up two points on a better product mix.\r
================================================================================\r
Questions and Answers\r
--------------------------------------------------------------------------------\r
Bo Chan,  Some Bank - Analyst    [3]\r
--------------------------------------------------------------------------------\r
Can you comment on how pricing moved during the quarter, please?\r
================================================================================\r
Disclaimer\r
================================================================================\r
THIS TEXT IS A LEGAL FOOTER AND MUST NOT BECOME A SENTENCE AT ALL.\r
"""


def make_zip(tmp_path):
    path = tmp_path / "t.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("transcripts/EXC/2019-Apr-30-EXC.txt", CALL)
        z.writestr("transcripts/EXC/2019-Jan-30-EXC.txt", CALL.replace("Event Transcript", "Event Brief"))
        z.writestr("transcripts/train.txt", "EXC/2019-Apr-30-EXC.txt")
    return path


def test_parse_turns_roles_and_footer():
    t = data.turns(CALL)
    assert [x["role"] for x in t] == ["operator", "company", "analyst"]
    assert [x["section"] for x in t] == ["prepared", "prepared", "qa"]
    assert not any("FOOTER" in line for x in t for line in x["lines"])


def test_sentences_ids_and_briefs(tmp_path):
    files = data.transcript_files(make_zip(tmp_path))
    assert list(files) == ["EXC/2019-Apr-30-EXC.txt"]  # the brief is left out
    df = data.sentences(files)
    assert (df["sentence"].str.len() >= data.MIN_CHARS).all()
    assert "Short line." not in df["sentence"].tolist()
    assert df["id"].tolist() == [f"EXC-2019-04-30-{k:04d}" for k in range(len(df))]
    assert df.loc[df.sentence.str.startswith("Revenue"), "pos"].item() == 0
    assert df.loc[df.sentence.str.startswith("Gross"), "turn_len"].item() == 2
    assert data.call_date("EXC/2019-Apr-30-EXC.txt") == "2019-04-30"


# 2- features
def test_regex_flags_on_own_sentences():
    f = features.text_features("Thank you, operator, and welcome to the call.")
    assert f["f_thanks"] == 1 and f["f_welcome"] == 1 and f["f_pct"] == 0
    f = features.text_features("Revenue rose 12% year-over-year to $3.4 billion.")
    assert f["f_revenue"] == 1 and f["f_pct"] == 1 and f["f_dollar"] == 1 and f["f_yoy"] == 1
    assert len(f) == len(features.PATTERNS) + 6


def test_turn_features(tmp_path):
    df = data.sentences(data.transcript_files(make_zip(tmp_path)))
    t = features.turn_features(df)
    assert t["t_operator"].sum() == 1 and t["t_analyst"].sum() == 1
    assert (t["t_first"] + t["t_last"] >= 1).all()


@pytest.mark.skipif(not (features.MODEL_DIR / "onnx" / "model.onnx").exists(), reason="model not downloaded")
def test_encoder_unit_length():
    e = features.Encoder()(["Revenue was up.", "Thank you."])
    assert e.shape == (2, 384)
    assert np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-5)


# 3- labels and metrics
def test_vote_and_sample():
    assert gold.vote("boilerplate", "substantive", "boilerplate") == "boilerplate"
    assert gold.vote("substantive", "substantive", "substantive") == "substantive"
    df = pd.DataFrame({"ticker": ["A"] * 30 + ["B"] * 5, "x": range(35)})
    s = gold.sample(df, size=20)
    assert s["ticker"].value_counts().to_dict() == {"A": 10, "B": 5}


def test_judges_are_a_setting():
    assert gold.options("gpt-4o-mini", 0.3) == {"temperature": 0.3, "max_tokens": 5}
    assert gold.options("gpt-6-luna", 0.3) == {"max_completion_tokens": 300, "reasoning_effort": "none"}
    assert gold.options("gpt-6.2-sol", 0.0)["reasoning_effort"] == "low"
    assert all(m in gold.PRICES for m, _ in gold.JUDGES + gold.SAVED_JUDGES)
    saved = json.loads(gold.COST.read_text(encoding="utf-8"))["tokens"]
    assert set(saved) == {m for m, _ in gold.SAVED_JUDGES}  # the models that made the saved labels


def test_scores_match_sklearn():
    rng = np.random.default_rng(0)
    y = np.where(rng.random(300) < 0.2, models.BP, models.SUB)
    p = np.clip((y == models.BP) * 0.4 + rng.random(300) * 0.6, 0, 1)
    r = models.scores(y, p, 0.5)
    pred = np.where(p >= 0.5, models.BP, models.SUB)
    (tp, fn), (fp, tn) = confusion_matrix(y, pred, labels=[models.BP, models.SUB])
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (tp, fn, fp, tn)
    assert r["macro_f1"] == round(f1_score(y, pred, average="macro"), 4)


def test_threshold_keeps_floor():
    rng = np.random.default_rng(1)
    y = np.where(rng.random(500) < 0.2, models.BP, models.SUB)
    p = np.clip((y == models.BP) * 0.3 + rng.random(500) * 0.7, 0, 1)
    thr = models.best_threshold(y, p)
    assert models.scores(y, p, thr)["sub_recall"] >= models.RECALL_FLOOR


def test_split_is_stratified():
    g = pd.DataFrame({"label": [models.BP] * 100 + [models.SUB] * 400})
    part = models.split(g)
    assert part.value_counts().to_dict() == {"train": 300, "val": 100, "test": 100}
    assert (g.label[part == "test"] == models.BP).sum() == 20


# 4- saved results agree with themselves
RESULTS = data.ROOT / "results" / "results.json"


@pytest.mark.skipif(not RESULTS.exists(), reason="no full run saved")
def test_saved_results():
    r = json.loads(RESULTS.read_text())
    n_test = r["gold"]["split"]["test"]
    for key in ("notebook_model", "final_model"):
        t = r[key]["test"]
        assert t["tp"] + t["fn"] + t["fp"] + t["tn"] == n_test
        assert r[key]["val"]["sub_recall"] >= 0.96
    lo, hi = r["final_model"]["bootstrap"]["macro_f1"]
    assert lo <= r["final_model"]["test"]["macro_f1"] <= hi
    assert sum(c["n"] for c in r["loco"]) == r["gold"]["n"]
    s = json.loads((data.ROOT / "results" / "test_scores.json").read_text())
    assert len(s["y"]) == len(s["p"]) == n_test
    assert models.scores(np.where(np.array(s["y"]) == 1, models.BP, models.SUB), np.array(s["p"]), s["thr"])["tn"] == r["final_model"]["test"]["tn"]


def test_csv_has_no_text():
    path = gold.LABELS
    if not path.exists():
        pytest.skip("labels not made")
    cols = io.StringIO(path.read_text().splitlines()[0]).read().split(",")
    assert "sentence" not in cols
