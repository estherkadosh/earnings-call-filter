"""Gold labels: a stratified sample judged by a three-model committee, as in the original notebook."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .data import ROOT

# 1- settings from the notebook
SAMPLE_SIZE = 2500
SEED = 42
LABELS = ROOT / "data" / "labels.csv"  # ids and votes only, no transcript text
COST = ROOT / "data" / "labels_cost.json"
SAVED_JUDGES = [("gpt-4o-mini", 0.0), ("gpt-4o-mini", 0.3), ("gpt-4o", 0.0)]  # made data/labels.csv
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-6-luna")  # judges 1 and 2; gpt-4o-mini is switched off on 14 Jan 2027
TIE_MODEL = os.getenv("TIE_MODEL", "gpt-6.2-sol")  # judge 3, only on disagreement
JUDGES = [(JUDGE_MODEL, 0.0), (JUDGE_MODEL, 0.3), (TIE_MODEL, 0.0)]
PRICES = {"gpt-4o-mini": (0.15, 0.60), "gpt-4o": (2.50, 10.00),  # USD per million tokens, in and out
          "gpt-6-luna": (0.10, 0.50), "gpt-6.2-sol": (2.00, 10.00)}

# the rubric is quoted from the notebook, line for line
RUBRIC = """you are a financial nlp expert labeling sentences from earnings call transcripts.
label each sentence as exactly one of:
- boilerplate: scripted intros, safe-harbor warnings, operator instructions, generic thanks, housekeeping, forward-looking disclaimers, analyst name introductions
- substantive: financial numbers, revenue or earnings guidance, segment commentary, strategy, q&a specifics, material business information
respond with one word only: boilerplate or substantive"""  # noqa: E501


# 2- stratified sample: the same count from every company
def sample(sentences: pd.DataFrame, size: int = SAMPLE_SIZE, seed: int = SEED) -> pd.DataFrame:
    n = size // sentences["ticker"].nunique()
    parts = [g.sample(min(len(g), n), random_state=seed) for _, g in sentences.groupby("ticker")]
    return pd.concat(parts).reset_index(drop=True)


# 3- one judge call
def options(model: str, temperature: float) -> dict:
    """gpt-6 models take only their default temperature and spend tokens on reasoning: give them room."""
    if model.startswith("gpt-6"):
        least = "none" if ("luna" in model or "terra" in model) else "low"
        return {"max_completion_tokens": 300, "reasoning_effort": least}
    return {"temperature": temperature, "max_tokens": 5}


class Committee:
    def __init__(self):
        import openai

        missing = {m for m, _ in JUDGES} - set(PRICES)
        if missing:
            raise ValueError(f"add a price to PRICES for {sorted(missing)}")

        self.client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"].strip())
        self.tokens = {m: [0, 0] for m, _ in JUDGES}

    def ask(self, sentence: str, model: str, temperature: float) -> str | None:
        for attempt in range(4):
            try:
                r = self.client.chat.completions.create(
                    model=model, **options(model, temperature),
                    messages=[{"role": "system", "content": RUBRIC}, {"role": "user", "content": sentence}],
                )
                self.tokens[model][0] += r.usage.prompt_tokens
                self.tokens[model][1] += r.usage.completion_tokens
                label = r.choices[0].message.content.strip().lower()
                return label if label in ("boilerplate", "substantive") else "substantive"  # notebook fallback
            except Exception as e:  # rate limits, timeouts
                print(f"retry {attempt + 1}: {type(e).__name__}")
                time.sleep(5 * (attempt + 1))
        return None

    def judge(self, sentence: str) -> tuple:
        j1 = self.ask(sentence, *JUDGES[0])
        j2 = self.ask(sentence, *JUDGES[1])
        j3 = self.ask(sentence, *JUDGES[2]) if j1 != j2 else j1  # expensive judge only on disagreement
        return j1, j2, j3

    def usd(self) -> float:
        return sum(i * PRICES[m][0] / 1e6 + o * PRICES[m][1] / 1e6 for m, (i, o) in self.tokens.items())


def vote(j1, j2, j3) -> str:
    return "boilerplate" if [j1, j2, j3].count("boilerplate") >= 2 else "substantive"


# 4- label the sample and save ids, votes and cost
def label(sentences: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    gold = sample(sentences)
    committee = Committee()
    with ThreadPoolExecutor(workers) as pool:
        votes = list(pool.map(committee.judge, gold["sentence"]))
    gold[["judge1", "judge2", "judge3"]] = pd.DataFrame(votes, index=gold.index)
    gold = gold.dropna(subset=["judge1", "judge2", "judge3"])
    gold["label"] = [vote(*v) for v in gold[["judge1", "judge2", "judge3"]].values]
    gold[["id", "sha", "ticker", "date", "judge1", "judge2", "judge3", "label"]].to_csv(LABELS, index=False)
    COST.write_text(json.dumps({"tokens": committee.tokens, "usd": round(committee.usd(), 4),
                                "date": time.strftime("%Y-%m-%d")}, indent=2))
    return gold


def load_gold(sentences: pd.DataFrame, path: Path = LABELS) -> pd.DataFrame:
    """Join the saved labels to the rebuilt sentences; every hash must match."""
    labels = pd.read_csv(path)
    gold = labels.merge(sentences, on=["id", "sha", "ticker", "date"], how="left", validate="one_to_one")
    missing = gold["sentence"].isna().sum()
    if missing:
        raise ValueError(f"{missing} labelled sentences were not rebuilt; check the dataset revision")
    return gold
