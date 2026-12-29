"""Features: the notebook's regex flags, speaker-turn cues, and MiniLM sentence embeddings."""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT

# 1- regex patterns, unchanged from the notebook
PATTERNS = {
    # operator/speaker cues
    "f_operator": r"(?i)^\s*(operator|conference operator)",
    "f_speaker_intro": r"(?i)^(good\s+(morning|afternoon|evening)|thank you,?\s+\w+)",
    "f_analyst_intro": r"(?i)(analyst|from\s+(goldman|morgan|jp\s*morgan|citi|barclays|ubs|wells\s+fargo|bank\s+of\s+america|deutsche))",
    # safe-harbor / legal
    "f_safeharbor": r"(?i)(safe\s+harbor|forward.looking\s+state|actual\s+results\s+may\s+differ|risk\s+factor)",
    "f_disclaimer": r"(?i)(non.gaap|reconciliation|sec\s+filing|press\s+release|8.k|10.k|10.q)",
    "f_legal": r"(?i)(pursuant|herein|whereby|aforementioned|notwithstanding)",
    # generic housekeeping
    "f_thanks": r"(?i)\b(thank\s+you|thanks\s+for|appreciate\s+(your|the)\s+(question|time|participation))",
    "f_welcome": r"(?i)(welcome\s+to|joining\s+us\s+today|pleased\s+to\s+(have|welcome)|good\s+to\s+have)",
    "f_housekeeping": r"(?i)(replay|webcast|transcript|slide(s)?|presentation\s+is\s+available|investor\s+relations)",
    "f_turnover": r"(?i)(turn\s+(the\s+call|it)\s+(over|back)|hand\s+(it|the\s+call)\s+(over|back))",
    "f_closing": r"(?i)(that\s+concludes|this\s+concludes|end\s+of\s+(the\s+)?q&a|no\s+further\s+questions)",
    # substantive financial signals
    "f_dollar": r"\$[\d,]+(\.\d+)?\s*(million|billion|thousand)?",
    "f_pct": r"\d+(\.\d+)?\s*%",
    "f_revenue": r"(?i)\b(revenue|sales|earnings|eps|ebitda|margin|profit|loss|income|cash\s+flow|guidance|outlook)",
    "f_numbers": r"\b\d{2,}\b",
    "f_quarter": r"(?i)\b(q[1-4]|first|second|third|fourth)\s+(quarter|half)",
    "f_yoy": r"(?i)(year.over.year|yoy|quarter.over.quarter|qoq|sequentially|versus\s+(prior|last)\s+(year|quarter))",
    # question/answer signals
    "f_question": r"\?",
    "f_qa_start": r"(?i)^(my\s+question|i\s+wanted\s+to\s+ask|can\s+you\s+(comment|provide|elaborate|give))",
}
COMPILED = {k: re.compile(v) for k, v in PATTERNS.items()}


def text_features(sentence: str) -> dict:
    s = str(sentence)
    feats = {name: int(bool(p.search(s))) for name, p in COMPILED.items()}
    words = s.split()
    feats["f_short"] = int(len(s) < 60)
    feats["f_long"] = int(len(s) > 300)
    feats["f_char_len"] = len(s)
    feats["f_word_count"] = len(words)
    feats["f_digit_ratio"] = sum(c.isdigit() for c in s) / max(len(s), 1)
    feats["f_allcaps_ratio"] = sum(1 for w in words if w.isupper() and len(w) > 1) / max(len(words), 1)
    return feats


# 2- speaker-turn cues: the notebook's error analysis named these as the missing piece
def turn_features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "t_operator": (df["role"] == "operator").astype(int),
        "t_analyst": (df["role"] == "analyst").astype(int),
        "t_qa": (df["section"] == "qa").astype(int),
        "t_first": (df["pos"] == 0).astype(int),
        "t_last": (df["pos"] == df["turn_len"] - 1).astype(int),
        "t_turn_len": df["turn_len"].clip(upper=30),
    }, index=df.index)


def regex_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([text_features(s) for s in df["sentence"]], index=df.index)


# 3- all-MiniLM-L6-v2 through ONNX: same model as the notebook, no torch needed
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_DIR = ROOT / "data" / "minilm"
MAX_TOKENS = 256  # the model's own limit


def _fetch(name: str) -> Path:
    path = MODEL_DIR / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{MODEL}/resolve/{MODEL_REV}/{name}"
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path)
    return path


class Encoder:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(_fetch("tokenizer.json")))
        self.tok.enable_truncation(MAX_TOKENS)
        self.tok.enable_padding()
        self.sess = ort.InferenceSession(str(_fetch("onnx/model.onnx")), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def __call__(self, texts: list[str], batch: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok.encode_batch(texts[i:i + batch])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            hidden = self.sess.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
            m = mask[..., None].astype(np.float32)
            pooled = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)  # mean pooling
            out.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))  # unit length
        return np.vstack(out).astype(np.float32)


def embeddings(df: pd.DataFrame, encoder: Encoder | None = None) -> pd.DataFrame:
    e = (encoder or Encoder())(df["sentence"].tolist())
    return pd.DataFrame(e, index=df.index, columns=[f"emb_{i}" for i in range(e.shape[1])])
