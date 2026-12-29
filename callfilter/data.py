"""Transcripts: download the pinned public set, parse speaker turns, cut sentences."""

from __future__ import annotations

import hashlib
import re
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd

# 1- sources and paths
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
DATASET = "jlh-ibm/earnings_call"  # CC0 1.0, mirror of doi:10.34894/TJE0D0
REVISION = "0f4669f29e8cb784a3da60005a8d82f12dad102f"
ZIP_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/transcripts.zip"
ZIP = RAW / "transcripts.zip"
MIN_CHARS = 40  # as in the original notebook


# 2- download once
def download(path: Path = ZIP) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {ZIP_URL}")
        urllib.request.urlretrieve(ZIP_URL, path)
    return path


def transcript_files(path: Path = ZIP) -> dict[str, str]:
    """{'AAPL/2016-Apr-26-AAPL.txt': text} for every full transcript in the archive."""
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            parts = name.split("/")
            if name.endswith(".txt") and len(parts) == 3:
                text = z.read(name).decode("utf-8", "ignore")
                if "Event Transcript" in text[:300]:  # 17 files are edited briefs, not transcripts
                    out[f"{parts[1]}/{parts[2]}"] = text
    return out


# 3- parse one transcript into speaker turns
SEP = re.compile(r"^[-=]{20,}\s*$")
SPEAKER = re.compile(r"^(?P<who>\S.*?)\s+\[(?P<n>\d+)\]\s*$")
SECTIONS = {"Presentation": "prepared", "Questions and Answers": "qa"}
ENDS = ("Definitions", "Disclaimer")


def call_date(name: str) -> str:
    """'AAPL/2016-Apr-26-AAPL.txt' -> '2016-04-26'."""
    stem = Path(name).stem
    return datetime.strptime(stem[:11], "%Y-%b-%d").strftime("%Y-%m-%d")


def participants(lines: list[str]) -> dict[str, str]:
    """Names listed at the top: company people and call participants."""
    roles, group = {}, None
    for line in lines:
        s = line.strip()
        if s == "Corporate Participants":
            group = "company"
        elif s.startswith("Conference Call Partici"):  # the source spells it "Participiants"
            group = "analyst"
        elif s in SECTIONS:
            break
        elif group and s.startswith("* "):
            roles[s[2:].strip()] = group
    return roles


def role_of(who: str, roles: dict[str, str]) -> str:
    if who.lower().startswith("operator"):
        return "operator"
    name = who.split(",")[0].strip()
    if name in roles:
        return roles[name]
    return "analyst" if "analyst" in who.lower() else "company"


def turns(text: str) -> list[dict]:
    """Speaker turns of the call body, with section and role; header and legal footer dropped."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    roles = participants(lines)
    out, section, cur = [], None, None
    for line in lines:
        s = line.strip()
        if s in SECTIONS:
            section = SECTIONS[s]
            cur = None
            continue
        if s in ENDS and section:
            break
        if section is None or SEP.match(s):
            continue
        m = SPEAKER.match(s)
        if m:
            cur = {"section": section, "role": role_of(m["who"], roles), "lines": []}
            out.append(cur)
        elif cur is not None:
            cur["lines"].append(line.rstrip("\n"))
    return out


# 4- sentences, as in the notebook: paragraphs, de-duplicated, split, 40 characters or more
def paragraphs(turn_lines: list[str]) -> list[str]:
    paras, buf = [], []
    for line in turn_lines:
        if line.strip():
            buf.append(line.strip())
        if not line.strip() or line.endswith("  "):  # blank line or two trailing spaces end a paragraph
            if buf:
                paras.append(" ".join(buf))
                buf = []
    if buf:
        paras.append(" ".join(buf))
    return paras


def split_sentences(text: str) -> list[str]:
    from nltk.tokenize import sent_tokenize

    return sent_tokenize(text)


def sha(sentence: str) -> str:
    return hashlib.sha1(sentence.encode("utf-8")).hexdigest()[:12]


def sentences(files: dict[str, str]) -> pd.DataFrame:
    rows = []
    for name, text in files.items():
        ticker, date = name.split("/")[0], call_date(name)
        seen = set()
        for t_idx, turn in enumerate(turns(text)):
            paras = list(dict.fromkeys(paragraphs(turn["lines"])))
            sents = [s.strip() for p in paras for s in split_sentences(p)]
            sents = [s for s in sents if len(s) >= MIN_CHARS]
            for pos, s in enumerate(sents):
                if s in seen:
                    continue
                seen.add(s)
                rows.append({
                    "ticker": ticker, "date": date, "section": turn["section"], "role": turn["role"],
                    "turn": t_idx, "pos": pos, "turn_len": len(sents), "sentence": s,
                })
    df = pd.DataFrame(rows)
    df["k"] = df.groupby(["ticker", "date"]).cumcount()
    df["id"] = df["ticker"] + "-" + df["date"] + "-" + df["k"].map("{:04d}".format)
    df["sha"] = df["sentence"].map(sha)
    return df.drop(columns="k")


def load_sentences() -> pd.DataFrame:
    return sentences(transcript_files(download()))
