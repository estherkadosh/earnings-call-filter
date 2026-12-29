# earnings-call-filter

[![ci](https://github.com/estherkadosh/earnings-call-filter/actions/workflows/ci.yml/badge.svg)](https://github.com/estherkadosh/earnings-call-filter/actions/workflows/ci.yml)

**Which sentences of an earnings call can a reader skip, without losing the ones that matter?**

An earnings call mixes real content (numbers, guidance, answers) with stock phrases: welcomes, safe-harbour
warnings, operator cues, thanks. This package flags the stock phrases under a hard rule: at least 96% of the real
sentences must be kept. Losing a real sentence costs more than reading one more "thank you".

The pipeline comes from my course project on earnings-call transcripts (the BPClassifier notebook). The course
transcripts cannot be published, so this package reruns the same method on a public set and adds three checks the
notebook did not run.

## Data

- Transcripts: *Stock Values and Earnings Call Transcripts: a Sentiment Analysis Dataset* (Roozen and Lelli, 2021),
  [doi:10.34894/TJE0D0](https://doi.org/10.34894/TJE0D0), CC0 1.0, through its
  [Hugging Face mirror](https://huggingface.co/datasets/jlh-ibm/earnings_call) at revision `0f4669f`. Ten NASDAQ
  companies, 2016 to 2020. 17 of Apple's 19 files are edited briefs, not transcripts, and are left out.
- The files still carry the transcript vendor's copyright line. **This repository stores no transcript text.**
  `data/labels.csv` holds sentence ids, a hash of each sentence and the labels. The code downloads the pinned archive
  and rebuilds every sentence; a hash that does not match stops the run.

## Method

| Step | As in the notebook | Here |
|---|---|---|
| Sentences | Paragraphs, duplicates removed, NLTK sentence split, 40 characters or more | Same. The call header, speaker lines and legal footer are removed first; speaker and section are kept for each sentence |
| Gold labels | 2,500 sentences, the same count per company, seed 42. Rubric and committee: gpt-4o-mini at temperature 0 and 0.3, gpt-4o only when they disagree, majority vote | Same rubric, word for word, and the same models |
| Features | 19 regex flags, 6 length and digit features, all-MiniLM-L6-v2 embeddings (384) | Same. Embeddings through ONNX Runtime, checked against the original model (cosine 1.000) |
| Models | Logistic regression, linear SVM (calibrated), random forest, gradient boosting, naive Bayes; split 60/20/20 | Same settings |
| Threshold | Swept on validation, 0.05 to 0.94: best macro-F1 with substantive recall ≥ 0.96 | Same |
| New | | Speaker-turn features (who speaks, first or last sentence of a turn), which the notebook's error analysis named as the fix; a leave-one-company-out test; bootstrap intervals; the share of boilerplate in every call |

FinBERT, SetFit and fastText from the notebook are not rerun: they need a GPU or large downloads, and the classical
models are the ones the notebook chose.

## Run

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt_tab')"
python -m callfilter            # downloads the transcripts and MiniLM, writes results/*.json
python -m callfilter --quick    # regex and speaker features only, no model download, writes results-quick/
python -m callfilter label      # remakes the labels: needs OPENAI_API_KEY, about 0.10 USD
pytest -q
```

The full run takes a few minutes on a laptop CPU. The labels in `data/labels.csv` cost 0.10 USD
(`data/labels_cost.json`).

## Results

Filled in from `results/results.json` after the full run.

## Limits

- Ten technology companies, 2016 to 2020. Calls from banks or retailers may use other stock phrases.
- The gold labels come from language models with one rubric, not from people. The two small judges agreed on
  99.9% of the sentences, so the committee rarely needed its tie-breaker; that is agreement, not proof of truth.
- 500 test sentences hold about 56 boilerplate sentences, so recall on boilerplate moves by several points with a
  handful of sentences.

## Licence

Code: MIT. Labels: CC0, like the transcripts they refer to.
