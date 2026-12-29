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
| Gold labels | 2,500 sentences, the same count per company, seed 42. Rubric and committee: gpt-4o-mini at temperature 0 and 0.3, gpt-4o only when they disagree, majority vote | Same rubric, word for word. The saved labels in `data/labels.csv` were made by gpt-4o-mini (judges 1 and 2) and gpt-4o (the tie) |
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
python -m callfilter label      # remakes the labels: needs OPENAI_API_KEY; JUDGE_MODEL and TIE_MODEL pick the models
pytest -q
```

The full run takes a few minutes on a laptop CPU. The labels in `data/labels.csv` cost 0.10 USD
(`data/labels_cost.json`). OpenAI switches gpt-4o-mini and gpt-4o off on 14 January 2027, so a new labelling run
defaults to gpt-6-luna for judges 1 and 2 and gpt-6.2-sol for the tie. gpt-6 models take only their default
temperature, so the two small judges then differ by sampling, not by temperature. Every result here uses the saved
labels.

## Results

From `results/results.json` (full run on CI, 2026-12-29). 171 calls, 63,478 sentences, 2,500 gold labels, of which
280 (11.2%) are boilerplate. Test set: 500 sentences, 56 of them boilerplate.

**1. The notebook's ranking holds.** Same features, threshold 0.5:

| Model | Macro-F1 | Real kept | Boilerplate caught | Notebook, course data |
|---|---:|---:|---:|---:|
| Linear SVM (calibrated) | 0.921 | 98.9% | 82.1% | 0.920 |
| Logistic regression | 0.916 | 96.9% | 92.9% | 0.884 |
| Random forest | 0.861 | 99.8% | 60.7% | 0.848 |
| Gradient boosting | 0.856 | 99.6% | 60.7% | 0.876 |
| Naive Bayes | 0.830 | 99.8% | 53.6% | 0.862 |

**2. The final filter.** Scaled features plus speaker turn, calibrated linear SVM, threshold 0.51 chosen on
validation under the 96% floor. On test: 98.9% of real sentences kept (439 of 444), 82.1% of boilerplate caught
(46 of 56), macro-F1 0.921, bootstrap 95% interval 0.878 to 0.957 (2,000 resamples). It skips 10.2% of the text.

**3. What carries the result** (each set tuned the same way):

| Features | Boilerplate caught | Macro-F1 |
|---|---:|---:|
| Regex flags (25) | 41.1% | 0.769 |
| Regex + speaker turn (31) | 57.1% | 0.851 |
| MiniLM embeddings (384) | 76.8% | 0.913 |
| Regex + MiniLM, the notebook's set (409) | 75.0% | 0.906 |
| Regex + MiniLM + speaker turn (415) | 82.1% | 0.921 |

The embeddings do most of the work; the regex flags add nothing on top of them. Speaker turn adds four of the 56
test sentences. The notebook's set scores 0.906, inside the final model's interval, so that gain is a lead, not a
proof.

**4. A company the model never saw.** Trained on nine companies, tested on the tenth: real content kept between
95.6% (CSCO, the only one under the floor) and 100%; boilerplate caught between 56.0% (INTC) and 87.5% (CSCO).

**5. How much of a call is boilerplate.** Over all 63,478 sentences: 10.7% per call on average (6.5% to 17.1%),
21.1% of the prepared remarks against 8.0% of the questions and answers. 98.7% of the operator's sentences.

## Limits

- Ten large technology companies, 2016 to 2020. Calls from banks or retailers may use other stock phrases.
- The gold labels come from language models with one rubric, not from people. The two small judges agreed on
  99.9% of the sentences, so the committee rarely needed its tie-breaker; that is agreement, not proof of truth.
- The 500 test sentences hold 56 boilerplate sentences: one sentence moves boilerplate recall by 1.8 points.
- In the gold set every operator sentence is boilerplate, so the speaker features have an easy part of the job.

## Licence

Code: MIT. Labels: CC0, like the transcripts they refer to.
