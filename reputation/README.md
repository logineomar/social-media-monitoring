# Sentiment and reputation alerts (MI)

| File | What it is |
|---|---|
| `sentiment_alerts.py` | applies the 30% negative threshold and finds the alerts (all rules are explained at the top) |
| `test_sentiment_alerts.py` | 8 tests: `python test_sentiment_alerts.py` |
| `make_charts.py` | makes the 4 charts |
| `app.py`, `sentiment_model.py`, `topics.py` | the demo app (3 pages), the model loader and the topic names |
| `test_app.py` | opens every page of the app: `python test_app.py` |
| `make_new_days_chart.py` | makes the 14-21 December chart |
| `mt_topics.csv` | copy of Mariam's (MT) `mentions_analysis.csv`, joined on brand + id |
| `results/mentions_final_sentiment.csv` | all 27,489 mentions; use the column `final_sentiment` |
| `results/alerts.csv` | the unusual periods, with example texts |

Run again (from this folder):

    python sentiment_alerts.py --mentions mentions_with_sentiment_final.csv --out results
    python make_charts.py

`mentions_with_sentiment_final.csv` is inside `sentiment_results_final.zip`.

**Dates:** charts and alerts use the day a text was *written*. All 27,489 texts were collected on 7-13 December 2026, and 97% were
written before that. So alerts before 7 December are a test on past data, not live alerts, and older months are only a sample.

## Test on new days (14-21 December 2026)

4,416 texts collected after the 13 December version were labelled with the same model and the same rules (nothing was changed).
1,076 usable texts were written on these days. Result: **no alert**, and one spike listed as "one channel": Emirates, 19 December,
52 negative of 127 YouTube comments, 98% of them under one Dj's Aviation video about the delayed engines of a new aircraft.

    python sentiment_alerts.py --mentions mentions_with_sentiment_to_21dec.csv --out results_new_days --start 2026-12-14

## Demo app

    pip install streamlit torch transformers scipy matplotlib
    streamlit run app.py

### Get the model

The model is too big for GitHub (1.1 GB), so it is on Google Drive: **[download xlmr_final.zip](https://drive.google.com/drive/folders/1YHKhbURE2CpdrP5285m2Fs6b7ZgPwEdL?usp=sharing)**

1. Download `xlmr_final.zip` and unzip it.
2. Put the folder `xlmr_final` inside `models/`, so that this file exists: `models/xlmr_final/model.safetensors`
   (not `models/xlmr_final/xlmr_final/...`).
3. Start the app. It finds the model by itself, and git ignores this folder.

Only the page "Try a text" needs the model. Without it, the
pages "Compare the airlines" and "Reputation alerts" still work. The app only predicts; it never trains.
