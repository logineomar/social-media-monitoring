# Sentiment and reputation alerts (MI)

| File | What it is |
|---|---|
| `sentiment_alerts.py` | applies the 30% negative threshold and finds the alerts (all rules are explained at the top) |
| `test_sentiment_alerts.py` | 8 tests: `python test_sentiment_alerts.py` |
| `make_charts.py` | makes the 4 charts |
| `mt_topics.csv` | copy of Mariam's (MT) `mentions_analysis.csv`, joined on brand + id |
| `results/mentions_final_sentiment.csv` | all 27,489 mentions; use the column `final_sentiment` |
| `results/alerts.csv` | the unusual periods, with example texts |

Run again (from this folder):

    python sentiment_alerts.py --mentions mentions_with_sentiment_final.csv --out results
    python make_charts.py

`mentions_with_sentiment_final.csv` is inside `sentiment_results_final.zip`.

**Dates:** charts and alerts use the day a text was *written*. All 27,489 texts were collected on 7-13 December 2026, and 97% were
written before that. So alerts before 7 December are a test on past data, not live alerts, and older months are only a sample.
