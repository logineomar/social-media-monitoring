# Sentiment and reputation (MI)

This part labels texts about Emirates, Qatar Airways and Etihad as **negative, neutral or positive** (English and Arabic), compares the
airlines, and finds periods with unusually many negative texts.

**Main results**

- The final model is right on **72.5%** of 200 hand-labelled Emirates texts (macro-F1 0.692).
- Emirates has the lowest negative share in YouTube comments, app reviews and news. On YouTube the gap to Qatar Airways is only about one point.
- From June to 13 December 2026 the alert rules found **4 alerts**: 2 for Etihad, 2 for Qatar Airways, none for Emirates.

## What was done

1. Prepared labelled data: 46,308 training, 9,116 validation and 10,431 test texts.
2. Trained and compared HMM, RNN, LSTM, GRU and a transformer (XLM-RoBERTa), plus a TF-IDF baseline.
3. Added airline data and pretrained word vectors, and compared again (version 1 and version 2).
4. Labelled 398 texts from our own data and fine-tuned the final model on them.
5. Labelled all 27,489 collected texts, compared the airlines and built the alerts.
6. Tested the same model and rules on new days (14-21 December).
7. Built a demo app.

## 1. Model comparison

Settings were chosen by validation macro-F1, never on a test set. All models used the same training data (version 2).

| Model | Validation macro-F1 | Public test accuracy | Public test macro-F1 | Emirates accuracy | Emirates macro-F1 |
|---|---|---|---|---|---|
| Transformer, fine-tuned | **0.836** | **77.0%** | **0.762** | **65.5%** | 0.592 |
| TF-IDF + logistic regression (baseline) | 0.797 | 73.8% | 0.726 | 65.0% | 0.586 |
| GRU | 0.793 | 72.7% | 0.711 | 62.5% | 0.554 |
| LSTM | 0.791 | 73.1% | 0.717 | 62.0% | 0.571 |
| RNN | 0.786 | 72.8% | 0.713 | 63.5% | 0.578 |
| HMM | 0.710 | 64.2% | 0.622 | 49.0% | 0.462 |
| Transformer, not fine-tuned | 0.710 | 68.2% | 0.675 | **65.5%** | **0.625** |

Public test = 8,534 texts from public datasets. Emirates test = 200 hand-labelled texts (36 negative, 80 neutral, 84 positive).
All scores: [model_comparison.csv](model_comparison.csv). All settings tried: [model_tuning.csv](model_tuning.csv).

## 2. Version 1 and version 2

Version 2 added 11,467 airline reviews (Singapore Airlines and our app reviews) and pretrained fastText vectors for RNN, LSTM and GRU.

| Model | Public accuracy v1 | Public accuracy v2 | Emirates accuracy v1 | Emirates accuracy v2 |
|---|---|---|---|---|
| TF-IDF baseline | 73.9% | 73.8% | 63.0% | 65.0% |
| RNN | 68.2% | 72.8% | 54.0% | 63.5% |
| LSTM | 68.7% | 73.1% | 57.5% | 62.0% |
| GRU | 67.3% | 72.7% | 55.0% | 62.5% |
| HMM | 65.9% | 64.2% | 48.0% | 49.0% |
| Transformer, fine-tuned | 77.8% | 77.0% | 70.0% | 65.5% |

It helped the RNN, LSTM and GRU, but not the transformer. So the next step was to train on texts from this project.

## 3. Final model

XLM-RoBERTa (`cardiffnlp/twitter-xlm-roberta-base-sentiment`) fine-tuned on 248 of our own texts plus 2,000 random training rows per
epoch. It was chosen on 150 other texts, as the mean of 3 runs ([final_model_choice.csv](final_model_choice.csv)).
An AI model (Claude) proposed the labels of these 398 texts and a team member rechecked part of them. In a blind check of 50 texts
they agreed on 37 (74%, Cohen's kappa 0.56).

| Measure | Original model | Version 1 | Version 2 | **Final** |
|---|---|---|---|---|
| Emirates accuracy | 65.5% | 70.0% | 67.0% | **72.5%** |
| Emirates macro-F1 | 0.625 | 0.650 | 0.636 | **0.692** |
| Emirates accuracy, Arabic | 56% | 62% | 59% | **71%** |
| Complaints found (recall) | **55.6%** | 38.9% | 44.4% | 50.0% |
| Negative labels that are correct (precision) | 54.1% | 63.6% | 64.0% | **69.2%** |
| Public test accuracy | 68.2% | **77.8%** | 77.2% | 74.6% |

Version 2 was trained again for this last run, so its scores differ slightly from section 1. The gain of the final model over version 2 is
5.5 points (95% range -0.5 to +11.5), so with 200 texts it could still be chance. Table: [final_model_test.csv](final_model_test.csv).

![Confusion matrix of the final model](final_confusion_matrix.png)

**30% rule:** a text is also labelled negative when its negative probability is at least 30%. This was chosen on validation. On the Emirates
test it finds 20 of 36 complaints instead of 18, and accuracy stays at 72.5%.

## 4. Airline comparison

Share of negative texts, collected up to 13 December 2026:

| Source | Emirates | Qatar Airways | Etihad |
|---|---|---|---|
| YouTube comments | **21%** | 22% | 35% |
| App reviews | **22%** | 62% | 84% |
| News headlines | **9%** | 15% | 21% |

![Sentiment by airline and source](../../reputation/results/1_sentiment_by_airline_and_source.png)

What Emirates texts complain about, using the topics from MT:

![Emirates complaints by topic](../../reputation/results/3_emirates_complaints_by_topic.png)

## 5. Reputation alerts

A period is an alert when it has at least 10 texts and 5 negatives, is at least 10 points more negative than the 28 days before, is unlikely
to be chance (Fisher's exact test, p < 0.01), and the negatives come from at least 3 channels with none above half. The channel rule does not
apply to app reviews. Periods that fail only the channel rule are listed as "one channel".

| Period (2026) | Airline | Source | Level | Negative | Usual |
|---|---|---|---|---|---|
| 11 Dec | Qatar Airways | YouTube | Watch | 8 of 13 | 23% |
| 18-25 Nov | Etihad | News | **High** | 11 of 22 | 10% |
| 7-15 Oct | Etihad | News | Watch | 8 of 10 | 24% |
| 10-19 Aug | Qatar Airways | App reviews | Watch | 29 of 37 | 50% |

![Alerts timeline](../../reputation/results/4_alerts_timeline.png)

97% of the texts were written before collection started on 7 December, so this is a test on past data, not live warnings.

**New days, 14-21 December:** no alert, and one one-channel period (Emirates, 19 December: 52 of 127 comments negative, 98% of them from one
channel, Dj's Aviation).

![New days](../../reputation/results_new_days/5_new_days.png)

## 6. Demo app

| Try a text | Compare the airlines | Reputation alerts |
|---|---|---|
| ![Try a text](app_try_a_text.png) | ![Compare the airlines](app_compare.png) | ![Reputation alerts](app_alerts.png) |

How to run it: [reputation/README.md](../../reputation/README.md). The model (1.1 GB) is too big for GitHub,
so it is on Google Drive: **[download xlmr_final.zip](https://drive.google.com/drive/folders/1YHKhbURE2CpdrP5285m2Fs6b7ZgPwEdL?usp=sharing)**. Unzip it into `models/`. Only "Try a text" needs it.

## Limitations

- The Emirates test has only 200 texts, so 72.5% is uncertain by about 6 points either way.
- Errors of earlier models on this test guided which extra texts were labelled. No test text was used for training.
- 16 of the 36 complaints are still missed. Sarcasm, Arabic dialect and mixed opinions are the hardest.
- The model reads tone, not target: anger at Boeing under an Emirates video counts as negative for Emirates.
- Some app reviews in the airline comparison were also in the training data, with labels from their star ratings.

## Where everything is

| File | Content |
|---|---|
| [sentiment_model_comparison.ipynb](../../notebooks/sentiment_model_comparison.ipynb) | all models (version 2) |
| [sentiment_final_model.ipynb](../../notebooks/sentiment_final_model.ipynb) | the final model |
| [sentiment_new_days.ipynb](../../notebooks/sentiment_new_days.ipynb) | labels for the later texts |
| [reputation/](../../reputation) | alerts, charts, results and the app |
| `emirates_baseline_*` | the first baseline (before the comparison) |
