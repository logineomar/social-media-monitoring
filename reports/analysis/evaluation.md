# Evaluation of the topic model and NER

## Topic coherence on the test split (automatic)

Both models were fitted on the train split; LDA's k was chosen on val.

| Model | Topics | c_v (test) | NPMI (test) | Diversity | c_v (train) |
|---|---|---|---|---|---|
| BERTopic | 30 | 0.4779 | -0.182 | 0.873 | 0.5627 |
| LDA (k=17) | 17 | 0.5156 | -0.2529 | 0.953 | 0.5417 |
| LDA (k=30, same N as BERTopic) | 30 | 0.431 | -0.3234 | 0.95 | 0.4862 |

BERTopic: 175 clusters merged to 30 topics (N chosen from [30] by c_v on val).
Variant: embedding input with names deleted, merge by embeddings; largest topic 24.8% of train + val rows (rule: fixed in config.json (analysis.bertopic_variant): names deleted, merge by embeddings, N = 30).
Raw outliers before outlier reduction: train 38.1%, val 48.8%, test 49.7%.

## Manual check of topic assignments

34 of 60 judged mentions (of 60 in the sheet) sit in a topic that makes sense: **56.7%**. A better topic was suggested for 15. Most suggested better topic: T19: bad experience, سيئ, سيء (5 times).

Per airline:

| brand | labelled | sensible | sensible_% |
|---|---|---|---|
| Emirates | 20 | 15 | 75 |
| Etihad | 20 | 10 | 50 |
| Qatar Airways | 20 | 9 | 45 |

Per topic:

| topic | topic_label | labelled | sensible | sensible_% |
|---|---|---|---|---|
| 0 | T0: best airline, airline world, airlines | 15 | 9 | 60 |
| 1 | T1: easy use, use convenient, using | 4 | 4 | 100 |
| 2 | T2: airline app, airlines, flights | 7 | 2 | 28.6 |
| 3 | T3: love, beautiful, اجمل | 5 | 4 | 80 |
| 4 | T4: log app, login, apps | 6 | 6 | 100 |
| 6 | T6: cry, sorry, كمستكا | 5 | 2 | 40 |
| 7 | T7: ماشاء الله, ماشاءالله, اللهم | 2 | 0 | 0 |
| 8 | T8: enjoyed, channel, airlines | 2 | 2 | 100 |
| 9 | T9: premium economy, economy premium, economy class | 1 | 1 | 100 |
| 10 | T10: flights, airlines, cancellations | 2 | 0 | 0 |
| 11 | T11: food, meals | 1 | 0 | 0 |
| 12 | T12: seat, المقعد | 3 | 1 | 33.3 |
| 13 | T13: customer service, service customer, services | 1 | 0 | 0 |
| 14 | T14: business class, class business, class experience | 2 | 2 | 100 |
| 15 | T15: sam chui, josh cahill, bloke | 1 | 0 | 0 |
| 17 | T17: ai, اسامه, logo | 2 | 0 | 0 |
| 19 | T19: bad experience, سيئ, سيء | 1 | 1 | 100 |

Suggested better topics:

| better_topic | times | topic_label |
|---|---|---|
| 19 | 5 | T19: bad experience, سيئ, سيء |
| 0 | 3 | T0: best airline, airline world, airlines |
| 4 | 3 | T4: log app, login, apps |
| 3 | 2 | T3: love, beautiful, اجمل |
| 10 | 2 | T10: flights, airlines, cancellations |

By text length (words in the mention):

| words | labelled | sensible | sensible_% |
|---|---|---|---|
| 1-5 | 11 | 8 | 72.7 |
| 6-15 | 25 | 17 | 68 |
| 16-40 | 14 | 6 | 42.9 |
| 41+ | 10 | 3 | 30 |

Raw outliers vs the rest: not available. The sheet and mentions_analysis.csv keep only the final topic, not whether a mention was a raw outlier moved into its nearest topic (49.7% of test mentions were), and recovering it would need the fitted model.


## NER against the hand-labelled test set

60 of 60 mentions hand-labelled. Exact match on (entity, type) after normalization; products are compared by their canonical name in the product list.

| Type | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| PER | 0.429 | 1.0 | 0.6 | 3 | 4 | 0 |
| ORG | 0.7 | 0.583 | 0.636 | 14 | 6 | 10 |
| LOC | 0.769 | 0.741 | 0.755 | 20 | 6 | 7 |
| PRODUCT | 0.857 | 0.6 | 0.706 | 12 | 2 | 8 |
| ALL (micro) | 0.731 | 0.662 | 0.695 | 49 | 18 | 25 |

Per airline (micro-averaged over all types):

| Airline | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Emirates | 0.654 | 0.68 | 0.667 | 17 | 9 | 8 |
| Etihad | 0.727 | 0.667 | 0.696 | 16 | 6 | 8 |
| Qatar Airways | 0.842 | 0.64 | 0.727 | 16 | 3 | 9 |

Confusion matrix of entity types (rows: true type, columns: predicted type):

| true \ predicted | PER | ORG | LOC | PRODUCT | MISSED |
|---|---|---|---|---|---|
| PER | 3 | 0 | 0 | 0 | 0 |
| ORG | 0 | 14 | 4 | 0 | 6 |
| LOC | 0 | 2 | 18 | 0 | 7 |
| PRODUCT | 0 | 0 | 0 | 12 | 8 |
| NOT AN ENTITY | 4 | 4 | 2 | 2 | 0 |

Gold labels were checked row by row against AI suggestions (`ai_suggested_entities`, not scored): the human labels differ from the suggestion in **6 of 60** labelled rows.
