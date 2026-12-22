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

Not labelled yet: fill in `topic_makes_sense` (yes/no) for the 60 rows.

## NER against the hand-labelled test set

Not labelled yet: fill in `gold_entities`.
