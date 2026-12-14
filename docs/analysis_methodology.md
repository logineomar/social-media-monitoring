# Audience and Topic Analysis: Methodology

Part 2 of the project (owner: MT). Input: the cleaned dataset from part 1
(`data/processed/mentions.jsonl`). Results: `reports/analysis/analysis_report.md`.

## 1. Models and why they were chosen

| Task | Technique | Model / library | Input column |
|---|---|---|---|
| Topic modeling | **BERTopic** (main), LDA (baseline) | `paraphrase-multilingual-MiniLM-L12-v2` embeddings, UMAP, HDBSCAN, c-TF-IDF; gensim LDA | embeddings: `text_clean`; topic words: `tokens_nostop` |
| Keyword extraction | **KeyBERT** with MMR | same multilingual sentence-transformer | `text_norm` |
| Named entities | Multilingual transformer NER + product list | `Davlan/xlm-roberta-base-ner-hrl` (PER, ORG, LOC); product aliases in `config.json` | NER: `text_clean`; products: `text_norm` |
| Audience analysis | pandas | | `channel`, `created_at`, `engagement`, `kind`, `lang` |
| Visualization | Matplotlib (PNG), BERTopic's Plotly charts (HTML) | | |

**Why BERTopic.** Most mentions are short YouTube comments (15 tokens on average). LDA
models each mention as a bag of words, and two short comments that mean the same
thing often share no words. BERTopic clusters sentence embeddings, so "the crew were
lovely" and "amazing flight attendants" can land in the same topic. The multilingual
model maps Arabic and English with the same meaning to nearby vectors, so one model
covers both languages.

**Why a single multilingual model.** One embedding model is shared by BERTopic,
KeyBERT and the KeyBERT-inspired topic labels. That keeps the results consistent and
the setup simple (one ~470 MB download).

**Why a product list next to NER.** General NER models only know people,
organizations and places; none has a "product" class. Brand monitoring needs the
brand's products (A380, Business Class, Skywards...), so they come from an alias list
in `config.json`, matched as whole words on normalized text, longest alias first
("premium economy" is not also counted as "economy"). The aliases were checked against
the real mentions: bare "صالة" was removed because it matched "صالة المغادرة"
(departure hall), and "سياحي" because it matches "tourism sector" in news.

## 2. Steps (`python analyze.py`)

1. **Audience statistics** (pandas): mentions and engagement per source, channel,
   video, language, hour, weekday and month.
2. **Embeddings** of every mention (cached in `.cache/`).
3. **BERTopic**: UMAP to 5 dimensions, HDBSCAN (minimum topic size 15), c-TF-IDF topic
   words from `tokens_nostop` minus a few filler words (`extra_topic_stopwords`).
   Outliers whose embedding is close to a topic (cosine ≥ 0.35) are moved into it.
4. **LDA baseline** for k = 5, 8, ... 20 topics.
5. **Coherence and diversity** for both models (section 3).
6. **Train/test evaluation**: both models refitted on 80% of the mentions (stratified by
   source and language) and scored on the unseen 20%.
7. **KeyBERT** keywords: 5 per mention (MMR, diversity 0.5), summed over all mentions,
   per language, per source and per topic.
8. **NER** with word-level grouping (an entity never covers part of a word), plus
   products. The brand itself and religious phrases the model tags as people
   ("God", "الله") are left out of the counts.
9. **Recommendations** generated from the statistics.
10. **Validation sheets** for the manual checks (section 3).

All random steps use seed 42, so a rerun on the same data gives the same topics.

## 3. Evaluation

| What | How | Where |
|---|---|---|
| Topic coherence | c_v (0..1) and NPMI (-1..1) of each topic's top 10 words, computed with gensim against the mentions | `metrics.json`, report §4 |
| Topic diversity | share of unique words among all topics' top 10 words | report §4 |
| Generalization | coherence on the 20% test mentions for models fitted on the other 80%; share of test mentions BERTopic cannot place | report §4 |
| Topic quality (manual) | 5 random mentions per topic; a person marks whether each fits its topic (y/n) | `validation/topic_validation_sheet.csv` → `python evaluate.py` |
| NER (manual) | 60 random mentions (stratified by source and language), entities written by a person **without seeing the model's output** | `validation/ner_validation_sheet.csv` → `python evaluate.py` |

NER is scored with entity-level precision, recall and F1 (exact match of entity
text and type, after normalization), per type and micro-averaged, plus a confusion
matrix of entity types with a MISSED column (entities the model did not find) and a
NOT AN ENTITY row (entities it invented).

**Reading the coherence numbers.** c_v and NPMI can disagree. On this data LDA scores
higher on c_v and BERTopic higher on NPMI. Coherence only measures word co-occurrence;
it does not say whether a topic is useful. Raising BERTopic's minimum topic size to 25
raised c_v, but merged the food, cabin-crew and seats topics into broad clusters, so the
smaller size (15) was kept. This is why the manual check is part of the evaluation.

## 4. Biases found in the data and how they are handled

| Problem | Evidence | Handling |
|---|---|---|
| **Upload bursts** distort timing | 595 of 1,727 comments were written in the first 48 h after their video went up, so their hours echo the creator's upload time | Hour and weekday statistics skip each video's first 48 h (`exclude_first_hours_after_upload`) |
| **Viral comments** distort engagement | One comment holds 4,472 of the likes in the "uniform" topic (median 0); one comment holds 62% of a channel's likes | Engagement is compared with `popular_%`, the share of comments with 10+ likes; `max_likes` is shown next to it |
| **Comment cap** per video | Comments were collected up to 100 per video, so busy videos all have ~100 | Comment counts per channel are described as "where talk happens", not audience size; this needs video view counts (see part 1 limitations) |
| **Few Arabic audience comments** | 38% of news is Arabic but only 10% of comments | Stated in the recommendations |
| **Comments in other languages** labelled English | One topic is mostly romanized Hindi and Spanish | Reported to part 1 (language detection) |

## 5. Outputs for the team

`data/processed/mentions_analysis.csv` has one row per mention (join on `id`):
topic, topic label, keywords and entities. MI can use it to break sentiment down by
topic, for example "negative mentions are concentrated in the topic about seats".

## 6. Changes for the three-airline data (Dec 2026)

Part 1 now delivers mentions of **three airlines** (Emirates, Qatar Airways, Etihad) from YouTube
(videos, comments, **replies**), app stores (reviews) and news. One row per mention per brand, so
`(brand, id)` is the key: 82 ids appear under two brands (e.g. a story naming two airlines).

| Change | Where | Why |
|---|---|---|
| Every audience table has a `brand` column, and every function accepts `brand=`; charts are per airline (`figures/<chart>_<brand>.png`) | `smm/analysis/audience.py`, `analyze.py` | The airlines' audiences must not be pooled |
| Audience = YouTube **comments and replies**, without **creator comments** (`is_creator`) | `audience_comments()` | Replies are audience talk (4,688 rows); a channel's own comments (chapter lists, "thanks for watching", 1,243 rows) are not |
| **Low-content** comments ("wow", "nice video", prayers; 3,514 audience rows) count as activity but are left out of topics, keywords, NER and opinion | `include_low_content=False`, `topic_input()` | Part 1's rule: they carry no opinion about the airline |
| Official channels from a fixed list (`OFFICIAL_CHANNELS`) | `audience.py` | Etihad's channel is "Etihad Airways", not the brand name |
| Peak hours stated in each airline's home time zone (Dubai and Abu Dhabi UTC+4, Doha UTC+3) | `HOME_UTC_OFFSET` | |
| **Share of voice** from `brand_metrics.csv`: views of the relevant videos in each airline's YouTube search results (`top_videos_views_relevant`) and app ratings (`ratings_count`) | `share_of_voice()` | Mention counts are capped samples (fixed numbers of videos per search and comments per video), so they cannot compare reach |
| One shared topic model for the three airlines, `brand` kept as a column | `analyze.py` | Topics can be compared per airline |
| Topic stopwords include every airline's name (English and Arabic) | `topic_stopwords()` | So topics group by theme (crew, seats), not by which airline is named |
| NER counts drop each row's **own** airline only; rival airlines stay | `ner.drop_own_brand()` | "Qatar Airways" in an Emirates comment is a competitor mention |
| `python analyze.py --audience-only` | `analyze.py` | The audience part alone, in seconds, without model downloads |

**Share of voice details.** For each metric the latest date on which all three airlines have a value
is used. The collector can run several times a day and adds a row per run, so on that date only the
latest run per (brand, source, search term / country) is kept before summing; shares sum to 1 per
metric. On 13 Dec 2026: YouTube views Qatar Airways 47.5%, Emirates 46.1%, Etihad 6.4%; app ratings
Qatar Airways 36.7%, Emirates 34.6%, Etihad 28.7%.

**Not changed yet:** the train/test evaluation of the topic models still uses a random split. It
should use Part 1's `split` column, which keeps all comments of one video in the same split; this
belongs to the topic-model step.
