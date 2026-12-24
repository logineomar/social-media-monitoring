# Audience and Topic Analysis: Methodology

Part 2 of the project (owner: MT). Input: the cleaned dataset from part 1
(`data/processed/mentions.jsonl`). Results: `reports/analysis/analysis_report.md`.

**Data freeze:** all results use the data frozen at **27,489 rows, collected up to 13 Dec 2026**
(git tag `data-freeze-2026-12-13`, commit `2795218`); main's later daily data is not used.
This branch now carries main's newer data (`data/processed/`, 32,398 mentions after the merge);
to reproduce the analysis, check out the tag: `git checkout data-freeze-2026-12-13`.

## 1. Models and why they were chosen

| Task | Technique | Model / library | Input column |
|---|---|---|---|
| Topic modeling | **BERTopic** (main), LDA (baseline) | `paraphrase-multilingual-MiniLM-L12-v2` embeddings, UMAP, HDBSCAN, c-TF-IDF; gensim LDA | embeddings: `text_clean`; topic words: `tokens_nostop` |
| Keyword extraction | **KeyBERT** with MMR | same multilingual sentence-transformer | candidates: `pos_noun_phrases` + `pos_nouns` (English), else words and word pairs of `tokens_nostop`; document embeddings: `text_clean` |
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
airlines' products and programmes (A380, Business Class, Skywards for Emirates; Qsuite,
Privilege Club, Avios for Qatar Airways; Etihad Guest, The Residence, The Apartment, Business
Studio for Etihad), so they come from an alias list
in `config.json`, matched as whole words on normalized text, longest alias first
("premium economy" is not also counted as "economy"). The aliases were checked against
the real mentions: bare "صالة" was removed because it matched "صالة المغادرة"
(departure hall), and "سياحي" because it matches "tourism sector" in news. Bare "residence"
and "apartment" are not aliases (too common); generic "inflight entertainment" is its own
product, not Emirates' ICE. Avios is also British Airways' currency; it is counted as "Avios".

## 2. Steps (`python analyze.py`)

1. **Audience statistics** (pandas): mentions and engagement per source, channel,
   video, language, hour, weekday and month.
2. **Embeddings**, one per document (an id filed under two airlines is one document), of two
   inputs: the text with airline names and hub cities replaced by "the airline" / "the city",
   and the text with them deleted (sections 9 and 10). On the GPU when there is one, each
   cached in `reports/analysis/embeddings_<input>.npy` and reused while the model and every
   text are unchanged (`embeddings_<input>_key.json`).
3. **BERTopic**, fitted on Part 1's **train** split only: UMAP to 5 dimensions, HDBSCAN
   (minimum topic size 15), c-TF-IDF topic words from `tokens_nostop` minus a few filler
   words (`extra_topic_stopwords`) and every word that stands for an airline: names,
   misspellings, IATA codes and hub cities (`name_words`, section 9). The clusters are then **merged to N topics**
   (agglomerative clustering of the topic embeddings or of the topic words). Input, merge and
   N ∈ {30, 40, 50} were compared in a grid with a rule fixed in advance (section 10); no variant
   met it, and the final model is fixed in the config: names deleted, merge by embeddings, N = 30,
   the best on **val** (section 11). Outliers whose embedding is close to a topic
   (cosine ≥ 0.35) are moved into it. Val and test mentions are then assigned to the
   merged topics with the same outlier step.
4. **Topic share per airline**: % of each airline's mentions in each topic, the most
   distinctive topics per airline (without single-video and junk topics), a one-slide
   heatmap of the topics where the airlines differ most (section 9), and flags for topics
   that are mostly Arabic or mostly one video's comments (section 7).
5. **LDA baseline**, fitted on the same train tokens for k = 5, 8, ... 20; k is chosen by
   c_v on the **val** split. LDA is also fitted with BERTopic's N, so the two models are
   compared at the same number of topics too.
6. **Coherence and diversity** of both models on the **test** split (section 3).
7. **KeyBERT** keywords: 5 per mention (MMR, diversity 0.5), summed over all mentions,
   per airline, per language, per source and per topic.
8. **NER** (on the GPU when there is one) with word-level grouping (an entity never covers
   part of a word), plus products. Each mention's own airline name (but not its products,
   e.g. "Etihad Guest") and religious phrases the model tags as people ("God", "الله") are
   left out of the counts. The airline codes and common misspellings count as the own name
   (`analysis.own_airline_names`: EK for Emirates, QR for Qatar Airways, EY, "Ethihad" and
   "Ethiad" for Etihad), so "EK" is dropped from Emirates' organisations but kept as a
   competitor in the other two. Known mistypes are corrected first (`analysis.entity_type_fixes`):
   "ICE", Emirates' entertainment system, and "Avios", the Qatar Airways/British Airways points
   currency, are sometimes tagged ORG by the model and are counted as products ("ICE
   entertainment", "Avios"). These fixes touch only the counts;
   `ner_predictions.csv` stays as the model gave it, and `python analyze.py --entity-tables-only`
   redoes the entity tables, charts, `metrics.json["ner"]` and report section 6 from it without
   running NER again. Top entities per airline (`tables/top_entities_by_brand.csv`,
   `figures/top_entities_<airline>.png`) and for all airlines together.
9. **Recommendations** generated from the statistics.
10. **Validation sheets** for the manual checks (section 3).

All random steps use seed 42. `python analyze.py --repro-check` fits BERTopic a second time
on the same train documents and reports the share of identical assignments and the
adjusted Rand index (1.0 = the same partition, even if the topic numbers differ).

## 3. Evaluation

| What | How | Where |
|---|---|---|
| Topic coherence | c_v (0..1) and NPMI (-1..1) of each topic's top 10 words, computed with gensim against the **test** mentions (neither model was fitted on them); train values shown for comparison | `metrics.json`, `tables/model_comparison.csv`, report §4 |
| Topic diversity | share of unique words among all topics' top 10 words | report §4 |
| Outliers | share of mentions BERTopic cannot place, per split: **raw** (HDBSCAN / `transform` before outlier reduction) and after outlier reduction | `metrics.json` (`raw_outliers_%_by_split`, `outliers_by_split`), report §4 |
| Number of topics | c_v, NPMI and diversity on **val** for N = 30 / 40 / 50; the best c_v is kept | `tables/bertopic_nr_topics_sweep.csv`, report §4 |
| Reproducibility | second fit with the same seed (`--repro-check`): identical assignments and adjusted Rand index | `metrics.json`, report §4 |
| Topic quality (manual) | 20 **test** mentions per airline, spread over the airline's topics in proportion to their size; a person writes yes/no in `topic_makes_sense`, optionally a `better_topic` | `validation/topic_validation_sheet.csv` → `python evaluate.py` |
| NER (manual) | 20 **test** mentions per airline (stratified by source and language within the airline, keyed by `(brand, id)`), entities suggested by an AI from the text alone (never from the model's output), then checked and corrected row by row by a person; only the person's `gold_entities` are scored; matched to the predictions on `(brand, id)` (section 13) | `validation/ner_validation_sheet.csv` → `python evaluate.py` |

NER is scored with entity-level precision, recall and F1 (exact match of entity
text and type, after normalization), per type and micro-averaged, plus a confusion
matrix of entity types with a MISSED column (entities the model did not find) and a
NOT AN ENTITY row (entities it invented).

**Reading the coherence numbers.** c_v and NPMI can disagree. In the earlier run (models
fitted on all mentions, before Part 1's split was used) LDA scored higher on c_v and BERTopic higher on NPMI. Coherence only measures word co-occurrence;
it does not say whether a topic is useful. Raising BERTopic's minimum topic size to 25
raised c_v, but merged the food, cabin-crew and seats topics into broad clusters, so the
smaller size (15) was kept. This is why the manual check is part of the evaluation.

## 4. Biases found in the data and how they are handled

Numbers recomputed from the final run's tables (Dec 2026; data frozen at 13 Dec 2026).

| Problem | Evidence | Handling |
|---|---|---|
| **Upload bursts** distort timing | 6,226 of 18,348 audience comments and replies (33.9%) were written in the first 48 h after their video went up (Emirates 2,353, Etihad 2,178, Qatar Airways 1,695: `brand_overview.csv` audience minus `comments_by_hour_utc.csv`, which skips that window), so their hours echo the creator's upload time | Hour and weekday statistics skip each video's first 48 h (`exclude_first_hours_after_upload`) |
| **Viral comments** distort engagement | One comment holds 33,277 of the about 69,200 likes in Qatar Airways' T0 (48%; median 0, `engagement_by_topic.csv`); one comment holds 46% of the 71,587 audience likes under Adam W's video (`top_videos.csv`) | Engagement is compared with `popular_%`, the share of comments with 10+ likes; `max_likes` is shown next to it |
| **Comment cap** per video | Top-level comments were collected up to 300 per video (`config.json` → `youtube.max_comments_per_video`), replies on top; 19 of the 30 videos with the most audience talk have 290 or more audience comments (`top_videos.csv`), so the busiest comment sections look alike in size | Comment counts per channel are described as "where talk happens", not audience size; this needs video view counts (see part 1 limitations) |
| **Few Arabic audience comments** | 28.2% of news is Arabic but only 17.7% of comments, 14.2% of replies and 5.6% of app reviews (`by_language.csv`); per airline 11.8–21.9% of audience comments (`brand_overview.csv`) | Stated in the recommendations |
| **Comments in other languages** labelled English | The language column has only `en`, `ar` and `mixed`, so every other language counts as `en`: 6 of the 120 hand-checked test mentions are Spanish, Portuguese, Romanian or Filipino labelled `en` (both validation sheets), and 3 of them are among the 26 topic assignments judged wrong | Reported to part 1 (language detection) |

## 5. Outputs for the team

`data/processed/mentions_analysis.csv` has one row per mention (join on `brand` + `id`):
split, topic, topic label, keywords and entities (entities only when NER was run). MI can use it to break sentiment down by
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

## 7. Topic model on Part 1's train / val / test split (Dec 2026)

The earlier version fitted the topic models on all mentions and evaluated them on a random 80/20
split. Comments of one video then sat on both sides, so test coherence was flattered by
conversations the model had already seen. The topic step now uses Part 1's `split` column, which
keeps a video with all its comments (or a story, or an app review) in one split.

| Change | Where | Why |
|---|---|---|
| BERTopic and LDA are fitted on `split == "train"`; val and test mentions are assigned to the fitted topics | `fit_on_train()`, `assign_topics()` | Test scores are on conversations the models have not seen |
| LDA's k is chosen by c_v on **val**; both models are scored on **test** | `select_lda()`, `score_topics()` | Choosing k on test would leak |
| Val and test scores leave out texts already seen in an earlier split (`text_in_earlier_split`) | `reference_mask()` | Copied comments would count as unseen |
| An id filed under two airlines is one document: embedded, fitted and scored once, its topic copied to both `(brand, id)` rows | `unique_docs()` | Otherwise it would count twice in fitting and scoring |
| Topic share per airline (`topic_share_by_brand.csv`, heatmap), most distinctive topics (lift = the airline's share / mean share of the other two, floored at 0.1%, topics with 20+ of its rows) | `topic_share()`, `distinctive_topics()` | Compare what each airline's audience talks about |
| Topics that are 80%+ Arabic or 40%+ from one video (50% before section 10) are listed for a careful read | `topic_flags()` | A language cluster or one comment section is not a theme |
| Sanity check: is there a topic about Etihad and Manchester City / the Premier League? Reported, not forced | `topics_matching()`, `sanity_check_topic_words` | A known sponsorship the topics should find if they work |
| KeyBERT candidates are Part 1's noun phrases and nouns (English) or words and word pairs (Arabic), with every airline name cut out ("emirates economy class" → "economy class"); flight / airline words are not candidates (`keyword_extra_stopwords`) | `build_candidates()` | Keywords should name things, not airlines, verbs or adjectives |
| Manual check: 20 **test** mentions per airline, keyed by `(brand, id)` | `topic_sheet()` | Judged on mentions the model was not fitted on |
| Product list covers all three airlines; NER counts per airline (`top_entities_by_brand()`, one chart per airline); the own-airline filter keeps products | `config.json` `analysis.products`, `ner.py` | "Etihad Guest" starts with the airline's name but is a programme, not a self-mention |
| NER validation sheet: 20 **test** mentions per airline, stratified by source and language, keyed by `(brand, id)`; an old-format sheet is replaced | `ner_sheet()` | Same base as the topic check; scored on mentions the models were not fitted on |
| Engagement by content type per airline, in two scopes: audience comments vs replies (`engagement_by(df, "kind")`), and every kind of mention (videos, comments, replies, reviews, news) with its unit | `engagement_by_content_type()`, `tables/engagement_by_content_type.csv` | Units differ (likes, "helpful" votes, none for news): compare a kind across airlines, not kinds with each other |

**Where it runs.** The full analysis needs a GPU for the embeddings and NER, so it runs on Kaggle with
`kaggle/run_analysis.ipynb` (`python analyze.py --repro-check`, NER included). Locally only the
unit tests run (`pytest tests/test_analysis.py`), on small synthetic tables.

## 8. Number of topics, NER text and Arabic labels (after the first Kaggle run, Dec 2026)

The first full run (commit `dc49a4a`) gave **170 BERTopic topics** (test c_v 0.413, NPMI −0.258,
diversity 0.724; LDA k = 8: test c_v 0.513; reproducibility 100%). What it showed:

| Finding (170-topic run) | Evidence | Change |
|---|---|---|
| Too many topics to present, validate or show per airline. Sizes are flat, not a long tail of tiny topics: smallest 21 rows, median 100; the 30 largest cover only 42% of rows | `tables/topics.csv` | Clusters are merged to N topics, N ∈ {30, 40, 50} chosen by c_v on **val** (`fit_on_train`, `nr_topics_options`); merging is deterministic, and `--repro-check` refits with the same N |
| A few word-level near-duplicates (10 pairs share ≥30% of their top words, e.g. "best airline" ×2, "login" ×2, "merry christmas" ×2); most topics are sub-themes of a few themes (apps, "best airline", blessings) | top-word overlap | Merging joins them |
| **Raw outliers are high**: 37% of train, 47–49% of val/test before outlier reduction; 1.0–1.5% after it (cosine ≥ 0.35 places nearly all of them) | `metrics.json` | Both numbers reported per split; the threshold stays 0.35 for now, so only one thing changes per run |
| 4 topics are ≥80% Arabic (mostly prayers and condolences); 9 are ≥50% one video's comments, including the largest (Premier League: 83% from one Etihad video) | `tables/topic_flags.csv` | Flagged in the report; read with care |
| `news_%` in the topic table counted every non-YouTube row, so app-review topics looked like news | `topic_table()` | Split into `reviews_%` (app reviews) and `news_%` (articles) |
| NER lost every space inside an entity ("QatarAirways", "طيرانالإمارات"): transformers 5.x returns `word` without spaces. Own-airline names then slipped past the filter | `ner_predictions.csv`: 0 of 14,042 entities had a space | Entity text is cut from the input by the pipeline's character offsets (`entity_text`); predictions carry `ner_format` = 2 and older ones are not reused |
| "الله" drawn as a box in chart labels on Kaggle: the reshaper's ligature U+FDF2 is missing from DejaVu Sans | `topic_share_heatmap.png` | Ligatures off in `_shape_arabic`; charts use only installed fonts (Segoe UI + Tahoma on Windows, DejaVu Sans on Kaggle), so no "font not found" lines |
| An unfilled topic sheet from the 170-topic run would have been kept | `analyze.py` | A validation sheet is redrawn while nothing is filled in (`needs_new_sheet`); a sheet someone started is never replaced |

## 9. Airline proxies, junk topics and the slide heatmap (after the N = 50 run, Dec 2026)

The N = 50 run (commit `bb11a20`; N = 50 won on val c_v by 0.0002 over N = 30) worked as
intended, but some of its topics were about *which* airline is named rather than *what* is said:

| Finding (N = 50 run) | Evidence | Change |
|---|---|---|
| The largest topic (18% of rows, 26% of Qatar Airways' and 21% of Emirates' mentions) was labelled "dubai, abu dhabi, doha": the hub cities stand for the airlines, so they act as brand names | `tables/topics.csv`, T0 | Hub cities and airport codes are topic stopwords (`airline_proxies.place`): dubai, abu dhabi, doha, dxb, auh, doh, دبي, ابوظبي / ظبي, الدوحة (and the forms found with a prefix, e.g. لدبي), and قطر / بقطر (the country, more often than the airline in Arabic). "ابو" alone is kept (`mask_only`): it is also part of Arabic names |
| Two Etihad-only topics were name artifacts: "flight abu" (lift 66.5, from "Abu Dhabi" in news) and "ethihad" (a misspelling) | `tables/distinctive_topics.csv` | Misspellings, other spellings and codes found in the topic input are topic stopwords (`airline_proxies.airline`; counts in the topic input in brackets): emirate (31), emrites, emirtes, emerites, emerates, emirets, emarites, emriates; ethihad (38), ethiad (35), eithad (21), ethaid, itihad, eitihad; qatari (14), qater (12), quatar (12), katar, qutar, qtar; airway (17); the IATA codes ek (102), qr (106), ey (43); Arabic الاماراتيه (21), الاماراتي, اماراتي, القطري, قطري, قطريه and forms with و / ب / ل / عال. Possessives and plurals of every English name are added automatically ("etihad's" 46, "qatar's" 29, "etihads", "qatars"). "emarates" and "etihaad" do not occur. Joined spellings ("etihadairways", "qatarairways", "emiratesairline") were added after checking the masked texts. "emirati" (5, a nationality) and "flydubai" (another airline) are kept |
| The "distinctive topics" table was led by artifacts and by single-video or junk topics (Emirates: Christmas from one video, "ai, irl", "cute") | `tables/distinctive_topics.csv` | Single-video topics (≥ 50% from one video) and the junk topics below are left out of the distinctive table and the slide heatmap; they stay in `topics.csv`, the full heatmap and the validation sheet. List and reasons: `tables/topics_left_out.csv` |
| The full heatmap (50 topics) is too tall for a slide | `topic_share_heatmap.png` | A slide heatmap of at most 15 topics, chosen by a rule (below) |

The lists are in one place, `airline_proxies` in `config.json`, read by `smm/analysis/names.py`,
together with each airline's name and brand stopwords. They are used in two ways:

* **Topic words, labels, LDA, coherence and keyword candidates** drop the words (`name_words`;
  "dubai airport" → "airport").
* **Embeddings** are computed on the text with each name replaced by a neutral placeholder
  (`mask_texts`), not deleted, so the sentence stays natural: "Flew Qatar Airways to Doha" →
  "Flew the airline to the city", "الخطوط الجوية القطرية" → "شركة الطيران", "الدوحة" → "المدينة".
  Words around a name that belong to it (`glue`: "Airways", "طيران", "للطيران") go into the same
  placeholder, but are left alone without a name ("British Airways"). After "my", "the" and similar
  words the placeholder is "airline" ("my Emirates app" → "my airline app"); possessives stay
  ("Etihad's" → "the airline's"). Phrases that contain a name but mean something else are kept
  (`keep`: "QR code", "United Arab Emirates"). On the frozen data 27% of the documents change;
  `tables/embedding_mask_examples.csv` lists 200 of them next to the original.
  The masked text changes the embedding cache key, so the embeddings are recomputed.

Why the embeddings: HDBSCAN, the merge into N topics (topic vector = mean document embedding)
and the outlier step all work on the embeddings only (BERTopic 0.17). Stopwords alone would
have changed the labels but kept the clusters, so the hub-city topic would have stayed.

**Only the model input is masked.** `mentions_analysis.csv`, the validation sheets, the topic
tables and the HTML charts show the original text. NER is unchanged.

Limits: a word cannot tell the airline from the country ("Qatar", "الإمارات" also mean the countries,
"الاتحاد" also means "the union"); in English they are masked as the airline. flydubai (another airline)
and "Emirati" (a nationality) are not masked.

**Val / test outliers use the same topic vectors as train.** Train outliers are moved to the topic
with the closest mean document embedding. BERTopic keeps those vectors after `update_topics` only
while the set of topic ids is unchanged; otherwise (e.g. no outlier left) it rebuilds them from the
embedded topic words. `_finish` now keeps the document-based vectors (`document_topic_vectors`),
so val / test outliers are always placed like train ones. In the runs so far some train outliers
remained, so this was already the case; the change makes it explicit.

**Junk topics left out of the distinctive table** (`distinctive_exclude` in `config.json`).
An entry matches a topic when all of its `words` (and one of its `any`, if given) are among the
topic's top c-TF-IDF / KeyBERT words; an entry with a space ("best best") must be one of the
topic's top phrases. Words are used, not topic ids, because the ids change with every fit; the matches are listed
in `tables/topics_left_out.csv` and `metrics.json` (`left_out_of_distinctive`) so they can be checked
after each run.

| Words | Why it is left out |
|---|---|
| never, gonna | song lyrics ("never gonna give you up") quoted in comments, not a theme |
| hehehe | laughter and remarks on the filming / thumbnail, not about the airline |
| ai + (cgi or irl) | "is this AI / CGI or real" remarks on the video, not about the airline |
| cute, adorable | reactions to a child in a video, not about the airline |
| crying, tears | emotional reactions to a video, not about the airline (added in section 10) |
| wife, married | remarks about a wife or a girl in a video ("lucky girl", "cute", names), not about the airline; in the final model this topic (T20) was Emirates' second "distinctive" topic only because of one kind of video (added in section 11) |
| music + (zimmer or concert) | music and boarding music (Hans Zimmer). In the final model (T21) 31% of it comes from one video, so its large lift for Qatar Airways (5.5) mostly reflects one comment section. **Caveat:** Qatar Airways' boarding music is itself a real theme, so the topic stays in `topics.csv` and the full heatmap; it is only kept out of the distinctive table and the slide (added in section 11) |
| "best best" or "simply best" | praise with no subject, not a theme |

**Slide heatmap** (`figures/topic_share_heatmap_presentation.png`, `tables/presentation_topics.csv`,
`presentation_topics` in `config.json`): topics with at least 100 rows, not left out above, under
80% Arabic, ranked by the relative spread between the airlines, (max share − min share) / mean
share, and the 15 highest kept. A spread in percentage points would mostly pick the largest topics.
The numbers in the cells are the shares; the colour of each row is relative to the row's highest
share, so the leading airline of every topic stands out even next to a large topic.

## 10. The catch-all topic and the variant grid (after the masked-embedding run, Dec 2026)

The run on commit `515bd04` (names replaced by placeholders, merge by embeddings, N = 30 chosen on val)
removed the airline and hub-city topics, but created a larger catch-all:

| Finding (515bd04 run) | Evidence | Change |
|---|---|---|
| **T0 "best airlines, flights" held 31.9% of rows** (the hub-city topic before held 18%), spread evenly over the airlines | `tables/topics.csv` | The variant grid below |
| The placeholder itself became the signal: 61% of T0's rows contained a placeholder against 11% in the other topics; 72% of all masked documents were in T0. Every "the airline …" sentence looks alike to the embedding model, and the merge by topic embeddings joins those clusters | masked text vs topic | Try deleting the names instead, and merging by topic words |
| A smaller "the city" cluster: 45% of T14 "hong kong, city" had the city placeholder (6% overall) | same | same |
| The AI / CGI junk topic was not left out: its entry needed "irl", which was no longer among its top words | `tables/topics_left_out.csv` | Entry is now "ai" + one of "cgi", "irl" |
| A "crying, tears" junk topic | `tables/topics.csv` | Added to `distinctive_exclude` (reason: emotional reactions to a video, not about the airline) |
| Topics 37–46% from one video (music, headphones, virtual windows, USB ports) were not flagged | `top_video_%` | Single-video cut-off lowered from 50% to **40%** (`single_video_min`) |
| "efihad" (misspelling) and "Etihad Airways'" (possessive) were not masked | `tables/embedding_mask_examples.csv` | "efihad" added; glue words are also matched with "'s" / "'" |

**The variant grid.** Every combination is fitted on train with the same seeds:

* embedding input: (a) names replaced by placeholders, (b) names deleted (the same lists and glue
  words; "Flew Qatar Airways to Doha" → "Flew to"). Each input has its own embedding cache, keyed
  on the model, the input name and every text;
* merge into N topics: (i) by topic embeddings (mean document embedding per cluster), (ii) by
  topic words (c-TF-IDF vectors, `reduce_topics(..., use_ctfidf=True)`). In both cases the
  outlier step uses the document-based topic vectors;
* N ∈ {30, 40, 50}.

That is 2 × 2 × 3 = 12 rows. HDBSCAN runs once per input; merges and N run on copies of that
clustering. The topic words (and so LDA and coherence) are the same for every input, since only
the embeddings differ: LDA therefore already uses the chosen variant's input and is unchanged.

**Selection rule, fixed before the run** (`topics._variant_key`): among the combinations whose
largest topic (outliers not counted as a topic, after the outlier step) holds **≤ 15% of the train
+ val rows** (a document filed under two airlines counts twice, like in `topics.csv`), take the one with the
**highest val c_v**. Ties: the smaller N, then the grid order (placeholder before deleted,
embeddings before c-TF-IDF). If none qualifies, take the one with the smallest largest topic, and
the log, report, metrics (`variant.fallback`) and notebook say so. Test rows are not used for the
choice; train + val is where N was already chosen. The full grid (variant, N, val c_v, val NPMI,
diversity, largest-topic %, qualifies, chosen) is in `tables/bertopic_variant_sweep.csv` and
`metrics.json` (`bertopic.variant_sweep`). The chosen variant then goes through val / test assignment,
test coherence, the repro check (refit with the same input, merge and N), topic share, the distinctive
table, the slide heatmap and the validation sheets as before.

## 11. The final topic model: fixed after the grid run (Dec 2026)

The grid run (commit `96462db`) fitted all 12 variants of section 10. Its full grid is kept in
`tables/bertopic_variant_sweep_96462db.csv` (variant, N, val c_v, val NPMI, diversity, largest-topic %).

* **The size limit was set in advance and no variant met it.** The rule asked for a largest topic of at
  most 15% of the train + val rows; the smallest largest topic in the grid was 15.8%.
* **The fallback picked the least coherent variant.** "If none qualifies, take the smallest largest
  topic" chose names as placeholders + merge by topic words (c-TF-IDF), N = 50: the worst val coherence
  in the grid (c_v 0.393, NPMI −0.275). A fallback that trades all coherence for 0.8 points of topic
  size is not a sensible model choice, so it was not used.
* **The model chosen instead: names deleted + merge by topic embeddings, N = 30**, which has the
  **best val c_v and the best val NPMI** in the grid (c_v 0.466, NPMI −0.176); its largest topic holds
  24.8% of the train + val rows. This was decided on val only; **test was never used** for any choice,
  so the test coherence of the final model is still a held-out number.
* This departs from the rule written before the run, and is reported as such: the rule, the grid and
  the reason are all here, and the variant is fixed in `config.json` (`analysis.bertopic_variant`,
  with `chosen_from` pointing to the grid). Without that entry `analyze.py` fits the grid again.
* **A large generic-praise topic ("best", "best airline") seems to be a real feature of the data.**
  No variant brought the largest topic under 15.8%, whatever the embedding input or merge: many
  mentions say little more than that an airline is the best or good, and such mentions group
  together even with the names deleted. It is reported as one topic and read with that in mind; it
  is not left out, because it is a real share of what people say.

With the variant fixed, `analyze.py` computes only the "deleted" embeddings (same cache logic,
`embeddings_deleted.npy`), fits only that variant (`tables/bertopic_variant_fixed.csv` has its
val scores and largest-topic %), and the rest runs as before: val / test assignment, test coherence,
the repro check (refit with the same input, merge and N), topic share, the distinctive table, the
slide heatmap and the validation sheets.

**After the final run: two more topics left out, without refitting.** Reading the final topics showed
two topics that should not lead the distinctive table or the slide: T20 "wife, married, name" (junk)
and T21 "music, song, concert" (31% from one video; see the caveat in the junk table, section 9).
Both were added to `distinctive_exclude`, and `python analyze.py --topic-tables-only` redid only the
left-out table, the distinctive table, `presentation_topics.csv` and the slide heatmap from the
run's `topics.csv` and `topic_share_by_brand.csv` (pandas, no model; the same code as a full run, which
would give the same result). The topics, their assignments and all scores are unchanged. Long labels
in the heatmaps now wrap onto two lines instead of being cut off.

## 12. Audience insights (`reports/analysis/audience_insights.md`, Dec 2026)

A written synthesis of the audience results for the report and slides: influencers, engagement by
content type, activity times, personas and recommendations per airline and per platform. No model
is run for it. Every claim cites a committed table; the two numbers it needs that no table had are
written by `python analyze.py --insights-tables` (pandas only, from
`data/processed/mentions_analysis.csv`; a full run writes them too) with the code in
`smm/analysis/insights.py`:

- `tables/insights_personas.csv`: per airline and persona, the number of audience rows (YouTube
  comments and replies plus app reviews in the topic input; no news, no video descriptions), the
  share of the airline's audience rows, the platform and Arabic mix, and the top topics and
  channels. Each persona is a filter on platform, topic and language, set in `config.json` ->
  `analysis.personas` (topic ids of the final run): cabin and creator watchers (YouTube + topics
  T8, T9, T11, T12, T14, T15, T16, T18, T25), app users (Google Play + App Store), the
  Arabic-speaking audience, and sports fans (T5, T23). Personas may overlap; a "none of the above"
  row shows what they leave out.
- `tables/insights_store_timing.csv`: the peak 3-hour window and the busiest and quietest weekday
  of app reviews in each airline's home time zone, with each store's country mix. YouTube timing
  stays in `brand_overview.csv`: `mentions_analysis.csv` has no video id, so the 48 h upload skip
  could not be applied there. News is left out, because feed timestamps sit on a default hour.

Main results:

- App users are the largest persona: 27.5% (Emirates), 31.1% (Qatar Airways) and 34.3% (Etihad) of
  audience rows. Their topics differ: mostly praise for Emirates (ease of use 38.6%), mostly login
  and app problems for Etihad (39.9% + 28.3%).
- Cabin and creator watchers on YouTube are a stable 16–18% for all three airlines.
- The Arabic-speaking audience is 8–15% of audience rows (12–22% of all audience comments) and
  writes mostly blessings and reactions.
- The "sports fans" persona fails the test. Etihad's 8.7% comes almost entirely from one Sky
  Sports News video, so it is reported as an event spike, not a segment.

Limits: comment counts are capped samples; the persona rules are chosen by hand and overlap; there
is no sentiment score in Part 2; App Store samples are small and mostly US and UK.

## 13. Manual evaluation results (Dec 2026)

`python evaluate.py` scores the two sheets and writes `reports/analysis/evaluation.md`. It also
rewrites section 7 ("Evaluation") of `analysis_report.md` with the same text, so the report
always shows the latest scores.

### Topic assignments (`validation/topic_validation_sheet.csv`)

60 **test** mentions (20 per airline), judged by one annotator (MT): does the mention belong to
its assigned topic?

- **34 of 60 make sense: 56.7%** (95% interval roughly 44–68%; the sample is small).
- Per airline: Emirates 75% (15/20), Etihad 50% (10/20), Qatar Airways 45% (9/20). With 20
  rows each, these differences are indicative only.
- A better topic was suggested for 15 of the 26 "no" rows. The most suggested is **T19 "bad
  experience" (5 times)**: complaints, four of them about Etihad, that were placed in the general
  airline topic (T0), the app topic (T2) or food (T11). T0 and T4 (login) were suggested 3 times
  each, T3 (love) and T10 (flights, cancellations) twice. For the other 11 "no" rows no existing
  topic fits (e.g. greetings in Portuguese, off-topic jokes).

| topic | judged | sensible | % |
|---|---|---|---|
| T0: best airline, airline world | 15 | 9 | 60 |
| T1: easy use, use convenient | 4 | 4 | 100 |
| T2: airline app, airlines, flights | 7 | 2 | 29 |
| T3: love, beautiful, اجمل | 5 | 4 | 80 |
| T4: log app, login, apps | 6 | 6 | 100 |
| T6: cry, sorry, كمستكا | 5 | 2 | 40 |
| T7: ماشاء الله, اللهم | 2 | 0 | 0 |
| T8: enjoyed, channel | 2 | 2 | 100 |
| T9: premium economy | 1 | 1 | 100 |
| T10: flights, airlines, cancellations | 2 | 0 | 0 |
| T11: food, meals | 1 | 0 | 0 |
| T12: seat, المقعد | 3 | 1 | 33 |
| T13: customer service | 1 | 0 | 0 |
| T14: business class | 2 | 2 | 100 |
| T15: sam chui, josh cahill | 1 | 0 | 0 |
| T17: ai, logo | 2 | 0 | 0 |
| T19: bad experience | 1 | 1 | 100 |

**Interpretation.**
- **Clear themes are near-perfect**: login 6/6, easy to use 4/4, love 4/5, business class 2/2.
  These are the topics with a distinctive vocabulary.
- **Broad topics are weaker**: T0 general airline talk 9/15, T2 app/booking 2/7 and T6
  reactions 2/5. Together that is 13/27 (48%), against 21/33 (64%) for the other topics.
- **Long mentions are weaker, not short ones.** By length, mentions of 1–5 words make sense 73%
  of the time (8/11) and 6–15 words 68% (17/25), but 16–40 words only 43% (6/14) and 41+ words
  30% (3/10) (`evaluation.md`). A long review or comment covers several themes (check-in, food,
  crew, refund), and one topic per mention can match only one of them. The short mentions that
  failed are incoherent, off-topic or in a language the topics do not cover.
- **About half of the test mentions were raw outliers.** Before outlier reduction, 49.7% of test
  mentions had no topic (`metrics.json`, `raw_outliers_%_by_split`). They were moved into their
  nearest topic when cosine ≥ 0.35, leaving 4.8% as outliers. These forced assignments are a
  likely cause of many "no" judgments.
- **Raw outliers vs the rest: not available.** Neither the sheet nor `mentions_analysis.csv`
  records whether a mention was a raw outlier; only the final topic is saved. Recovering the
  flag would need the fitted model, which is not kept. A future run should save the raw topic
  per row, to report accuracy for the two groups separately.

**Limits**: one annotator, so no inter-annotator agreement; 60 rows; the topics are judged
against their labels and top words, which are themselves a summary.

### NER (`validation/ner_validation_sheet.csv`)

**Results (60 test mentions, 20 per airline; exact match on entity and type).**

| | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| **All (micro)** | **0.731** | **0.662** | **0.695** | 49 | 18 | 25 |
| PER | 0.429 | 1.0 | 0.6 | 3 | 4 | 0 |
| ORG | 0.7 | 0.583 | 0.636 | 14 | 6 | 10 |
| LOC | 0.769 | 0.741 | 0.755 | 20 | 6 | 7 |
| PRODUCT | 0.857 | 0.6 | 0.706 | 12 | 2 | 8 |
| Emirates | 0.654 | 0.68 | 0.667 | 17 | 9 | 8 |
| Etihad | 0.727 | 0.667 | 0.696 | 16 | 6 | 8 |
| Qatar Airways | 0.842 | 0.64 | 0.727 | 16 | 3 | 9 |

The human changed the AI suggestion in **6 of 60 rows** (54 kept as suggested). Main errors
(confusion matrix in `evaluation.md`):
- **Airline names tagged as places.** "Qatar" and "Emirates" were tagged as places when the
  airline was meant (4 ORG → LOC).
- **Lower-case names and airport codes missed**: cuba, dxb, auh, doh, mexico city.
- **Products outside the product list missed**: iPhone, iPad, Face ID, 747-400, 757, "tourist
  class". Products on the list are found with precision 0.86.
- **Invented people.** Arabic words were taken for names ("مين جاي", "مشان"), and so were "God"
  and a typo ("Trynig"): 4 false PER, so PER precision is only 0.43 on 7 predictions.
- **Small sample.** Per-airline differences rest on about 25 entities each, so they are
  indicative only.

The gold labels were made in two steps:

1. **AI suggestions.** The column `ai_suggested_entities` holds entities suggested by an AI
   assistant from each mention's text alone, without looking at the model's predictions
   (`ner_predictions.csv`). The format is `Dubai | LOC ; Sam Chui | PER ; Qsuite | PRODUCT`,
   with `-` for none, and the conventions are:
   - **PER**: a named person, but not God / Allah.
   - **ORG**: airlines, including the mention's own airline, plus companies, alliances and
     YouTube channels.
   - **LOC**: countries, cities and airports, including codes such as JFK or DXB.
   - **PRODUCT**: aircraft models, cabin classes, suites, loyalty programmes and points,
     lounges, Wi-Fi and devices (the product list in `config.json` plus named products).
2. **Human check.** A person (MT) checks every row and writes the corrected entities into
   `gold_entities`. Only `gold_entities` is scored; the AI column is ignored for scoring.
   `evaluate.py` reports in how many labelled rows the human labels differ from the suggestion.

How the scoring works:
- **Products are compared by canonical name.** The product matcher names products by the
  product list in `config.json` (the text "A380" becomes "Airbus A380"), so a correct label
  spelled differently would otherwise count as a miss plus a false positive.
- **Per airline as well as overall.** Precision, recall and F1 are reported for each airline
  and overall, next to the per-type table and the confusion matrix.

Limitation to keep in mind: starting from suggestions can anchor the human toward them. The
count of rows where the human changed the suggestion shows how much was corrected.

**Protecting the sheets.** Since this change, `analyze.py` never redraws a validation sheet that
has anything in a judgment column (`gold_entities`, `notes` or `ai_suggested_entities` for NER).
Extra columns no longer make a sheet count as an "old format".

## 14. GUI pages, sentiment per topic and the merge with main (Dec 2026)

**Merge.** `origin/main` (Part 3's sentiment work and GUI, plus daily data up to 23 Dec) was
merged into `mt/topic-analysis`, keeping main's newer data in `data/processed/` (32,398
mentions), so the branch merges cleanly into main. All Part 2 results still come from the
frozen 27,489 mentions at the tag `data-freeze-2026-12-13` (the last written 13 Dec); check out
the tag to reproduce them. The GUI does not read `data/processed/`: it reads
`reputation/results*/` and the precomputed outputs, which are all from the frozen data.

**GUI pages** (`reputation/app.py`, Part 3's Streamlit app; run `streamlit run app.py` from
`reputation/`). Five pages were added after Part 3's three. They read only `reports/analysis/`
(tables, `audience_insights.md`, `tables/eval_*.csv`); no model or embeddings are loaded.

| Page | Shows | Files |
|---|---|---|
| Topics | topic share per airline, distinctive topics, the slide heatmap (15 topics × 3 airlines), sentiment per topic, the topic table | `topic_share_by_brand.csv`, `distinctive_topics.csv`, `presentation_topics.csv`, `sentiment_by_topic.csv`, `topics.csv`, `topics_left_out.csv` |
| Audience | headline numbers, comments by hour (home time) and weekday, peak hours per platform, top YouTube channels (official marked), engagement by content type | `brand_overview.csv`, `comments_by_hour_utc.csv`, `comments_by_weekday.csv`, `insights_store_timing.csv`, `by_channel.csv`, `engagement_by_content_type.csv` |
| Entities | top people, places, products and organisations | `top_entities_by_brand.csv` |
| Personas & recommendations | persona shares, platform and topic mix, the airline's recommendations and the per-platform table | `insights_personas.csv`, `audience_insights.md` |
| Evaluation | BERTopic vs LDA coherence (table and chart), the variant grid, the topic check (per airline, by length, per topic), NER scores (per type, per airline) | `model_comparison.csv`, `bertopic_variant_sweep_96462db.csv`, `bertopic_variant_fixed.csv`, `eval_*.csv`, `eval_summary.json` |

Each page has an airline filter where it applies. `evaluate.py` now also writes the
`tables/eval_*.csv` files and `tables/eval_summary.json` that the Evaluation page reads.

How the pages are tested:
- `tests/test_analysis.py` opens each page with Streamlit's `AppTest` and switches between the
  three airlines; it fails on any exception, missing table or empty page.
- Part 3's own app tests (`reputation/test_app.py`) still pass.

**Sentiment per topic** (`tables/sentiment_by_topic.csv`, written by `--insights-tables`).
- **Source.** Part 3's labels (`reputation/results/mentions_final_sentiment.csv`, column
  `final_sentiment`, the same 27,489 frozen mentions) joined to `mentions_analysis.csv` on
  `(brand, id)`. **All 22,732 topic mentions matched.**
- **Contents.** % negative / neutral / positive per airline and topic, with row counts.
- **Main result.** It confirms the topic reading from section 12: the login topic (T4) is 94–98%
  negative for all three airlines (Etihad 97.7% of 930 mentions), and T2 app/booking is 80–92%
  negative.
- **Caveat.** These are model labels (Part 3 reports 72.5% accuracy on its 200 test texts), so
  treat the shares as a guide.
