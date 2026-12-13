# Data dictionary

Every file Part 1 produces, with its columns, types, meaning and an example. All CSVs are UTF-8 with
a BOM (Arabic shows correctly in Excel). In Python, read them with
`pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)`: without `keep_default_na=False`,
empty strings and words like "None" become `NaN`.

Counts are from the run of 11 Dec 2026 (data collected 7–8 Dec). `reports/stats.md`,
`reports/preprocessing_report.json` and `reports/eda_summary.md` hold the counts from the latest run.

| File | Rows | Committed | Made by | For |
|---|---|---|---|---|
| `data/raw/*.jsonl` | 331,378 | no (has real user names) | `collect.py` | input of `preprocess.py` |
| `data/processed/mentions.csv` / `.jsonl` | 27,489 | yes | `preprocess.py` | everyone |
| `data/processed/rejected.csv` | 2,728 | yes | `preprocess.py` | GRU negatives, checking the filter |
| `data/processed/brand_metrics.csv` | 184 | yes | `collect.py` | share of voice |
| `data/labelled/skytrax_reviews.csv` | 1,696 | yes | `prepare_skytrax.py` | MI: sentiment train/test |
| `data/labelled/appstore_reviews_labelled.csv` | 6,573 | yes | `scripts/build_appstore_labels.py` | MI: Arabic + recent sentiment test |
| `data/labelled/relevance_hard_negatives.csv` | 1,131 | yes | `scripts/collect_hard_negatives.py build` | GRU relevance |
| `data/labelled/relevance_hard_negatives_checks.csv` | 119 | yes | by hand | decisions applied by the build step |
| `data/labelled/relevance_gold_TODO_A.csv`, `_key.csv` | 300 / 300 | yes | `scripts/make_label_sample.py` | rows to label, rule decisions |
| `data/labelled/relevance_gold_LLM.csv`, `_LLM_round1.csv`, `_human_check.csv` | 300 / 300 / 50 | yes | the LLM assistant / `scripts/make_human_check.py` | relevance evaluation labels (final, first labelling) and the human check |
| `data/model_ready/<name>/` | see below | yes | `scripts/build_model_data.py` | RNN / LSTM / GRU / Transformer input |
| `data/snapshots/<date>/` | copies | CSVs + manifest | `scripts/freeze_snapshot.py` | the frozen version the report uses |
| `data/external/hard_negatives/` | raw | no | `scripts/collect_hard_negatives.py collect` | input of the build step |
| `models/hmm_pos/`, `models/gru_relevance/` | | yes | `scripts/run_hmm.py`, `scripts/train_gru.py` | trained models |

## 1. `data/processed/mentions.csv` (and `mentions.jsonl`)

One row per clean mention **per brand**: a video that compares Emirates and Qatar Airways is in the
file twice, once for each brand, so `(brand, id)` is unique and `id` alone is not. The `.jsonl` has the
same rows, with `tokens` and `tokens_nostop` as lists and `extra` as an object.

| Column | Type | Meaning | Example |
|---|---|---|---|
| `id` | str | Source-prefixed id | `youtube_comment_Ugw6...`, `app_store_12138528507` |
| `source` | str | `youtube`, `google_play`, `app_store`, `news_rss`, `newsapi` | `app_store` |
| `kind` | str | The source's own item type: `video`, `comment`, `reply`, `review`, `article` | `review` |
| `source_type` | str | **New.** One type across sources (see §1.1): `comment`, `reply`, `review`, `news`, `video` | `review` |
| `brand` | str | `Emirates`, `Qatar Airways` or `Etihad`, the brand the row was collected and kept for | `Emirates` |
| `keyword` | str | The search term that found it | `Emirates airline` |
| `title` | str | Video or article title; the video's title for its comments; app name for reviews | |
| `channel` | str | YouTube channel or news outlet | `BBC News` |
| `url` | str | Link to the item | |
| `created_at` | str, ISO-8601 UTC | When it was posted, e.g. `2026-11-16T09:12:44+00:00`. All 331,378 raw records (13 Dec) were checked: every date is UTC and none is after its collection time | |
| `collected_at` | str, ISO-8601 UTC | When it was first downloaded | `2026-12-07T21:03:10+00:00` |
| `engagement` | int | Likes (YouTube), "helpful" votes (reviews), 0 for news | `12` |
| `extra` | JSON str | Source-specific fields (§1.2) | `{"rating": 5, "country": "ae"}` |
| `text_raw` | str | Original text, with other users' `@handles` replaced by `@user` | |
| `text_sentiment` | str | Links, HTML and @users removed; emojis, punctuation, case and every word kept. **Sentiment input** | `Finest airline 👍` |
| `text_clean` | str | Like `text_sentiment` without emojis. **NER, BERTopic and the neural models** | `Finest airline` |
| `text_norm` | str | Lower-cased; Arabic normalised (أ/إ/آ→ا, ة→ه, ى→ي, no diacritics) | `finest airline` |
| `tokens` | str (space-separated) | All word tokens of `text_norm` | `finest airline` |
| `tokens_nostop` | str | Tokens without stopwords, numbers or brand names. **LDA and keywords only, not sentiment** (it removes "not") | `finest airline` |
| `n_tokens` | int | Number of tokens | `2` |
| `lang` | str | `en`, `ar` or `mixed` | `en` |
| `relevance_basis` | str | **New.** Why the row passed the relevance filter (§1.3) | `own_text` |
| `pos_nouns` | str (`\|`-separated) | **New.** Nouns found by the HMM POS tagger, lower-cased, in order. English rows only; empty for Arabic and mixed | `finest\|airline\|travel` |
| `pos_noun_phrases` | str (`\|`-separated) | **New.** Noun phrases: runs of adjectives, nouns and numbers that end in a noun, two words or more | `finest airline\|emirates airlines` |
| `author_hash` | str (16 hex) | **New, replaces `author`.** Salted SHA-256 of the author name (§1.4) | `eb3053d2b6f2b0b8` |
| `split_group` | str | **New.** The group that decides the split: video id, news story key or own id (§1.5) | `app_store_12138528507` |
| `split` | str | **New.** `train`, `val` or `test` (70/15/15 by groups) | `train` |
| `text_in_earlier_split` | bool | **New.** True when the same text is already in an earlier split (train < val < test). Leave these rows out of val/test scores. 70 rows | `False` |
| `low_content` | bool | **New.** True for a comment or reply with no content about the airline: a greeting, prayer, very short reaction or praise for the video/YouTuber (§1.7). Always False for reviews, news and videos. 3,780 rows | `False` |
| `low_content_reason` | str | **New.** Why it was flagged: `short_reaction`, `about_the_video`, `prayer`, `greeting_or_reaction`; empty when not flagged | `` |

**Removed column:** `author` (real names) is no longer in any committed file. Use `author_hash` to count
distinct people or comments per person.

### 1.1 `source_type`

| Value | What it is | Sources | Rows |
|---|---|---|---|
| `comment` | Top-level comment under a YouTube video | youtube | 14,903 |
| `reply` | Reply to a YouTube comment (the API gives at most 5 per thread) | youtube | 4,688 |
| `review` | App review of the brand's own app, with a 1–5 star rating | app_store, google_play | 6,591 |
| `news` | News headline (+ summary when the source gives one) | news_rss, newsapi | 1,062 |
| `video` | Video title + description | youtube | 245 |

### 1.2 `extra`

| `kind` | Fields |
|---|---|
| `video` | `view_count`, `like_count`, `comment_count` (real totals), `comments_collected`, `channel_id` |
| `comment` | `parent_video_id`, `reply_count`, `is_creator` |
| `reply` | `parent_video_id`, `parent_comment_id`, `is_creator` |
| `review` | `rating` (1–5), `app_version`, `country` |
| `article` | empty (`{}`) |

`is_creator` is true when the video's own channel wrote the comment (chapter lists, "thanks for
watching"): 1,243 rows. **Filter them out when measuring audience opinion:**
`df[~df["extra"].str.contains('"is_creator": true')]`. To read `extra` as a dict:
`df["extra"].apply(json.loads)`.

### 1.3 `relevance_basis`

| Value | Meaning | Rows |
|---|---|---|
| `own_text` | The row's own text (or, for videos, the channel name) names the brand | 4,509 |
| `parent_video` | A YouTube comment/reply kept because its video is about the brand | 17,350 |
| `brand_app_review` | A review of the brand's own app (kept without naming the brand) | 5,630 |
| `no_rules` | The brand has no relevance rules (not used at present) | 0 |

Only `own_text` rows tell you what the text itself says; the GRU relevance classifier is trained on them.

### 1.4 Pseudonymisation

`author_hash = sha256(AUTHOR_SALT + author)[:16]`. The salt is a secret in `.env`, so names cannot be
recovered by hashing a list of known user names. The same person always gets the same hash. This is
pseudonymisation, not anonymisation: the text, url and date can still lead to the public comment.

### 1.5 Splits

A whole group always goes to one split: a video with all its comments and replies; one news story
(same normalised title, also across Google News and NewsAPI); otherwise the row itself. Groups that
share an identical text are merged. The split is decided by a SHA-1 hash of the group key, so it never
changes between runs or computers, and new days' data never moves old rows. Rows per split (13 Dec): train
17,970, val 5,171, test 4,348. Check in `preprocessing_report.json` → `splits.leakage_check`: 0 groups and
0 texts in two splits (after leaving out the 70 `text_in_earlier_split` rows).

### 1.6 Source imbalance

YouTube gives 19,591 of the 27,489 rows (comments + replies), app reviews 6,591 and news only 1,062.
Every source is capped per search, so row counts are samples, **not share of voice** (use
`brand_metrics.csv`). Report topic and sentiment results per `source_type`, or a few YouTube audiences
dominate the result.

### 1.7 `low_content`

A comment under a video about the airline is kept as a mention whatever it says
(`relevance_basis = parent_video`), so many kept comments carry no opinion about the airline. They are
flagged by `smm/low_content.py`. Only `comment` and `reply` rows can be flagged; emoji-only texts are
already removed earlier by the quality filter. A row is **never** flagged if it contains an airline
aspect word or a brand name (seat, food, crew, lounge, airways, screen, bags, a brand name, and the
Arabic equivalents).

| `low_content_reason` | Rule | Example | Rows |
|---|---|---|---|
| `short_reaction` | at most 3 words | `wow amazing` | 2,414 |
| `about_the_video` | praise or questions about the video, channel or YouTuber | `nice video, which camera do you use?` | 1,204 |
| `prayer` | starts with a religious phrase | `ماشاءالله تبارك الله` | 76 |
| `greeting_or_reaction` | only greeting and reaction words | `hello`, `good` | 86 |

3,780 of 19,591 comments and replies are flagged in the 13 Dec data (Emirates 1,708, Qatar Airways
1,260, Etihad 812). A hand check of a random sample (11 Dec data) found about 92% correctly flagged; the misses are short comments that
do give an opinion. **Use:** leave them out of sentiment and topic analysis
(`df[~df["low_content"]]`); keep them for mention counts and share of voice. In the CSV the column
reads as `True`/`False`; with `pd.read_csv` it is already a bool.

## 2. `data/processed/rejected.csv`

The rows the relevance filter removed as not about the brand: 2,728 rows, same columns as
`mentions.csv` without `pos_nouns` / `pos_noun_phrases`, plus:

| Column | Type | Meaning |
|---|---|---|
| `reject_reason` | str | Always `not_about_brand` |
| `matched_exclusion` | bool | True when an excluded phrase matched (e.g. `emirates stadium`); False when no brand name was found. 5 rows True |

Rows removed for other reasons (duplicates, too short, too old, other language) are counted in
`preprocessing_report.json` but not saved.

**Note:** `rejected.csv` includes comments of videos about **another** airline, or comparing several,
that a brand's YouTube search returned (YouTube search matches loosely). Example: an Emirates
first-class video found by Etihad's Arabic searches has 297 rows here with `brand = Etihad`. For that
brand they are correctly "not about the brand", but they are not texts that mention the brand word.

## 3. `data/processed/brand_metrics.csv`

Uncapped volume numbers, one row per brand, source, metric and day: `date`, `collected_at`, `brand`,
`source`, `metric` (`top_videos_views`, `search_total_results`, `ratings_count`, `average_rating`,
`installs`, `top_videos_views_relevant`), `detail` (search term or country), `value`. See README
"Share of voice". `top_videos_views_relevant` is written by `preprocess.py` (`smm/views.py`): the views
of a search's results without the videos the relevance filter rejected for that brand; its
`collected_at` is the time of the search. The rows of this metric are replaced on every run.

## 4. `data/labelled/skytrax_reviews.csv`

1,696 English Skytrax passenger reviews (2013–2015) of the three airlines.

| Column | Type | Meaning |
|---|---|---|
| `id` | str | Unique review id. 50 groups of colliding ids got a 6-character content suffix, e.g. `..._3fa2c1` (20 of them in test) |
| `review_group` | str | **New.** The original (non-unique) id. The split is decided on it, so copies of one review stay together |
| `brand`, `date`, `cabin`, `author_country` | str | Metadata |
| `text_raw`, `text_sentiment`, `text_clean`, `lang` | str | As in `mentions.csv` (all `en`) |
| `overall_rating` | int | 1–10 |
| `label` | str | 1–4 `negative` (543), 5–6 `neutral` (238), 7–10 `positive` (915) |
| `recommended`, `label_binary` | int | Would recommend: 1 (1,018) or 0 (678) |
| `seat_comfort_rating` … `value_money_rating` | int | 1–5 per aspect |
| `split` | str | `train` 1,142, **`val` 194 (new)**, `test` 360. Test is unchanged; val is 15% of the old train, taken by `review_group` and stratified by label (seed 42) |

## 5. `data/labelled/appstore_reviews_labelled.csv`

6,573 app reviews from `mentions.csv` with a label from the stars: 1–2 `negative`, 3 `neutral`,
4–5 `positive`. **Weak labels:** the stars sometimes disagree with the text, and reviews are about the
app as well as the airline. Its value is that it is recent and bilingual (366 Arabic).

Columns: `id`, `brand`, `source`, `country`, `date`, `lang`, `rating`, `label`, `text_raw`,
`text_sentiment`, `text_clean`, `app_version`, `author_hash`, `split` (the same split as in
`mentions.csv`; rows flagged `text_in_earlier_split` are left out).

| Language | Negative | Neutral | Positive |
|---|---|---|---|
| en (6,205) | 3,214 | 276 | 2,715 |
| ar (366) | 199 | 12 | 155 |

## 6. `data/labelled/relevance_hard_negatives.csv`

1,131 texts that use a brand's word in another sense (Emirates Stadium, United Arab Emirates,
Etihad Rail, Qatar National Bank, نادي الاتحاد …), found by 29 non-airline searches on Google News and
YouTube. **A separate file:** never merged into `mentions.csv` or `brand_metrics.csv`.

| Column | Type | Meaning |
|---|---|---|
| `id`, `brand`, `source`, `source_type`, `lang`, `created_at`, `title` | | As in `mentions.csv` |
| `query` | str | The non-airline search that found it, e.g. `Etihad Rail` |
| `text_raw`, `text_sentiment`, `text_clean`, `author_hash` | str | As in `mentions.csv` |
| `rule_keep` | int | 1 if the brand's relevance rules would keep this text |
| `airline_word` | bool | Contains an airline word (flight, cabin, sponsor, طيران …) |
| `is_relevant` | int | The label: 0 for 1,126 rows, 1 for 5 rows that a hand check found to be about the airline |
| `label_source` | str | `query` (label from the search) or `manual_check` (read by hand: 119 rows) |
| `check_note` | str | Note from the hand check |
| `split`, `split_group` | str | train 741, val 197, test 193 |

`relevance_hard_negatives_checks.csv` (`id`, `brand`, `is_relevant`, `note`) holds the hand-check
decisions; the build step applies them, so a rebuild keeps them.

## 7. Relevance evaluation set (`data/labelled/relevance_gold_*`)

300 rows from the val and test splits: 170 kept, 90 rejected and 40 hard negatives, stratified by brand
× source × language. Labelled by the LLM assistant; 50 labels checked by a human, which led to a clarified
definition of relevant, after which all 300 rows were relabelled (methodology §8).
Labelling rules: `docs/relevance_labelling_guide.md`.

| File | Columns |
|---|---|
| `relevance_gold_TODO_A.csv` (300 rows, labels blank) | `gold_id`, `annotator`, `brand`, `source_type`, `lang`, `context_title`, `text`, `is_relevant`, `notes` |
| `relevance_gold_LLM.csv` (300 rows, final) | the same columns; `annotator` = `LLM (round 2)` (the relabelling), `is_relevant` = 1 / 0 / blank (could not decide), `notes` explains uncertain labels |
| `relevance_gold_LLM_round1.csv` (300 rows) | the first labels, under the first version of the guide (`annotator` = `LLM`) |
| `relevance_gold_human_check.csv` (50 rows of the first labels, random, seed 42) | `gold_id`, `brand`, `source_type`, `lang`, `context_title`, `text`, `llm_is_relevant`, `llm_notes`, `human_agrees` (1 / 0 / blank), `notes` |
| `relevance_gold_key.csv` (do not open while labelling) | `gold_id`, `origin` (kept / rejected / hard_negative), `overlap` (from the dropped two-annotator plan, unused), `id`, `split_group`, `brand`, `source`, `source_type`, `lang`, `split`, `rule_keep`, `relevance_basis`, `matched_exclusion`, `text_clean` |

The reference label = the final LLM label, or the human's label where `human_agrees` = 0 (the human
label is the check file's `llm_is_relevant`, flipped). Only g0063 differs from the final LLM label.

## 8. `data/model_ready/<name>/`

Built by `scripts/build_model_data.py` for `skytrax`, `appstore` and `mentions`.

| File | Contents |
|---|---|
| `vocab.json` | Index → token list, built on **train only**: 0 = `<pad>`, 1 = `<unk>`, then every token seen at least twice |
| `data.npz` | Per split: `<split>_x` (n × max_len, int32), `<split>_lengths` (real length), `<split>_ids` (str), and labels: `<split>_label` (0 negative, 1 neutral, 2 positive) and, for Skytrax, `<split>_label_binary` |
| `text.csv` | `id`, `split`, extra columns, `text_sentiment`, `text_clean`, labels: plain text for Transformers |
| `info.json` | `max_len` and its rule, vocabulary size, rows / unknown-word rate / truncated texts per split, SHA-256 of the input file |

| Dataset | max_len | Vocabulary | Train / val / test rows | Labels |
|---|---|---|---|---|
| `skytrax` | 301 | 4,290 | 1,142 / 194 / 360 | `label`, `label_binary` |
| `appstore` | 78 | 3,783 | 4,534 / 984 / 1,055 | `label` |
| `mentions` | 59 | 10,906 | 17,970 / 5,132 / 4,317 (13 Dec data) | none; `text.csv` keeps `brand`, `source`, `source_type`, `lang`, `created_at`, `split_group`, `pos_nouns`, `pos_noun_phrases`, `low_content`, `low_content_reason` |

`max_len` is the 95th percentile of the train texts' token counts (texts keep their first `max_len`
tokens). `mentions` val/test leave out the `text_in_earlier_split` rows. How to load: README §5.

## 9. Snapshots: `data/snapshots/<YYYY-MM-DD>/`

A frozen copy of `data/processed/` and `data/labelled/`, plus `manifest.json`: `created_at`, `git`
(commit, branch, uncommitted changes), and for each file `bytes`, `sha256` and `rows`; files over 90 MB are
listed in `too_big_for_github`. `.jsonl` copies stay local (gitignored). Check a snapshot with
`python scripts/freeze_snapshot.py --verify data/snapshots/<date>`.

## 10. Models and reports

| Path | Contents |
|---|---|
| `models/hmm_pos/hmm.npz`, `hmm.json` | HMM log-probabilities (numpy); tags, vocabulary, smoothing settings and the Penn → universal tag map. Loading needs neither NLTK nor torch |
| `models/gru_relevance/model.pt`, `meta.json` | GRU weights; vocabulary, max_len, settings, seed, best epoch and its validation F1 |
| `reports/preprocessing_report.json` | Collection stats (with `date_checks`), rows removed per reason, the funnel, splits and leakage check |
| `reports/stats.md` | Counts per brand, source, keyword, channel, source type and language, rows removed per reason, and the funnel |
| `reports/news_duplicates.json` | News stories found by both Google News and NewsAPI |
| `reports/appstore_labels.json` | Label distribution of the app-review set |
| `reports/hmm_pos_results.json` | HMM tuning, test accuracy against NLTK and a baseline, examples |
| `reports/gru_relevance_results.json` | GRU training history and results against two baselines, per source |
| `reports/relevance_gold_eval.json` | LLM–human agreement; rule/GRU scores on the evaluation set, also side by side on the rows the GRU was built for (`rules_vs_gru_by_subset`) |
| `reports/eda_summary.md`, `reports/figures/*.png` | Exploratory figures and their numbers |
