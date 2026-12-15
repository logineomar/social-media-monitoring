# Data Collection and Text Preprocessing: Methodology

## 1. Data sources

| Source | Access method | What we collect | Limits |
|---|---|---|---|
| YouTube | **YouTube Data API v3** over REST | The most relevant videos per keyword published since 2025 with their view/like/comment counts, up to 300 comments each, and up to 5 replies per comment | 10,000 quota units per day (one search costs 100 units) |
| App reviews | Apple's public **customer-reviews feed** and the **google-play-scraper** library (no keys) | Reviews of each airline's own app with their 1-5 star rating: App Store in AE, SA, EG, GB and US; Google Play in Arabic and English | App Store: 500 most recent reviews per country. Google Play ignores the country, so one locale per language is enough |
| News | **Google News RSS** (no key), any extra RSS feeds, and optional **NewsAPI** | Headlines and summaries from Arabic and English outlets | RSS returns up to 100 items per query; the free NewsAPI plan covers about the last month |
| Reddit | Not used (collector implemented, turned off) | Posts and comments via the official API (PRAW) | Since 2025 new API apps need Reddit's approval |
| X / Twitter | Not used | n/a | The API is paid |

**Why no Reddit:** since 2025 Reddit only allows new Data API apps after a request is approved under
its Responsible Builder Policy, and approval is aimed mainly at moderation tools. The Reddit collector is
implemented and unit-tested, and can be enabled in `config.json` if access is granted. YouTube
comments, their replies and app reviews provide the customer-opinion data that Reddit would have added.

**Competitors.** To measure share of voice, two direct Gulf competitors, **Qatar Airways** and
**Etihad**, are collected with exactly the same sources, limits and number of searches as Emirates
(3 keywords in English and Arabic plus 2 Arabic YouTube review phrases per brand, and each brand's own
app in both stores). Each brand has its own relevance rules; Etihad needs exclusions for Man City's
Etihad Stadium, Etihad Rail and Al-Ittihad club. Every mention carries the `brand` it was collected for.

Every source is searched with each brand keyword in both Arabic and English. Google News is
queried in two locales, `en-US` and `ar-SA`, to reach both audiences. YouTube also searches two
Arabic review phrases (`تجربة طيران الإمارات`, `درجة رجال الأعمال طيران الإمارات`), and every
Arabic keyword is searched with `relevanceLanguage=ar` and `regionCode=AE`, to reach more
Arabic-speaking viewers.

## 2. Collection method

1. `config.json` defines the brand, its keywords and the limits for each source. API keys live in
   `.env` and are never committed.
2. Each collector turns the source's own response into one common **Mention** record
   (`smm/schema.py`): id, source, kind, channel, author, text, url, created_at (UTC), engagement.
   Later stages therefore don't need to know which platform a mention came from.
3. Each run saves one timestamped JSON Lines file per source in `data/raw/`. The raw data is never
   modified, so preprocessing can be re-run at any time.
4. Failures are isolated. A missing key or an API error skips that one source, and the run continues.
5. Besides mentions, each run appends **volume metrics** that are not samples to
   `data/processed/brand_metrics.csv`: each app's total ratings count and average rating (App Store per
   country, Google Play), Google Play installs, and YouTube's estimated number of matching videos per
   search. These are what share of voice is measured on (section 5). `preprocess.py` adds
   `top_videos_views_relevant`, the same views without the videos the relevance filter rejected for
   that brand (section 8).
6. Collection runs **daily** (Windows Task Scheduler, `scripts/run_daily.ps1`, 21:00), followed by
   preprocessing; if both succeed and the tests pass, the data files are committed and pushed for the
   team. The task wakes the computer and also runs when nobody is logged in (9, 10 and 12 Dec were
   missed before this was set, while the laptop was asleep or restarted for updates). API keys are
   removed from every log message (`smm/redact.py`), because HTTP errors include the request URL. Each run adds new raw files; preprocessing merges all runs and removes repeats, so
   the dataset grows into a time series for spike detection.

## 3. Preprocessing pipeline (`smm/preprocessing/pipeline.py`)

The pipeline runs **once per brand** (`preprocess_by_brand`), each time with that brand's relevance
rules and brand stopwords. Duplicates are removed within a brand only, so a video comparing two
airlines counts once for each of them.

| # | Step | Details | Example |
|---|---|---|---|
| 1 | Remove duplicate ids | The same post found twice (by two keywords or in two runs) | |
| 2 | Cleaning | HTML tags and entities, Markdown links, URLs, e-mails, @users and u/users, **emojis** (including flags, skin tones and ZWJ sequences), invisible Unicode characters; hashtags become words; whitespace is collapsed; Unicode NFKC | `#حليب_المراعي 😍 https://t.co/x` → `حليب المراعي` |
| 3 | Language detection | Arabic is detected by **script ratio** (60% or more Arabic letters). Short Latin-script texts use a **stopword-profile** method; texts of 12 or more words use `langdetect`. Text where neither script dominates is labelled `mixed` | |
| 4 | Normalization | **Arabic:** remove diacritics and tatweel, unify أ/إ/آ → ا, ى → ي, ة → ه, reduce letter elongation, convert Arabic-Indic digits. **English:** lower-case, `soooo` → `soo`, unify apostrophes | `أُحِبُّ المراعى` → `احب المراعي` |
| 5 | Tokenization | Regex tokenizer that works for both scripts; drops punctuation and keeps words like *isn't* | |
| 6 | Stopword removal | Built-in Arabic and English lists (Arabic entries normalized first), plus the brand name (`brand_stopwords` in config) | |
| 7 | Filtering | Drop texts that are empty after cleaning, have fewer than 2 tokens, or are not in ar/en/mixed | `😂😂` → removed |
| 8 | Date filter | Drop mentions older than `min_date` (2025-01-01), because news search also returns articles from years ago | |
| 9 | Relevance filter | The normalized text must contain a brand name as a **whole word** (`emirates`, `طيران الإمارات`, `إيميريتس`...) and none of the excluded phrases (`team emirates`, `emirates stadium`, `emirates nbd`...). A **YouTube comment or reply** is also kept when the video it belongs to passes this check, and an **app review** is always kept (it reviews the Emirates app), unless it contains an excluded phrase | "UAE Team Emirates wins stage" → removed; "the crew were so friendly" under an Emirates review → kept |
| 10 | Remove duplicate text | A fingerprint (SHA-1) of the normalized text without punctuation or spaces catches reposts and syndicated headlines; the earliest copy is kept | |

**Design decision:** each later task gets the level of cleaning it needs. Transformer sentiment
models have their own tokenizer and learned from emojis, punctuation and case ("love it 😍!!!" is
stronger than "love it"; removing "not" flips the meaning). So `text_sentiment` only removes links,
HTML and @usernames, and keeps everything else. `text_clean` also removes emojis, for NER and
BERTopic. `text_norm` and the token columns are aggressively normalized for topic modeling and
keyword counts.

**Relevance issue found during testing:** "Emirates" is ambiguous. News search for the brand
also returned articles about the country (الإمارات), a cycling team, Arsenal's stadium and football-shirt
sponsorship deals. A manual review of the removed articles found one more bug: the exclusion
"emirates post" (the postal service) matched *"Emirates **post**s record profits"*. Matching was
changed to whole words, and this case is now a regression test.

**Language detection issue found during testing:** in an early test run on another brand (Almarai), on real Google News headlines `langdetect`
labelled 18 of 105 English headlines (17%) as German, French, Italian or another language,
often with 100% confidence. One example: *"Almarai Q2 revenue climbs 11% despite cost pressures"* → French.
Short texts full of brand names and numbers don't give it enough signal. The stopword-profile
method classified all of them correctly, and these headlines are now regression tests.

**YouTube issues found during the first real run:**
1. *Search order.* Sorting search results by upload date returned videos posted minutes earlier
   (mostly Shorts, some about the UAE flag rather than the airline) with almost no comments:
   30 videos gave only 10 comments. Switching to `order=relevance` limited to videos published since
   2025 gave videos with real discussion (flight reviews, cabin classes, cabin crew).
2. *Comments lost by the relevance filter.* People commenting under an Emirates video rarely repeat
   the name, so 1,575 genuine comments were removed as "not about the brand". Comments now inherit
   their video's relevance; excluded phrases still remove a comment. A manual check of all 34 videos
   whose comments are kept confirmed every one is about the airline.
3. *HTML entities in titles.* The search API returns titles such as `World&#39;s`; they are now unescaped.

**Issues found when reviewing the first dataset (7 Dec 2026):**
1. *No reach data.* All videos had `engagement = 0`, and comments were capped at 100 per video, so
   "the biggest channel" really meant "the channel with the most sampled comments". Each video now
   stores its real view, like and comment counts (`videos.list`, 1 quota unit per 50 videos) and how
   many comments were collected; the cap was raised to 300.
2. *Replies missing.* The kept comments had 1,371 replies, none collected. Replies are where
   complaints and arguments happen, so `commentThreads` is now called with `part=snippet,replies`
   (up to 5 replies per thread at no extra cost), stored as `kind = reply`.
3. *Creator comments counted as audience.* Some comments were written by the video's own channel
   (chapter lists, "thanks for watching"). They are kept but flagged `is_creator` by comparing the
   author's channel id with the video's channel id.
4. *Too little Arabic audience text* (160 of 1,727 comments). Arabic searches and app reviews raised
   Arabic comments, replies and reviews to 607.
5. *News was headlines only* (all 251 texts equalled their title): Google News RSS has no article body.
   NewsAPI was enabled, but its free plan adds little (see section 6).

**App review issues:** Google Play ignores the country parameter (Arabic reviews from the UAE, Saudi
Arabia and Egypt were the same 600), so one locale per language is used. `google-play-scraper` returns
review times in the computer's local time without a timezone; they are converted to UTC.

**Issues found when adding competitors (8 Dec 2026):**
1. *Brand handles removed before the relevance check.* Cleaning deletes `@usernames`, so
   "When u don't want to get off @qatarairways" (140 million views) lost the only place it names the
   brand and was dropped. The relevance filter now reads handles as words.
2. *Official-channel videos dropped.* Videos on an airline's own channel often don't repeat its name
   ("A day with us: Cabin crew"). For YouTube videos the filter now also reads the channel name. This is
   not done for news, where the channel is the outlet ("Emirates News Agency" publishes UAE government
   news, not airline news). Together with two missing Arabic spellings (`الطيران القطري`, `Qsuite`),
   these fixes recovered 7 Qatar Airways videos and their comments (4,774 → 5,690 mentions).
3. *Unfair views comparison.* Summing views over the dataset gave Emirates 74% of views, but Emirates
   had been collected on two days and each day's search returns some different videos, so it had more
   videos (60 vs 36). Measured on the same run (15 videos per search, same day), Qatar Airways has the
   most views. Each run now records the views of each search's results (`top_videos_views`).
4. *YouTube's search estimate stops at 1,000,000*, so it can't separate the brands on broad searches.

## 4. Testing

`python -m pytest -q` runs 256 tests in about 20 seconds, with no internet or API keys needed (the HMM
comparison with NLTK is skipped if NLTK or its Treebank data is not installed):

* **Cleaning functions:** URLs, emojis (6 emoji types), HTML, Markdown, mentions, hashtags, invisible
  characters, non-string input, and preservation of Arabic text.
* **Normalization:** each Arabic rule separately, and the same word in different spellings → the same output.
* **Language detection:** Arabic, English, mixed, Persian, French, Spanish, German, empty input,
  real headlines, and determinism.
* **Duplicate check:** same id, same text with a different case or punctuation, Arabic spelling variants,
  the earliest copy kept, and no duplicates remaining after deduplication.
* **Pipeline:** `input = output + removed` for every reason, the expected output columns, and the
  funnel (every step ≤ the step before, the last step = the output).
* **Collectors:** fake Reddit, YouTube, RSS, NewsAPI, App Store and Google Play responses check the
  conversion to the common schema, including video statistics, replies, the `is_creator` flag, the
  Arabic search locale and the conversion of Google Play times to UTC.
* **Statistics:** counts per source, language and date range.
* **Added in December** (sections 6–10): date checks; `source_type`; pseudonymisation (stable salted
  hash, missing or short salt stops the run, every `@handle` shape masked, the input left unchanged);
  news duplicates; splits (fixed hash shares, comments stay with their video, a video about two brands
  in one split, identical texts share a split without chaining videos, later copies flagged, row order
  does not matter); app-review labels; the Skytrax validation split; snapshot freeze and verify;
  vocabulary, encoding and loaders; the new relevance phrases (spelling variants match, ignore phrases
  are normalised and never hide a real mention, dropped phrases stay out); hard negatives; evaluation-set sampling
  (proportional allocation with a minimum, blind files, a cap per video) and the LLM–human check (fixed sample, corrections applied, agreement rate); precision,
  recall, F1 and Cohen's kappa checked against values worked out by hand; the HMM (Viterbi finds the
  same path as brute force, no underflow on long input, smoothing, unknown-word classes, save/load, and
  better than NLTK's tagger and the baseline on the same split); the GRU (brand marker, own-text rows
  only, gold groups removed from val, learns a toy task and gives the same result twice); the EDA figures.

Mention counts for each source are written to `reports/stats.md` on every `preprocess.py` run.

## 5. Results (7 Dec 2026, brand "Emirates")

| Step | Count |
|---|---|
| Raw mentions collected (three collection runs on 7 Dec) | 33,590 (19,773 YouTube, 12,592 app reviews, 1,225 news) |
| Removed: duplicate id (the same item found by two keywords or in two runs) | 19,180 |
| Removed: empty after cleaning | 439 |
| Removed: fewer than 2 tokens | 1,460 |
| Removed: other language | 247 |
| Removed: older than 2025-01-01 (mostly old app reviews) | 2,715 |
| Removed: not about the airline | 1,233 |
| Removed: duplicate text | 768 |
| **Clean mentions** | **7,548** (6,830 English, 716 Arabic, 2 mixed) |

| Kind | English | Arabic | Total |
|---|---|---|---|
| YouTube videos | 30 | 19 | 50 |
| YouTube comments | 3,483 | 443 | 3,927 |
| YouTube replies | 1,001 | 114 | 1,115 |
| App reviews (253 App Store, 1,955 Google Play) | 2,158 | 50 | 2,208 |
| News articles (247 Google News, 1 NewsAPI) | 158 | 90 | 248 |

The 50 videos have 239 million views in total. 44 of them have more comments than were collected,
so comment counts measure the sample, not the audience; `view_count` measures the audience.
376 comments and replies are flagged `is_creator`. App review ratings: 288 one-star, 94 two-star,
69 three-star, 147 four-star, 1,610 five-star. Mixed-language counts are included in the totals only.
Reddit is not used (see section 1). See `reports/stats.md` for the latest run.

### Competitors and share of voice (8 Dec 2026)

After adding Qatar Airways and Etihad, the dataset has **20,743 clean mentions**:

| Brand | Videos | Comments | Replies | App reviews | News | Total | Arabic |
|---|---|---|---|---|---|---|---|
| Emirates | 60 | 4,850 | 1,371 | 2,208 | 263 | 8,752 | 739 |
| Qatar Airways | 43 | 2,536 | 760 | 2,058 | 293 | 5,690 | 1,037 |
| Etihad | 48 | 2,610 | 1,064 | 2,310 | 269 | 6,301 | 772 |

These counts are samples (every source is capped per search) and Emirates has been collected on more
days, so they are **not** share of voice. Measured on uncapped numbers from the same day:

| Brand | Views of top search results | Share | Store ratings (App Store 5 countries + Google Play) | Share | Google Play stars |
|---|---|---|---|---|---|
| Emirates | 348.5 M | 43.1% | 131,297 | 34.6% | 4.80 |
| Qatar Airways | 371.3 M | 45.9% | 139,136 | 36.7% | 4.11 |
| Etihad | 88.3 M | 10.9% | 109,008 | 28.7% | 3.55 |

Emirates and Qatar Airways share most of the attention, with Etihad well behind on YouTube. These
are one day's numbers; the daily collection turns them into a trend.

### Labelled evaluation set (Skytrax)

None of the monitoring sources has reliable sentiment labels (app review stars are skewed and about the
app), so a public labelled dataset is used to measure the sentiment model: the **Skytrax User Reviews
Dataset** (airlinequality.com passenger reviews, scraped August 2015, CC0). `prepare_skytrax.py` keeps
the reviews of the three airlines, cleans them with the same pipeline, and adds:

* `label` from the 1-10 overall rating: 1-4 negative, 5-6 neutral, 7-10 positive;
* `label_binary` from "would recommend";
* a fixed 80/20 train/test split, decided by a hash of each review's id, so it is the same on every
  computer and every run.

| Brand | Train | Test | Negative | Neutral | Positive |
|---|---|---|---|---|---|
| Emirates | 534 | 155 | 208 | 106 | 375 |
| Etihad | 416 | 99 | 268 | 51 | 196 |
| Qatar Airways | 386 | 106 | 67 | 81 | 344 |
| **Total** | **1,336** | **360** | **543** | **238** | **915** |

The two label types agree: 95% of negative reviews would not recommend the airline, and 97% of
positive ones would. Exact duplicates and reviews without an overall rating were removed (2 reviews).

## 6. Data checks and dataset (10 Dec 2026)

**Dates.** Every one of the 331,378 raw records (13 Dec) was checked (`smm/schema.check_dates`, counts in
`preprocessing_report.json` → `collection.date_checks`): all `created_at` and `collected_at` values are
ISO-8601 UTC, none is empty, and none is later than its collection time. Google Play's library returns
local time without a timezone; a fresh download was compared with the stored values (397 of 397
reviews match after the conversion to UTC).

**`source_type`.** Each source has its own item types (`kind`), so a common column was added:
`comment`, `reply`, `review`, `news`, `video` (definitions in `docs/data_dictionary.md`). Results
should be reported per source type, because YouTube comments and replies make up two-thirds of the
data.

**News duplicates.** The same story can come from Google News and NewsAPI with different ids. Stories
with the same brand, the same normalised title and dates within one day were looked for
(`smm/news_dedup.py`): only 2 such stories were found (both Etihad, 4 articles), because NewsAPI returns
very little. They are kept (they are different articles of one story), but the story key is used for the
splits so both copies always land in the same split (`reports/news_duplicates.json`).

**Data funnel.** Rows left after each step, per brand (`reports/figures/funnel.png`):

| Step | Emirates | Qatar Airways | Etihad |
|---|---|---|---|
| Raw records | 152,548 | 99,113 | 79,717 |
| After removing repeat collections (same id) | 18,362 | 15,381 | 13,420 |
| After quality filters (empty, < 2 tokens, other language, before 2025) | 12,616 | 10,299 | 8,935 |
| After the relevance filter | 11,555 | 9,081 | 8,404 |
| Final (after removing duplicate texts) | **10,614** | **8,666** | **8,209** |
| Kept, of unique posts | 58% | 56% | 61% |

Raw records include every daily re-collection of the same post (Emirates has been collected more
often), so the share kept is measured against unique posts. The largest single loss is the
**Emirates App Store: 1,757 unique reviews, 253 kept**. Apple's feed returns the 500 most recent reviews
per country, and for the Emirates app most of them were posted before `min_date` (2025-01-01).

**Dataset after all changes (13 Dec 2026):** 27,489 clean mentions (Emirates 10,614, Qatar Airways
8,666, Etihad 8,209); 19,591 YouTube comments and replies, 6,591 app reviews, 1,062 news items, 245
videos; 23,444 English, 4,030 Arabic, 15 mixed. 1,243 comments are by the video's own channel
(`is_creator`). 2,728 rows were rejected as not about the brand.
Exploratory figures and tables: `reports/eda_summary.md`.

**`low_content` flag (11 Dec 2026, `smm/low_content.py`).** Under the relevance definition of §8, a
comment under an airline video is a mention even if it says nothing about the airline. Such comments
are kept, but flagged so that the sentiment and topic parts can leave them out. Only comments and
replies are checked (reviews and news are never flagged; emoji-only texts were already removed by the
quality filter). A comment is flagged `low_content = True` when it contains no word about an airline
aspect or brand (seat, food, crew, airways, screen, a brand name, …) and is one of:

| `low_content_reason` | Meaning | Rows |
|---|---|---|
| `short_reaction` | at most 3 words ("wow amazing", "first") | 2,414 |
| `about_the_video` | praise or questions for the video or YouTuber ("nice video", "which camera?") | 1,204 |
| `prayer` | starts with a religious phrase ("ماشاءالله", "اللهم") | 76 |
| `greeting_or_reaction` | only greetings and reaction words ("hello", "good", "❤") | 86 |

In the 13 Dec data, 3,780 of the 19,591 comments and replies are flagged (Emirates 1,708 of 7,992,
Qatar Airways 1,260 of 6,120, Etihad 812 of 5,479). A hand check of a random sample of flagged rows
(11 Dec data) found about 92% correctly
flagged; the errors are short comments that do carry an opinion. Use `mentions[~mentions.low_content]`
for sentiment and topic analysis, and all rows for mention counts and share of voice.

## 7. Splits, privacy, snapshot and model-ready data

**Leakage-safe splits (`smm/splits.py`).** Rows are grouped so that near-copies cannot fall on both
sides of the train/test boundary: a video goes with all its comments and replies, a news story with all
its copies, and groups that share an identical text are merged (only single-row groups are merged
into a larger one; merging freely chained 10,230 rows into one group through generic comments like
"thank you"). Each group's split comes from a SHA-1 hash of its key with a fixed seed text, 70/15/15,
so it is identical on every run and computer, and new data never moves old rows. The remaining 49
copies of a text in a later split are flagged `text_in_earlier_split` and left out of val/test
in the model-ready data. Result (13 Dec): train 17,970, val 5,171, test 4,348; 0 groups and 0 texts in two splits.

**Pseudonymisation (`smm/privacy.py`).** Real user names stay in `data/raw/` on one laptop. Every
committed file has `author_hash` (salted SHA-256, 16 hex characters) instead of `author`, and other
users' `@handles` in the text are replaced by `@user`. The salt is a long random secret in `.env`
(the README command makes 64 hex characters), never committed, so names cannot be recovered by hashing a list of known names.

**Labelled sets.**
* *Skytrax:* 66 rows shared their id with another row (50 groups). The original id is kept as
  `review_group` and used for the split, and colliding ids got a short content suffix, so `id` is
  unique. A **validation split** was added for early stopping and tuning: 15% of the old train set,
  chosen by `review_group` and stratified by label (seed 42). Train 1,142, val 194, test 360; the test
  set is unchanged.
* *App reviews (`smm/appreviews.py`):* 6,573 reviews labelled from their stars (1–2 negative, 3 neutral,
  4–5 positive), with the same splits as the mentions. This gives MI a recent, bilingual (366 Arabic)
  test set. The labels are weak: stars sometimes disagree with the text, and neutral is only about 4%.

**Model-ready data (`smm/datasets.py`).** For each of `skytrax`, `appstore` and `mentions`: a
vocabulary built on the train split only (`<pad>` = 0, `<unk>` = 1, tokens seen at least twice), so
nothing about val/test leaks into the model; `max_len` = the 95th percentile of train text lengths
(58 tokens for mentions, 301 for Skytrax, 78 for app reviews, see `reports/figures/text_length.png`);
padded index arrays with real lengths for `pack_padded_sequence`; plain text for Transformers; and a
seeded PyTorch `DataLoader`, so every teammate's model is trained on identical batches.

**Snapshot.** The report's numbers come from one frozen copy of the data:
`scripts/freeze_snapshot.py` copies `data/processed/` and `data/labelled/` to
`data/snapshots/<date>/` with a manifest of every file's SHA-256, rows and the git commit of the code
that made it, and `--verify` detects any later change. The daily collection keeps running, but all
models and figures in the report use the snapshot.

## 8. Relevance filter revision, hard negatives and evaluation set

**Rule changes (10 Dec 2026).** A review of the rejected rows showed two kinds of errors: Arabic
spellings of the airlines that the rules did not know, and texts kept because a country phrase
contains the brand word ("United Arab Emirates", "Emirates ID"). Changes in `config.json`:
* *New brand phrases.* Emirates: `الطيران الإماراتي`, `طيران الإماراتي`, `طيران الإماراتية`,
  `الخطوط الإماراتية`, `طيران الإمارتية` (a common misspelling), `flyemirates`. Qatar Airways: 14 phrases
  such as `طيران قطر`, `الجوية القطرية`, `مع القطرية`, `qatar business class`, `qatar airway`. Etihad:
  `طائرة الاتحاد`, `خطوط الاتحاد`.
* *Rule for risky phrases.* Phrases that could also mean something else (e.g. `مع القطرية`, "with
  Qatari") were kept only if at least 90% of their matches in the data were about the airline, checked
  by reading the matches. Three proposed phrases had no matches and were dropped
  (`مع الإماراتية`, `على الإماراتية`, `رحلات الاتحاد`).
* *`ignore_phrases` (new setting).* 20 Emirates phrases are removed from the text **before** the brand
  check: `united arab emirates`, `emirates of dubai` (and the other six emirates), `seven emirates`,
  `northern emirates`, `emirates id`, `emirates news agency`, `mall of the emirates`, `emirates palace`,
  `emirates towers`, `emirates hills`, `emirates golf club`, `قطاع الطيران الإماراتي` ("the UAE aviation
  sector"). Unlike an exclusion, this does not reject the text: "Emirates flies to the United Arab
  Emirates' new airport" is still kept because of the first "Emirates".
* Each kept row records **why** it was kept (`relevance_basis`), and the removed rows are saved to
  `rejected.csv`.

Effect: clean mentions 21,918 → 22,720 (+802), rejected 3,394 → 2,592, Arabic mentions 3,139 → 3,792,
and hard negatives wrongly kept by the rules 98 → 34 of 1,131.

**Second change (11 Dec 2026), after checking an off-brand video.** Lujayn found comments of an
Emirates first-class video ("تجربتي على الدرجة الأولى في احلى و اغلى مقعد في الطيران الاماراتي") under
brand Etihad. Cause: Etihad's Arabic YouTube searches (`تجربة طيران الاتحاد`, `درجة رجال الأعمال طيران
الاتحاد`) returned it, because YouTube search matches loosely, and the collector stores every result
under the brand that searched. The filter rejected it for Etihad correctly (its text names only Emirates),
so none of its rows are in `mentions.csv` for Etihad; its 297 rows are in `rejected.csv` as Etihad
negatives. **`rejected.csv` therefore includes comments of other airlines' videos and of videos comparing
several airlines** (about 1,600 of its YouTube rows); for that brand they are correctly "not about the
brand". A review of all ten videos rejected for some brand found:
* one wrongly rejected Emirates video spelled `الامارتية` (a common misspelling, without ي): the phrase
  `الإمارتية` was added (all 5 texts in the data containing it are about the airline);
* the Emirates Flight Training Academy, owned by the airline, now counts as Emirates:
  `emirates flight training academy`, `أكاديمية الإمارات لتدريب الطيارين`, `أكاديمية الإمارات للطيران`;
* two Qatar Airways search results that never name the airline they show ("افضل درجة رجال اعمال
  بالعالم؟", "I Tried The World's #1 Business Class Seat") stay rejected.

Effect: Emirates YouTube rows after the relevance filter 7,357 → 7,406, final 7,020 → 7,069 (+49: two
videos with 34 comments and 13 replies); no row was removed; rejected rows 2,592 → 2,543.

**Views share without off-brand videos.** `top_videos_views` sums the views of every result of a
search, so the Emirates video above (1.2 million views) counted for Etihad. `smm/views.py` adds
`top_videos_views_relevant` to `brand_metrics.csv`: the same sum without the videos rejected for that
brand, computed by `preprocess.py` for every search of every run (it reproduces all 30 existing
`top_videos_views` values when nothing is left out). The old metric is kept. On the latest run (8 Dec)
the shares hardly change: Emirates 39.6% → 39.3%, Qatar Airways 54.3% → 54.9%, Etihad 6.1% → 5.8%.

**Hard negatives (`smm/hard_negatives.py`).** The relevance filter is only ever shown texts found by
airline searches, so the data has few examples of the brand words used in another sense. 29 searches
for the other meanings (UAE Team Emirates, Emirates Stadium, Emirates NBD, United Arab Emirates
economy, Etihad Rail, Etihad Stadium, نادي الاتحاد, Qatar National Bank, Qatar Foundation, مؤسسة قطر,
…) were run once on Google News and YouTube. After the same cleaning, texts that contain the brand word
and are not already in the dataset were kept: 1,131 rows, saved to a **separate file**
(`data/labelled/relevance_hard_negatives.csv`) that never enters `mentions.csv` or `brand_metrics.csv`.
Their label is 0 (from the search), except that every row the rules would keep or that contains an
airline word was read by hand (119 rows): 5 are really about the airline (e.g. a sponsorship deal) and
are labelled 1.

**Evaluation set (`smm/gold.py`, `docs/relevance_labelling_guide.md`).** The rule labels cannot
measure the rules themselves, so a separately labelled sample is used. It is an **LLM-labelled
evaluation set with a human-verified sample**, not a fully hand-labelled gold standard:
* 300 rows from the **val and test** splits only (the GRU is trained on train): 170 kept rows, 90
  rejected rows and 40 hard negatives. Test alone has no rejected YouTube comments (they come from 13
  videos), so val is included, and the gold rows and their whole video/story groups are removed from
  val before early stopping.
* Each part is stratified by brand × source × language, with a minimum per stratum so Arabic news is
  not left out, and at most 15 rows (30 for kept rows) per video or story so one video cannot dominate.
* The file to label shows the brand, source type, language, video/article title and text, but not
  the rule's decision, which is in a separate key file.
* **Labelling (change of plan).** The original plan was two human annotators, with 100 rows labelled by
  both for Cohen's kappa. A second annotator was not available, so instead:
  1. The LLM assistant (Claude, the AI coding assistant used in this project) labelled all 300 rows
     following `docs/relevance_labelling_guide.md`, without opening the key file or the rule decisions
     (now kept in `data/labelled/relevance_gold_LLM_round1.csv`). It labelled 126 rows 1, 171 rows 0
     and left 3 blank because the text did not say which Manchester City sponsor (Etihad Airways or
     Etisalat) was meant; blank rows are left out. Each uncertain decision has a note.
  2. Lujayn checked a random sample of **50** of the labelled rows (seed 42,
     `data/labelled/relevance_gold_human_check.csv`), marking each `human_agrees` = 1 / 0 / blank.
  3. Her disagreements showed that the guide's definition of relevant did not match hers, so the
     guide was clarified (below) and the LLM **relabelled all 300 rows** with it
     (`data/labelled/relevance_gold_LLM.csv`, the final labels).
  4. The reference label is the final LLM label, **replaced by the human's label wherever she
     disagreed**. `scripts/eval_relevance.py` reports the LLM–human agreement rate and Cohen's kappa
     on the checked rows, and lists the corrections.
* `scripts/eval_relevance.py` then reports precision, recall and F1 of the rules and the GRU against
  the reference labels, overall and per brand, source, source type, language and origin.

**Definition of relevant (clarified 11 Dec 2026 after the human check).** A row is relevant to a
brand if it is **about the airline, or audience engagement with content about the airline**. In
practice:
* a comment or reply under a video about this airline is relevant whatever it says (praise or
  questions for the YouTuber, greetings, prayers, jokes);
* it is not relevant if the video itself is not about this airline (another airline, a stadium, a
  club, the country);
* the one exception is **spam and self-promotion** (links, ads, "will my channel be monetized?"),
  which is not relevant even under an airline video.

Rows that are relevant but carry no opinion about the airline (greetings, prayers, YouTuber praise)
are marked with the `low_content` flag in `mentions.csv` (§6) so that the sentiment and topic parts
can leave them out; they are still counted as mentions.

A consequence: for YouTube comments and replies, the gold label now depends **mostly on the video**,
not on the comment. These rows therefore mostly test the rules' video-level decision (is this video
about the airline?), which is easier than judging each comment, and the rules make that decision
from the video title and description. This partly explains the rules' high precision on YouTube
(below): it is a measure of video selection, not of how well the rules read individual comments.

**Human check (50 rows, seed 42).** Lujayn answered 48 of the 50 rows (2 left blank) and
agreed with the LLM on 35: **agreement 72.9%, Cohen's kappa 0.485** (observed agreement 0.729, chance
agreement 0.474), 13 corrections. 12 of the 13 were one pattern: comments under an airline video that
the first version of the guide labelled 0 (greetings, prayers, praise for the YouTuber); Lujayn judged
them relevant, which led to the clarified definition above. The 13th (g0063, the app review "easy to
use and handy to have") was labelled 0 by Lujayn; her label is the reference and the guide was not
changed for reviews.

**Relabelling.** After the guide was clarified, the LLM relabelled all 300 rows, again without the
key or the rule decisions (`data/labelled/relevance_gold_LLM.csv`, `annotator = LLM (round 2)`; the
first labels are kept in `relevance_gold_LLM_round1.csv`). 49 comment and reply rows changed from 0
to 1 (one spam comment stayed 0); other row types kept their labels. The final labels are 175 rows
1, 122 rows 0 and the same 3 blanks. They match Lujayn's labels on 47 of the 48 checked rows (the
exception is g0063, where her label is used). **No second human check was made**: the 48 checked rows
shaped the clarified definition, so their agreement with the final labels is not an independent
measure of the relabelling (see §12).

The reference label is the final LLM label, replaced by Lujayn's label where she disagreed (in
practice only g0063).

**Final results** (297 labelled rows, of which 174 relevant; final labels with the human correction
applied; `reports/relevance_gold_eval.json`, GRU across seeds in `reports/gru_relevance_results.json`). The rule decisions are those at sampling time; the 11 Dec rule
change affects no row of this sample.

Rules and GRU are compared on three subsets, because the GRU was built for only part of the data. It
was trained to judge a text **on its own**: rows kept because their own text names the brand, rows the
rules rejected, and hard negatives. It never saw comments kept only because of their video, or app
reviews, whose label depends on context it does not get.

The rules are deterministic. The GRU was trained with 5 seeds (42–46, §10); its scores are the mean ±
sample standard deviation over the 5 models, except on the `own_text` subset, which gives only the saved
seed-42 model (from `eval_relevance.py`).

| Subset | Rows (relevant) | Rules P / R / F1 | GRU P / R / F1 (5 seeds) |
|---|---|---|---|
| All rows | 297 (174) | 0.926 / 0.937 / **0.931** | 0.835 ± 0.038 / 0.428 ± 0.028 / 0.565 ± 0.030 |
| `relevance_basis = own_text` | 49 (46) | 0.939 / 1.000 / 0.968 | 0.936 / 0.957 / 0.946 (seed 42) |
| Judged on own text (own text + rejected + hard negatives) | 176 (57) | 0.836 / 0.807 / **0.821** | 0.759 ± 0.050 / 0.810 ± 0.026 / 0.784 ± 0.037 |

Under the first definition (round-1 LLM labels, before the human check) the rules scored 0.653 / 0.913
/ 0.762 on all rows; the change comes almost entirely from the comment rows, as explained above.

* **All rows.** By source the rules reach F1 0.97 on YouTube (precision 0.95), 0.97 on app reviews and
  only 0.65 on Google News. Their 11 missed rows are all news: most are Arabic headlines that name the
  airline by a short form the rules do not accept on their own ("«الإمارات»", "القطرية", "«الاتحاد»"),
  and two are English reports of an incident on a Melbourne–Doha flight that do not name the airline. Their 13 false
  positives include sports events named after a sponsor (Grands Prix, Etihad Stadium), app reviews
  with no content ("Masha Allah", a name) and one spam comment. The GRU's low recall here is expected,
  not a fault of the model: it misses app reviews and video comments that refer to the airline only
  through their context, rows it was not designed for.
* **`own_text` rows only.** The rules kept all 49 by definition, so their recall is 1 by construction.
  3 of the 49 name the airline but are not about it: sporting events named after their title sponsor
  (e.g. "Emirates Airline Twenty20 Trophy" fixtures); the seed-42 GRU also wrongly keeps 3 rows and
  drops 2 relevant ones. This subset cannot really separate the two methods, because it contains no row the
  rules rejected.
* **Judged on own text** (the GRU's whole task). The rules have F1 0.821, the GRU 0.784 ± 0.037 over
  5 seeds (single seeds from 0.727 to 0.817). The GRU's recall is about the same as the rules' (0.810
  vs 0.807), its precision lower (0.759 vs 0.836). The rules' F1 is about one standard deviation above
  the GRU's mean and above each of the 5 seeds, though only just above the best (0.817); with 57
  relevant rows, one row moves F1 by about 1.5 points. The evaluation therefore does not show the GRU to be better than the rules on
  this task; if anything the rules are slightly ahead. On the 40 hard negatives in the set, the rules
  and the seed-42 GRU are both right on 85% (34 of 40).

## 9. HMM part-of-speech tagger (`smm/models/hmm_pos.py`)

**Why.** Topic analysis needs the nouns and noun phrases that say *what* people talk about
("business class", "cabin crew", "customer service"). A supervised hidden Markov model tags each word,
and the nouns and noun phrases are added to English mentions as `pos_nouns` and `pos_noun_phrases`.

**Model.** Hidden states are POS tags, observations are words. Written from scratch with numpy:
* *Training* counts tag → tag transitions (with START and END states) and tag → word emissions on the
  NLTK sample of the Penn Treebank (3,914 Wall Street Journal sentences, 94,084 tokens, traces removed).
  The 11 sentences that occur twice (e.g. "Who 's telling the truth ?") are kept once, then the 3,903
  sentences are split 80/10/10 by a seeded shuffle: 3,123 train, 390 dev, 390 test.
* *Smoothing:* add-k on transitions and emissions, so an unseen pair gets a small probability instead
  of zero; k is tuned on the dev set.
* *Unknown words:* words seen only once in training are replaced by a class: capitalised,
  all-capitals, number, hyphenated, or a suffix class (`-ing`, `-ed`, `-ly`, `-tion`, `-able`, `-er`, `-s`,
  punctuation). The model learns which tags each class has, so an unseen capitalised word is most likely a
  proper noun and an unseen word ending in "-ing" a verb form.
* *Decoding:* Viterbi in **log space** (sums of log-probabilities instead of products, which would
  underflow to 0 on long sentences), with back-pointers to recover the best tag sequence.
* *Tag set:* trained on the 45 fine Penn tags and mapped to the 12 universal tags afterwards. This was
  chosen on dev (96.6% against 95.2% when training on universal tags directly): the fine tags keep
  apart words the universal set merges (PRP "he" and PRP$ "my" are both PRON), which gives better
  transitions.
* *Social media text:* a "." is added to texts without final punctuation before tagging (Treebank
  sentences nearly always end with one; without it "crew were friendly" tagged "friendly" as "."), and
  curly apostrophes are normalised.

**Same split, train only.** All taggers get exactly the same sentences: the fine-tag and universal
versions of the corpus are split by the same seeded permutation, and `run_hmm.py` checks that each
split holds the same word sequences in both. Every model is fitted on the train split only: my HMM's
vocabulary, transition and emission counts, NLTK's tagger and the baseline's word → tag table. The dev
split is used only to choose the settings, the test split only to score. No test or dev sentence occurs
in train; a test checks this on the real split (`tests/test_hmm_pos.py`). (Before 11 Dec one test
sentence, "Who 's telling the truth ?", was also in train because the corpus repeats it; removing repeats
changed the split, and the numbers below are from the new one.)

**Results (test set, 390 sentences, 9,628 tokens; `reports/hmm_pos_results.json`).** A word is
*known* if it occurs (lower-cased) in the training sentences, otherwise *unknown* (out of vocabulary):
9,628 − 657 = 8,971 known and 657 unknown tokens (6.8%). The same definition is used for every tagger.

| Tagger | All words | Known words | Unknown words |
|---|---|---|---|
| **My HMM** (fine tags → universal, k = 1.0 / 0.001) | **96.74%** | **97.48%** | **86.61%** |
| My HMM trained on universal tags | 95.06% | 95.84% | 84.32% |
| My HMM, one `<unk>` symbol for all unknown words (ablation) | 94.92% | 96.80% | 69.25% |
| NLTK `HiddenMarkovModelTagger` (universal tags) | 92.02% | 96.02% | 37.44% |
| NLTK `HiddenMarkovModelTagger`, fine tags mapped | 92.98% | 95.98% | 52.05% |
| Most-frequent-tag baseline | 93.07% | 96.28% | 49.32% |

**Why mine scores higher.** Almost all of the gap is on unknown words. On known words all taggers are
close (96.0–97.5%): a word seen in training mostly has one usual tag, and even the baseline that ignores
context gets 96.3%. On unknown words my HMM gets 86.6% against NLTK's 37.4%, for two reasons:
1. *What the model knows about a new word.* NLTK's tagger smooths emissions with Lidstone (add 0.1)
   over the training vocabulary, so an unseen word gets almost the same tiny probability under every
   tag, and the tag is decided by the neighbouring tags alone. Of the 657 unknown test words, 98% are
   nouns, verbs, adjectives or numbers, but NLTK tags 213 of them as determiners (108), prepositions,
   pronouns, punctuation, conjunctions or particles: tags that never take new words.
   My HMM trains a real emission distribution for unknown words: words seen only once in training are
   replaced by an "unknown" symbol, so the model learns which tags new words actually take. The
   ablation shows this alone lifts unknown-word accuracy from 37% (NLTK) to 69%.
2. *The word's shape.* The unknown symbol is split into classes (capitalised, number, hyphenated,
   suffixes such as `-ing`, `-ed`, `-ly`, `-tion`), so an unseen capitalised word is guessed as a proper noun and
   an unseen word ending in "-ing" as a verb form: 69% → 87%.
On known words, the gain comes from training on the 45 fine Penn tags and mapping the result to the
universal tags (97.5% against 95.8% when trained on universal tags directly): fine tags keep apart
words the universal set merges (PRP "he" and PRP$ "my" are both PRON), which makes the tag-to-tag
transitions more informative. Trained on universal tags, my HMM is about level with NLTK on known words
(95.8% vs 96.0%), so the two implementations are comparable when given the same information.

On the mentions, 94% of English rows get at least one noun and 73% at least one noun phrase. The most
frequent phrases are "first class", "business class", "premium economy", "best airline", "customer
service", "cabin crew" and "worst app", and for Etihad also "premier league" and "man city" (its
sponsorship of Manchester City). Retraining on the new split changed the nouns of 20% of English rows
(mostly one word more or less), a sign of how much a tagger trained on news varies on social-media text.

**Limits.** Trained on 1980s financial news, not social media: words like "app" or "lol" and missing
capital letters hurt it (the domain gap). Arabic is not covered: NLTK has no Arabic tagged corpus, and
Arabic words must first be segmented (article + noun + pronoun are written as one word), so Arabic rows
get empty POS columns.

## 10. GRU relevance classifier (`smm/models/gru_relevance.py`)

**Task.** Given a brand and a text, is the text about the airline (1) or not (0)? The rules are word
lists; a GRU can learn from context, e.g. that "Emirates" next to "Arsenal" or "stadium" is not the
airline.

**Data.** 7,702 rows (13 Dec data) whose label comes from the text itself: kept rows whose own text names the brand
(`relevance_basis = own_text`, label 1), rows the rules rejected (label 0) and the hard negatives
(true labels). Comments kept only because of their video, and app reviews, are left out: their label
depends on context the model cannot see. Splits are the leakage-safe ones; the gold rows and their
groups are removed from val. Each text starts with a brand marker token (`<brand_etihad>`), because the
same text can be about one brand and not another. Before training, the data was checked for size: 4,226
positive rows (4,221 own-text kept rows and 5 hard negatives that are really about the airline) and
3,476 negatives (2,395 rejected rows, 1,081 hard negatives), above the 1,000 / 200 minimum agreed in
advance. Train has 6,053 rows, val 626 and test 1,023.

**Model.** Embedding (64) → one bidirectional GRU layer (64 per direction) → the final hidden states of
both directions (128) → dropout 0.3 → linear → one logit; 566,721 parameters (the vocabulary is built on train). Padding is skipped with
`pack_padded_sequence`. Training: binary cross-entropy with a positive-class weight (negatives :
positives in train), Adam (learning rate 0.001), batches of 64, at most 15 epochs, early stopping on
validation F1 with patience 3. Fixed seeds and deterministic algorithms: two runs with the same seed
give the same weights. The model is trained with **5 seeds (42–46)**; the seed-42 model is saved and
used by `eval_relevance.py`, and every score below is also given as mean ± sample std over the 5
(best epoch 7.8 ± 2.2). About 1 minute per seed on a laptop CPU.

**Baselines.** A *context-only* baseline predicts the majority label of the row's brand × source ×
language without reading the text; a *keyword* baseline predicts 1 when the text contains the brand
word (`emirates`, `etihad`, `qatar`).

**Results (test split, 1,023 rows; `reports/gru_relevance_results.json`).** These are scored
against the **rule labels**, so they measure how well the GRU reproduces the rules from the text; the
evaluation set above measures them against independent labels.

Over 5 seeds the GRU's test F1 is **0.970 ± 0.002** (precision 0.971 ± 0.004, recall 0.969 ± 0.005).
The breakdown is for the saved seed-42 model:

| F1 (positive = about the airline) | GRU (seed 42) | Context baseline | Keyword baseline |
|---|---|---|---|
| Overall (1,023 rows) | **0.972** | 0.861 | 0.877 |
| YouTube (460) | **0.973** | 0.963 | 0.955 |
| Google News (367) | **0.980** | 0.355 | 0.665 |
| NewsAPI (32) | 0.714 | 0.560 | **0.957** |
| Google Play (109) | 0.981 | 1.000 | 0.995 |
| App Store (55) | 0.991 | 1.000 | 1.000 |
| English (861) | **0.975** | 0.899 | 0.916 |
| Arabic (162) | **0.948** | 0.162 | 0.606 |

The GRU's advantage is on news and Arabic text, where the brand word is ambiguous; app reviews are
almost all positive, so any method scores high there. NewsAPI has only a few test rows, so its score is
unreliable.

On the **193 test hard negatives (true labels)**, the GRU is right on **92.1% ± 1.5%** of rows over 5
seeds (89.6% to 93.8%) and the rules on 94.3%: the seed-42 GRU wrongly keeps 14 texts and the rules 11,
many of them Arsenal comments that use "the Emirates" for the stadium.

**Stability.** Single runs differ: earlier single-seed runs on smaller data gave hard-negative accuracy
from 91.2% to 95.9%, and on the evaluation set the judged-on-own-text F1 ranges from 0.727 to 0.817
across the 5 seeds. Test F1 against the rule labels is stable (± 0.002); the scores against true labels,
on small sets, are not. This is why the results are given as mean ± std over seeds.

**Limits.** Labels for training are mostly the rules' own decisions, so the GRU can at best copy the
rules, including their mistakes; on the evaluation set, on the rows it was built for, it does not beat
the rules (F1 0.784 ± 0.037 vs 0.821, section 8), and it is not meant for app reviews or context-only
comments. The model is small and trained on 6,053 rows; Arabic has fewer examples.

## 11. Ethics and data use

* **Public data only, through official or public interfaces:** the YouTube Data API (under the
  YouTube API Services Terms), Apple's public review feed, Google Play's public review pages, Google
  News RSS and NewsAPI. No logins, private groups or paywalled content. Reddit (new apps need approval)
  and X (paid API) were not used.
* **Data minimisation:** only the fields needed for the analysis are stored. Real user names stay on
  the collecting laptop (`data/raw/`, never committed); every shared file has a salted hash instead,
  and `@handles` inside texts are masked. API keys and the salt live in `.env`, which is never
  committed.
* **Pseudonymised, not anonymous:** a quoted comment can still be found online. The report should
  quote short texts only where needed and name no private individuals; the repository stays private.
* **Purpose:** academic analysis of brands, not profiling of individuals. No analysis per author is
  reported.
* **Labelled datasets:** Skytrax reviews are released under CC0 and cited. App-review labels come from
  the reviewers' own stars.
* **Bias:** the data over-represents YouTube audiences of flight-review channels and English
  speakers, so it is not a sample of all customers (section 12).

## 12. Limitations and future work

* The splits are by video and story, so test scores measure performance on new videos and stories; but
  test videos come from the same searches and period as train videos, so performance on future topics
  may be lower.
* The relevance evaluation set is labelled by an LLM, and only 50 of its 300 rows were checked by a
  human. That check (72.9% agreement, kappa 0.485) measured the **first** labels; it led to the
  clarified definition and the relabelling of all 300 rows, and **no second human check was made of
  the final labels**. Their error rate is therefore not measured: the 47-of-48 match with the checked
  rows is not independent, because those rows shaped the new definition. A fresh random sample checked
  by a human (or a second annotator) would be needed to estimate it.
* Under the revised definition, YouTube comments are labelled mostly by their video, so the gold set
  says little about how well the rules (or the GRU) judge individual comments; the high YouTube
  precision is mainly a measure of video selection.
* The `low_content` flag is rule-based (word lists and a length limit) and was checked by hand on a
  sample only; it will miss some empty comments and flag a few short ones that do carry an opinion.
* The LLM labeller is the same assistant that designed the relevance rules (the new phrases, the ignore
  phrases and the hard negatives), so it is **not fully independent of them**: it may share the rules'
  view of what counts as "about the airline", which would make the rules look better than they are.
  The labelling guide fixed the definitions before labelling, and the labeller did not see the rule
  decisions, but this does not remove the shared bias. A second human annotator would.
* The HMM is trained on newspaper English and covers English only.
* X/Twitter is not covered (paid API), and Reddit needs approval, so social conversation comes from YouTube comments and app reviews only.
* Share of voice covers YouTube, app stores and news only, and two competitors. Views are dominated by
  a few viral videos (one Qatar Airways Short has 140 million views), so views share moves a lot from day to day.
* News text is mostly headlines: Google News RSS has no article body, and the free NewsAPI plan (100 results per search, English only in practice)
  adds only about one relevant article with a description per run.
* Arabic customer opinion is scarce in every free source: the Emirates app has only about 50 usable Arabic reviews since 2025
  (Google Play and App Store together), against more than 2,000 English ones.
* App reviews are about the app (booking, check-in, Skywards) as well as the airline, and their ratings are
  polarised: of the 6,573 labelled reviews of the three apps since 2025, 52% have 1-2 stars, 44% 4-5 stars
  and only 4% 3 stars, so a neutral class is hard to learn from them.
* YouTube comments come mostly from fans of flight-review channels and lean positive. Search by
  relevance favours popular videos, and the API returns at most 5 replies per comment, so long
  arguments are only partly captured.
* The labelled Skytrax set is English only and from 2013-2015, so it measures the sentiment model on
  English airline reviews. Its long, written reviews are also easier than short YouTube comments, so
  real accuracy on the monitoring data will likely be lower. The app-review set adds 366 Arabic
  reviews, but with weak (star) labels.
* Duplicate detection is exact after normalization; near-duplicates (minor edits) could be caught
  with MinHash or embedding similarity.
* Dialectal Arabic (Gulf or Egyptian) is normalized only at the spelling level; there is no dialect-specific stemming.
* The stopword-profile method assumes Latin-script text is English unless another language clearly
  wins, which matches this project's scope (Arabic and English).

## 13. References

* Bird, S., Klein, E. & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly. (NLTK, used
  for the Treebank sample and the comparison tagger.)
* Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H. & Bengio, Y. (2014).
  Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP*.
  (The GRU.)
* Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological
  Measurement*, 20(1), 37–46.
* Jurafsky, D. & Martin, J. H. (2024). *Speech and Language Processing* (3rd ed. draft), chapter on sequence labelling
  (HMM part-of-speech tagging and the Viterbi algorithm).
* Marcus, M., Santorini, B. & Marcinkiewicz, M. A. (1993). Building a large annotated corpus of English:
  the Penn Treebank. *Computational Linguistics*, 19(2), 313–330.
* Petrov, S., Das, D. & McDonald, R. (2012). A universal part-of-speech tagset. *LREC*.
* Paszke, A. et al. (2019). PyTorch: an imperative style, high-performance deep learning library.
  *NeurIPS*.
* Hunter, J. D. (2007). Matplotlib: a 2D graphics environment. *Computing in Science & Engineering*,
  9(3), 90–95.
* Skytrax User Reviews Dataset (Quan Nguyen, 2015), https://github.com/quankiquanki/skytrax-reviews-dataset,
  CC0. Reviews from airlinequality.com.
* Libraries used in collection and preprocessing: `requests`, `feedparser`, `google-play-scraper`,
  `langdetect`, `pandas`, `python-dotenv`, `truststore`, `praw` (Reddit, turned off) and `pytest` (see
  `requirements.txt`); for the models: `torch`, `nltk`, `numpy`, `matplotlib` (`requirements-models.txt`).
