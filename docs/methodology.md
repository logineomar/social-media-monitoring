# Data Collection and Text Preprocessing: Methodology

## 1. Data sources

| Source | Access method | What we collect | Limits |
|---|---|---|---|
| YouTube | **YouTube Data API v3** over REST | The most relevant videos per keyword published since 2025 with their view/like/comment counts, up to 300 comments each, and up to 5 replies per comment | 10,000 quota units per day (one search costs 100 units) |
| App reviews | Apple's public **customer-reviews feed** and the **google-play-scraper** library (no keys) | Reviews of the Emirates app with their 1-5 star rating: App Store in AE, SA, EG, GB and US; Google Play in Arabic and English | App Store: 500 most recent reviews per country. Google Play ignores the country, so one locale per language is enough |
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
   search. These are what share of voice is measured on (section 5).
6. Collection runs **daily** (Windows Task Scheduler, `scripts/run_daily.ps1`, 21:00), followed by
   preprocessing. Each run adds new raw files; preprocessing merges all runs and removes repeats, so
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

`python -m pytest -v` runs 109 tests in under 5 seconds, with no internet needed:

* **Cleaning functions:** URLs, emojis (6 emoji types), HTML, Markdown, mentions, hashtags, invisible
  characters, non-string input, and preservation of Arabic text.
* **Normalization:** each Arabic rule separately, and the same word in different spellings → the same output.
* **Language detection:** Arabic, English, mixed, Persian, French, Spanish, German, empty input,
  real headlines, and determinism.
* **Duplicate check:** same id, same text with a different case or punctuation, Arabic spelling variants,
  the earliest copy kept, and no duplicates remaining after deduplication.
* **Pipeline:** `input = output + removed` for every reason, plus the expected output columns.
* **Collectors:** fake Reddit, YouTube, RSS, NewsAPI, App Store and Google Play responses check the
  conversion to the common schema, including video statistics, replies, the `is_creator` flag, the
  Arabic search locale and the conversion of Google Play times to UTC.
* **Statistics:** counts per source, language and date range.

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

## 6. Limitations and future work

* X/Twitter is not covered (paid API), and Reddit needs approval, so social conversation comes from YouTube comments and app reviews only.
* Share of voice covers YouTube, app stores and news only, and two competitors. Views are dominated by
  a few viral videos (one Qatar Airways Short has 140 million views), so views share moves a lot from day to day.
* News text is mostly headlines: Google News RSS has no article body, and the free NewsAPI plan (100 results per search, English only in practice)
  adds only about one relevant article with a description per run.
* Arabic customer opinion is scarce in every free source: the Emirates app has only about 50 usable Arabic reviews since 2025
  (Google Play and App Store together), against more than 2,000 English ones.
* App reviews are about the app (booking, check-in, Skywards) as well as the airline, and their ratings are skewed
  positive (about 73% are 5 stars).
* YouTube comments come mostly from fans of flight-review channels and lean positive. Search by
  relevance favours popular videos, and the API returns at most 5 replies per comment, so long
  arguments are only partly captured.
* The labelled Skytrax set is English only and from 2013-2015, so it measures the sentiment model on
  English airline reviews; there is no labelled Arabic test set. Its long, written reviews are also
  easier than short YouTube comments, so real accuracy on the monitoring data will likely be lower.
* Duplicate detection is exact after normalization; near-duplicates (minor edits) could be caught
  with MinHash or embedding similarity.
* Dialectal Arabic (Gulf or Egyptian) is normalized only at the spelling level; there is no dialect-specific stemming.
* The stopword-profile method assumes Latin-script text is English unless another language clearly
  wins, which matches this project's scope (Arabic and English).
