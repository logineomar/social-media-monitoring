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
comments provide the customer-opinion data that Reddit would have added.

Every source is searched with each brand keyword in both Arabic and English. Google News is
queried in two locales, `en-US` and `ar-SA`, to reach both audiences.

## 2. Collection method

1. `config.json` defines the brand, its keywords and the limits for each source. API keys live in
   `.env` and are never committed.
2. Each collector turns the source's own response into one common **Mention** record
   (`smm/schema.py`): id, source, kind, channel, author, text, url, created_at (UTC), engagement.
   Later stages therefore don't need to know which platform a mention came from.
3. Each run saves one timestamped JSON Lines file per source in `data/raw/`. The raw data is never
   modified, so preprocessing can be re-run at any time.
4. Failures are isolated. A missing key or an API error skips that one source, and the run continues.

## 3. Preprocessing pipeline (`smm/preprocessing/pipeline.py`)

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
| 9 | Relevance filter | The normalized text must contain a brand name as a **whole word** (`emirates`, `طيران الإمارات`, `إيميريتس`...) and none of the excluded phrases (`team emirates`, `emirates stadium`, `emirates nbd`...). A **YouTube comment** is also kept when the video it belongs to passes this check | "UAE Team Emirates wins stage" → removed; "the crew were so friendly" under an Emirates review → kept |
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

## 4. Testing

`python -m pytest -v` runs 88 tests in under 1 second, with no internet needed:

* **Cleaning functions:** URLs, emojis (6 emoji types), HTML, Markdown, mentions, hashtags, invisible
  characters, non-string input, and preservation of Arabic text.
* **Normalization:** each Arabic rule separately, and the same word in different spellings → the same output.
* **Language detection:** Arabic, English, mixed, Persian, French, Spanish, German, empty input,
  real headlines, and determinism.
* **Duplicate check:** same id, same text with a different case or punctuation, Arabic spelling variants,
  the earliest copy kept, and no duplicates remaining after deduplication.
* **Pipeline:** `input = output + removed` for every reason, plus the expected output columns.
* **Collectors:** fake Reddit, YouTube, RSS and NewsAPI responses check the conversion to the common schema.
* **Statistics:** counts per source, language and date range.

Mention counts for each source are written to `reports/stats.md` on every `preprocess.py` run.

## 5. Results (6 Dec 2026, brand "Emirates")

| Step | Count |
|---|---|
| Raw mentions collected | 3,362 (2,958 YouTube, 404 Google News) |
| Removed: duplicate id (same video or comment found by two keywords) | 789 |
| Removed: empty after cleaning | 63 |
| Removed: fewer than 2 tokens | 108 |
| Removed: other language | 75 |
| Removed: older than 2025-01-01 | 94 |
| Removed: not about the airline | 181 |
| Removed: duplicate text | 40 |
| **Clean mentions** | **2,012** (1,748 English, 264 Arabic) |

By source: 1,727 YouTube comments, 34 YouTube videos and 251 news articles. Reddit is not used
(see section 1). See `reports/stats.md` for the latest run.

## 6. Limitations and future work

* X/Twitter is not covered (paid API), and Reddit needs approval, so social conversation comes from YouTube comments and app reviews only.
* News text is mostly headlines: Google News RSS has no article body, and the free NewsAPI plan (100 results per search, English only in practice)
  adds only about one relevant article with a description per run.
* Arabic customer opinion is scarce in every free source: the Emirates app has only about 50 usable Arabic reviews since 2025
  (Google Play and App Store together), against more than 2,000 English ones.
* App reviews are about the app (booking, check-in, Skywards) as well as the airline, and their ratings are skewed
  positive (about 73% are 5 stars).
* Duplicate detection is exact after normalization; near-duplicates (minor edits) could be caught
  with MinHash or embedding similarity.
* Dialectal Arabic (Gulf or Egyptian) is normalized only at the spelling level; there is no dialect-specific stemming.
* The stopword-profile method assumes Latin-script text is English unless another language clearly
  wins, which matches this project's scope (Arabic and English).
