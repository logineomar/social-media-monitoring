# Data Collection and Text Preprocessing: Methodology

## 1. Data sources

| Source | Access method | What we collect | Limits |
|---|---|---|---|
| Reddit | Official API via **PRAW** (read-only) | Posts that contain the brand name (exact-phrase search) plus their top comments | About 100 requests per minute; search returns up to about 1000 results |
| YouTube | **YouTube Data API v3** over REST | Videos that match the brand (title and description) plus their comments | 10,000 quota units per day (one search costs 100 units) |
| News | **Google News RSS** (no key), any extra RSS feeds, and optional **NewsAPI** | Headlines and summaries from Arabic and English outlets | RSS returns up to 100 items per query; the free NewsAPI plan covers about the last month |
| X / Twitter | Not used | n/a | The API is paid |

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
| 9 | Relevance filter | The normalized text must contain a brand name as a **whole word** (`emirates`, `طيران الإمارات`, `إيميريتس`...) and none of the excluded phrases (`team emirates`, `emirates stadium`, `emirates nbd`...) | "UAE Team Emirates wins stage" → removed |
| 10 | Remove duplicate text | A fingerprint (SHA-1) of the normalized text without punctuation or spaces catches reposts and syndicated headlines; the earliest copy is kept | |

**Design decision:** two cleaned text columns are produced. `text_clean` keeps case and
punctuation because transformer sentiment models use them ("GREAT!!!" is stronger than "great").
`text_norm` and the token columns are aggressively normalized for topic modeling and keyword counts.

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

## 4. Testing

`python -m pytest -v` runs 85 tests in under 1 second, with no internet needed:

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

## 5. First results (news only, 6 Dec 2026, brand "Emirates")

| Step | Count |
|---|---|
| Raw mentions collected (Google News, 3 keywords × en-US / ar-SA) | 404 |
| Removed: duplicate id | 4 |
| Removed: older than 2025-01-01 | 94 |
| Removed: not about the airline | 49 |
| Removed: duplicate text | 6 |
| **Clean mentions** | **251** (155 English, 96 Arabic) |

*Update this table after adding the Reddit and YouTube keys (see `reports/stats.md`).*

## 6. Limitations and future work

* X/Twitter is not covered (paid API), so social conversation is limited to Reddit and YouTube.
* Duplicate detection is exact after normalization; near-duplicates (minor edits) could be caught
  with MinHash or embedding similarity.
* Dialectal Arabic (Gulf or Egyptian) is normalized only at the spelling level; there is no dialect-specific stemming.
* The stopword-profile method assumes Latin-script text is English unless another language clearly
  wins, which matches this project's scope (Arabic and English).
