# Social Media Monitoring: Data Collection & Preprocessing

Part 1 of the NLP project (owner: **Lujayn**). This part collects brand mentions from
YouTube and news. It then cleans them and hands a single tidy dataset to the topic
analysis (MT) and sentiment analysis (MI) parts.

```
collect.py  ──►  data/raw/*.jsonl  ──►  preprocess.py  ──►  data/processed/mentions.csv / .jsonl
                                                       └──►  reports/stats.md, preprocessing_report.json
```

## 1. Setup (Windows)

```powershell
git clone https://github.com/logineomar/social-media-monitoring.git
cd social-media-monitoring
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # then paste your API keys into .env
```

| Source | Key needed? | How to get it |
|---|---|---|
| Google News RSS | No | Works right away |
| YouTube Data API v3 | Yes, free | console.cloud.google.com → new project → enable *YouTube Data API v3* → Credentials → *API key* |
| NewsAPI | Optional, free | newsapi.org/register |
| Reddit | **Off** | Since 2025 Reddit only allows new API apps after approval. See "Reddit (turned off)" below |
| X (Twitter) | Skipped | The API is paid |

Only `YOUTUBE_API_KEY` is needed; leave the `REDDIT_*` lines in `.env` empty. A source whose key is
missing is skipped with a warning, and the other sources still run.

**Reddit (turned off).** Since 2025 Reddit requires an approved request (Responsible Builder Policy)
before a new Data API app can be created, and approval is aimed mainly at moderation tools. The
collector (`smm/collectors/reddit.py`) is written and tested, so if access is granted later: put the
client id and secret in `.env`, set `"reddit": {"enabled": true}` in `config.json`, and run
`python collect.py --sources reddit`.

**SSL error (`CERTIFICATE_VERIFY_FAILED`)?** This usually happens on Windows when antivirus or a proxy
inspects HTTPS traffic. The project includes `truststore`, which makes Python use the Windows
certificate store, so a fresh `pip install -r requirements.txt` fixes it.

## 2. Choose the brand

The project monitors **Emirates (the airline)**. The settings are in `config.json`:

```json
"brand": "Emirates",
"keywords": ["Emirates airline", "Fly Emirates", "طيران الإمارات"]
```

`keywords` are the search terms sent to each source. "Emirates" on its own is too ambiguous: it also means
the country, the bank (Emirates NBD) and Arsenal's stadium. Other settings under `preprocessing`:

| Setting | What it does |
|---|---|
| `relevance.must_contain_any` | A mention is kept only if it names the brand (whole-word match after normalization) |
| `relevance.exclude_if_contains` | ...and doesn't contain an unrelated phrase such as `emirates stadium` or `team emirates` |
| `min_date` | Drops mentions older than this date (news search also returns articles from years ago) |
| `brand_stopwords` | Brand-name words removed from `tokens_nostop` (they appear in every mention, so they don't help topics) |
| `keep_languages`, `min_tokens` | Language filter and minimum length |

To monitor a different brand, change `brand`, `keywords`, `relevance` and `brand_stopwords`.

## 3. Run

```powershell
python collect.py                 # YouTube + news (or only one: --sources youtube)
python preprocess.py              # cleans everything in data/raw/
python -m pytest -v               # run the tests
```

Each run of `collect.py` writes new timestamped files, and `preprocess.py` merges them and removes
duplicates. Run collection on several days to build a time series.

## 4. Output for teammates: `data/processed/mentions.csv`

**The cleaned dataset is in the repository** (`data/processed/mentions.csv` and `.jsonl`). Run `git pull`
to get the latest version after each collection. The raw files in `data/raw/` stay local.

**Keep this repository private:** the dataset contains YouTube usernames and comments.

| Column | Meaning | Who uses it |
|---|---|---|
| `id`, `source`, `kind` | unique id; `youtube` / `news_rss` / `newsapi`; `comment` / `video` / `article` | all |
| `channel` | YouTube channel or news outlet: **where** the audience talks | MT (platform stats) |
| `created_at` | post time, ISO-8601 UTC | MT (activity by time), MI (spike alerts) |
| `engagement` | upvotes or likes (always 0 for news) | MT |
| `author`, `url`, `title`, `keyword`, `brand` | metadata; `keyword` is the search term that found the mention | all |
| `collected_at` | when we downloaded it (UTC) | reference |
| `extra` | source-specific fields as JSON, e.g. `parent_video_id` for YouTube comments | reference |
| `text_raw` | original text, exactly as collected | reference |
| `text_sentiment` | only links, HTML and @users removed; **emojis, punctuation, case and every word kept** | **MI: sentiment model input.** Feed it straight to the transformer, which has its own tokenizer |
| `text_clean` | like `text_sentiment` but emojis also removed | **MT: NER and BERTopic input** (NER needs capital letters) |
| `text_norm` | `text_clean` lower-cased, with Arabic normalized (أ/إ/آ→ا, ة→ه, ى→ي, no diacritics or elongation) | MT (keyword search and counts) |
| `tokens` | all word tokens (space-separated in the CSV, a list in the JSONL) | MT |
| `tokens_nostop` | tokens without stopwords, numbers or `brand_stopwords` | **MT: LDA and keyword extraction** (BERTopic works better on `text_clean`). **Not for sentiment:** stopword removal deletes words like "not" |
| `n_tokens` | number of tokens | stats |
| `lang` | `ar`, `en` or `mixed` | MI (choose the model), MT |

The CSV is saved as UTF-8 with a BOM, so Arabic displays correctly in Excel. To load it in Python:
`pd.read_csv("data/processed/mentions.csv")`.

## 5. Project layout

```
smm/collectors/      reddit.py, youtube.py, news.py   (one file per source)
smm/preprocessing/   cleaning.py → language.py → normalize.py → tokenize.py → dedup.py
                     pipeline.py runs them in order, plus the date and relevance filters
smm/stats.py         counts per source, language, channel and keyword
tests/               88 unit tests (no internet or API keys needed)
docs/methodology.md  data sources, collection method and preprocessing steps (for the report)
reports/stats.md     counts per source, language and channel from the latest preprocess.py run
```
