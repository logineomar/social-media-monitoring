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

## 6. Part 2: audience and topic analysis (owner: MT)

Reads `data/processed/mentions.jsonl` and finds **where and when** the audience talks about the brand,
**what** it talks about (topics, keywords) and **which** products, places, people and organizations it names.
Methodology and evaluation: [docs/analysis_methodology.md](docs/analysis_methodology.md).

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, before requirements.txt
pip install -r requirements.txt
python analyze.py             # about 15 min on a laptop CPU the first time (downloads ~1.5 GB of models)
python analyze.py --skip-ner  # faster; embeddings and NER output are cached in .cache/ and reused
python evaluate.py            # scores the manual checks once the validation sheets are filled in
```

| Output | Contents |
|---|---|
| `reports/analysis/analysis_report.md` | recommendations, audience statistics, topics, keywords, entities, coherence |
| `reports/analysis/figures/*.png` | charts for the report and slides |
| `reports/analysis/html/*.html` | interactive BERTopic charts (topic map, words per topic, hierarchy) |
| `reports/analysis/tables/*.csv` | every table in the report |
| `reports/analysis/validation/*.csv` | sheets for the manual topic check and the NER test set |
| `data/processed/mentions_analysis.csv` | per mention: topic, keywords, entities (join on `id`) |

**Manual checks** (needed for the evaluation):
1. `topic_validation_sheet.csv`: write `y` or `n` in `fits_topic` for each row.
2. `ner_validation_sheet.csv`: write every entity in `gold_entities` as `Dubai | LOC ; Tim Clark | PER ; A380 | PRODUCT`
   (types PER, ORG, LOC, PRODUCT), or `-` if there are none. Don't look at the model's output while doing this.
3. Run `python evaluate.py`, which writes `reports/analysis/evaluation.md`.

The sheets are never overwritten by `analyze.py` (unless `--new-sheets` is passed), so labels are not lost.

Settings are under `"analysis"` in `config.json`: models, minimum topic size, train/test split, product aliases,
entities to ignore, and how many hours after a video's upload to skip in timing statistics.
