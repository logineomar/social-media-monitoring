# Social Media Monitoring: Data Collection & Preprocessing

Part 1 of the NLP project (owner: **Lujayn**). This part collects brand mentions from
Reddit, YouTube and news. It then cleans them and hands a single tidy dataset to the topic
analysis (MT) and sentiment analysis (MI) parts.

```
collect.py  ──►  data/raw/*.jsonl  ──►  preprocess.py  ──►  data/processed/mentions.csv / .jsonl
                                                       └──►  reports/stats.md, preprocessing_report.json
```

## 1. Setup (Windows)

```powershell
cd social-media-monitoring
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # then paste your API keys into .env
```

| Source | Key needed? | How to get it |
|---|---|---|
| Google News RSS | No | Works right away |
| Reddit (PRAW) | Yes, free | reddit.com/prefs/apps → *create app* → type **script** → copy the client id (under the app name) and the secret |
| YouTube Data API v3 | Yes, free | console.cloud.google.com → new project → enable *YouTube Data API v3* → Credentials → *API key* |
| NewsAPI | Optional, free | newsapi.org/register |
| X (Twitter) | Skipped | The API is paid |

A source whose key is missing is skipped with a warning, and the other sources still run.

## 2. Choose the brand

The project monitors **Emirates (the airline)**. The settings are in `config.json`:

```json
"brand": "Emirates",
"keywords": ["Emirates airline", "Fly Emirates", "طيران الإمارات"]
```

`keywords` are the search terms sent to each source. "Emirates" on its own is too ambiguous: it also means
the country, the bank (Emirates NBD) and Arsenal's stadium. Under `preprocessing.relevance`, a mention is
kept only if it names the brand (`must_contain_any`) and doesn't contain an unrelated phrase
(`exclude_if_contains`). `min_date` drops old articles. To monitor a different brand, change these four settings.

## 3. Run

```powershell
python collect.py                 # all sources (or: --sources news reddit)
python preprocess.py              # cleans everything in data/raw/
python -m pytest -v               # run the tests
```

Each run of `collect.py` writes new timestamped files, and `preprocess.py` merges them and removes
duplicates. Run collection on several days to build a time series.

## 4. Output for teammates: `data/processed/mentions.csv`

| Column | Meaning | Who uses it |
|---|---|---|
| `id`, `source`, `kind` | unique id; `reddit` / `youtube` / `news_rss` / `newsapi`; `post` / `comment` / `video` / `article` | all |
| `channel` | subreddit, YouTube channel or news outlet: **where** the audience talks | MT (platform stats) |
| `created_at` | post time, ISO-8601 UTC | MT (activity by time), MI (spike alerts) |
| `engagement` | upvotes or likes | MT |
| `author`, `url`, `title`, `keyword`, `brand` | metadata | all |
| `text_raw` | original text | reference |
| `text_clean` | links, HTML, @users and emojis removed; **case and punctuation kept** | **MI: feed this to the sentiment model** |
| `text_norm` | `text_clean` lower-cased, with Arabic normalized | MT (NER, keywords) |
| `tokens` | all word tokens (space-separated in the CSV, a list in the JSONL) | MT |
| `tokens_nostop` | tokens without stopwords, numbers or the brand name | **MT: LDA / BERTopic / keywords** |
| `lang` | `ar`, `en` or `mixed` | MI (choose the model), MT |

The CSV is saved as UTF-8 with a BOM, so Arabic displays correctly in Excel. To load it in Python:
`pd.read_csv("data/processed/mentions.csv")`.

## 5. Project layout

```
smm/collectors/      reddit.py, youtube.py, news.py   (one file per source)
smm/preprocessing/   cleaning.py → language.py → normalize.py → tokenize.py → dedup.py
                     pipeline.py runs them in order
smm/stats.py         counts per source, language, channel and keyword
tests/               85 unit tests (no internet or API keys needed)
docs/methodology.md  data sources, collection method and preprocessing steps (for the report)
```
