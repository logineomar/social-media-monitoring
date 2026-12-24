# Social Media Monitoring: Data Collection & Preprocessing

Part 1 of the NLP project (owner: **Lujayn**). This part collects brand mentions from
YouTube and news. It then cleans them and hands a single tidy dataset to the topic
analysis (MT) and sentiment analysis (MI) parts.

```
collect.py  ──►  data/raw/*.jsonl  ──►  preprocess.py  ──►  data/processed/mentions.csv / .jsonl, rejected.csv
                                                       └──►  reports/stats.md, preprocessing_report.json
data/processed + data/labelled  ──►  scripts/build_model_data.py  ──►  data/model_ready/<name>/   (for the models)
```

Part 1 also contains two of the course's models: an **HMM part-of-speech tagger** (nouns and noun
phrases for topic analysis) and a **GRU relevance classifier** (is a text really about the airline?).
Every file and column is described in [docs/data_dictionary.md](docs/data_dictionary.md); the method,
results and references are in [docs/methodology.md](docs/methodology.md).

## 1. Setup (Windows)

```powershell
git clone https://github.com/logineomar/social-media-monitoring.git
cd social-media-monitoring
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # then paste your API keys into .env
```

For the models and figures (HMM, GRU, model-ready data, EDA), also install CPU-only PyTorch, NLTK and
matplotlib (about 200 MB; see `requirements-models.txt`):

```powershell
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements-models.txt
.venv\Scripts\python -m nltk.downloader treebank universal_tagset
```

### Author salt

`preprocess.py` replaces every author name with a salted hash (`author_hash`), so `.env` needs a secret
`AUTHOR_SALT`. Generate it **once**, on the computer that runs the collection, and never change it (every
hash would change) or commit it:

```powershell
.venv\Scripts\python -c "import secrets; open('.env','a').write('\nAUTHOR_SALT='+secrets.token_hex(32)+'\n')"
```

`preprocess.py` stops with this command in its error message if the salt is missing or shorter than 16
characters. Teammates who only use the committed data don't need a salt.

| Source | Key needed? | How to get it |
|---|---|---|
| Google News RSS | No | Works right away |
| App Store and Google Play reviews | No | Works right away |
| YouTube Data API v3 | Yes, free | console.cloud.google.com → new project → enable *YouTube Data API v3* → Credentials → *API key* |
| NewsAPI | Optional, free | newsapi.org/register. Adds article descriptions, but the free plan returns at most 100 results per search, has almost no Arabic sources, and only about 1 in 8 of its results is about the airline |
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

`keywords` are the search terms sent to each source. `youtube.extra_keywords` are extra YouTube-only
searches (Arabic review phrases), and Arabic-script keywords are searched with `youtube.arabic_locale`
(`relevanceLanguage=ar`, `regionCode=AE`) to reach more Arabic-speaking viewers. "Emirates" on its own is too ambiguous: it also means
the country, the bank (Emirates NBD) and Arsenal's stadium. Other settings under `preprocessing`:

| Setting | What it does |
|---|---|
| `relevance.must_contain_any` | A mention is kept only if it names the brand (whole-word match after normalization) |
| `relevance.exclude_if_contains` | ...and doesn't contain an unrelated phrase such as `emirates stadium` or `team emirates` |
| `relevance.ignore_phrases` | Phrases removed before the brand check, without rejecting the text: `united arab emirates`, `emirates id`, `mall of the emirates`... (methodology §8) |
| `min_date` | Drops mentions older than this date (news search also returns articles from years ago) |
| `brand_stopwords` | Brand-name words removed from `tokens_nostop` (they appear in every mention, so they don't help topics) |
| `keep_languages`, `min_tokens` | Language filter and minimum length |

To monitor a different brand, change `brand`, `keywords`, `relevance` and `brand_stopwords`.

**Competitors.** `competitors` in `config.json` lists the brands Emirates is compared with:
**Qatar Airways** and **Etihad**. Each entry has the same settings as the main brand (`keywords`,
`youtube_extra_keywords`, `relevance`, `brand_stopwords`, `app_store_id`, `google_play_id`). Every brand
is collected with the same sources and limits, and the same number of searches (3 keywords + 2 Arabic
YouTube phrases), so the numbers can be compared. Etihad needs extra exclusions because the name
is also Man City's stadium, Etihad Rail and Al-Ittihad club (`ملعب الاتحاد`, `نادي الاتحاد`).

## 3. Run

```powershell
python collect.py                 # all sources, all brands (or: --sources youtube, --brands Emirates)
python preprocess.py              # cleans everything in data/raw/ (adds POS columns if models/hmm_pos exists)
python -m pytest -q               # run the tests (256)
```

Everything else, in order (each step reads the output of the steps above it):

| Command | What it makes |
|---|---|
| `python prepare_skytrax.py` | `data/labelled/skytrax_reviews.csv` (downloads the data once) |
| `python scripts/build_appstore_labels.py` | `data/labelled/appstore_reviews_labelled.csv`, `reports/appstore_labels.json` |
| `python scripts/collect_hard_negatives.py collect` then `... build` | one-off: `data/labelled/relevance_hard_negatives.csv` (about 600 YouTube quota units) |
| `python scripts/run_hmm.py` | `models/hmm_pos/`, `reports/hmm_pos_results.json`; then rerun `preprocess.py` for the POS columns |
| `python scripts/build_model_data.py` | `data/model_ready/{skytrax,appstore,mentions}/` (add `--source data/snapshots/<date>` to build from a snapshot) |
| `python scripts/make_label_sample.py` | `data/labelled/relevance_gold_TODO_A.csv`, `_key.csv` (refuses to overwrite labels) |
| `python scripts/make_human_check.py` | `data/labelled/relevance_gold_human_check.csv`: 50 of the LLM's labels to check (seed 42). `--round N` makes a further check file without the rows already checked (not used) |
| `python scripts/train_gru.py` | `models/gru_relevance/`, `reports/gru_relevance_results.json` (about 2 minutes on CPU) |
| `python scripts/eval_relevance.py` | `reports/relevance_gold_eval.json`: LLM–human agreement, rule and GRU scores |
| `python scripts/eda.py` | `reports/figures/*.png`, `reports/eda_summary.md` |
| `python scripts/freeze_snapshot.py` | `data/snapshots/<today>/` + `manifest.json`; `--verify data/snapshots/<date>` checks one |

All of them use fixed seeds: running them again on the same data gives the same files.

Each run of `collect.py` writes new timestamped files, and `preprocess.py` merges them and removes
duplicates. Run collection on several days to build a time series.

**Daily collection (Windows Task Scheduler).** `scripts/run_daily.ps1` runs `collect.py` and then
`preprocess.py`, and logs to `logs/`. If both succeed and the tests pass, it commits **only** the data
files (`data/processed/mentions.csv`, `.jsonl`, `rejected.csv`, `brand_metrics.csv`) as
`daily data <date>` and pushes them. `<date>` (and the log name) is the **scheduled** day: a run of
the 21:00 slot that only starts after midnight, because the laptop was asleep, is still named after the
day before (`scripts/daily_slot.ps1`), so there is one `daily data` commit per day. A failed push is logged as `DAILY PUSH FAILED` and not retried
(push by hand). API keys are hidden (`REDACTED`) in every log line (`smm/redact.py`). Register it
once from the repo folder:

```powershell
schtasks /Create /SC DAILY /ST 21:00 /TN "SMM daily collect" /TR "powershell -NoProfile -ExecutionPolicy Bypass -File `"$PWD\scripts\run_daily.ps1`""
```

YouTube quota per run is about 800 units per brand, so about 2,400 of the free 10,000 units/day for
the three brands (5 searches × 100 each, plus statistics and comment pages). A daily run is safe. On Lujayn's laptop the task is registered for 21:00 with "run as soon as
possible after a missed start", "wake the computer to run this task" (wake timers enabled in the power
plan) and "run whether user is logged on or not" (S4U, no stored password), so a day when the laptop is
asleep or restarted for an update at 9 pm is still run or caught up. Run history is on in Task Scheduler.

## 4. Output for teammates: `data/processed/mentions.csv`

**The cleaned dataset is in the repository** (`data/processed/mentions.csv` and `.jsonl`). Run `git pull`
to get the latest version after each collection. The raw files in `data/raw/` stay local.

**Keep this repository private:** author names are replaced by a salted hash (`author_hash`) and
`@handles` in texts by `@user`, but the comments themselves are public and can be searched for.

**Changes on 10 Dec 2026 (for MT and MI):** the `author` column is gone (use `author_hash`); new columns
`source_type`, `relevance_basis`, `pos_nouns`, `pos_noun_phrases`, `split_group`, `split` and
`text_in_earlier_split`; the Skytrax file has a `val` split and 20 test ids changed (see below).

| Column | Meaning | Who uses it |
|---|---|---|
| `brand` | `Emirates`, `Qatar Airways` or `Etihad`: the brand this mention was collected and kept for. **Filter on `brand == "Emirates"` for analysis of Emirates alone** | all |
| `id`, `source`, `kind` | id, unique **within a brand**: a video about two brands appears once for each, so `(brand, id)` is unique overall; `youtube` / `news_rss` / `newsapi` / `app_store` / `google_play`; `video` / `comment` / `reply` / `article` / `review` | all |
| `channel` | YouTube channel or news outlet: **where** the audience talks | MT (platform stats) |
| `created_at` | post time, ISO-8601 UTC | MT (activity by time), MI (spike alerts) |
| `engagement` | likes (videos, comments, replies), "helpful" votes (reviews); always 0 for news | MT |
| `author_hash`, `url`, `title`, `keyword` | metadata; `author_hash` is the pseudonymised author (same person → same hash); `keyword` is the search term that found the mention | all |
| `source_type` | `comment`, `reply`, `review`, `news` or `video`: one type across sources. **Report results per source type**: YouTube is two-thirds of the rows | all |
| `collected_at` | when we downloaded it (UTC) | reference |
| `extra` | source-specific fields as JSON (see below) | MT, MI |
| `text_raw` | original text, exactly as collected | reference |
| `text_sentiment` | only links, HTML and @users removed; **emojis, punctuation, case and every word kept** | **MI: sentiment model input.** Feed it straight to the transformer, which has its own tokenizer |
| `text_clean` | like `text_sentiment` but emojis also removed | **MT: NER and BERTopic input** (NER needs capital letters) |
| `text_norm` | `text_clean` lower-cased, with Arabic normalized (أ/إ/آ→ا, ة→ه, ى→ي, no diacritics or elongation) | MT (keyword search and counts) |
| `tokens` | all word tokens (space-separated in the CSV, a list in the JSONL) | MT |
| `tokens_nostop` | tokens without stopwords, numbers or `brand_stopwords` | **MT: LDA and keyword extraction** (BERTopic works better on `text_clean`). **Not for sentiment:** stopword removal deletes words like "not" |
| `n_tokens` | number of tokens | stats |
| `lang` | `ar`, `en` or `mixed` | MI (choose the model), MT |
| `relevance_basis` | why the row was kept: `own_text` (its text names the brand), `parent_video` (comment under a brand video), `brand_app_review` | all |
| `pos_nouns`, `pos_noun_phrases` | nouns and noun phrases from the HMM tagger, `\|`-separated, English rows only (`business class\|cabin crew`) | **MT: topic labels and keywords** |
| `low_content`, `low_content_reason` | True for comments/replies with no content about the airline (greetings, prayers, very short reactions, praise for the YouTuber); 3,780 rows. Data dictionary §1.7 | **MT, MI: leave out of topic and sentiment analysis** (`df[~df["low_content"]]`), keep for mention counts |
| `split_group`, `split` | leakage-safe `train` / `val` / `test` (70/15/15): a video and all its comments are always in the same split | MT, MI |
| `text_in_earlier_split` | the same text is already in an earlier split; leave these 70 rows out of val/test scores | MT, MI |

**YouTube fields in `extra`:**

| Kind | Fields |
|---|---|
| `video` | `view_count`, `like_count`, `comment_count` (the video's real totals), `comments_collected` (how many top-level comments we sampled), `channel_id` |
| `comment` | `parent_video_id`, `reply_count`, `is_creator` |
| `reply` | `parent_video_id`, `parent_comment_id`, `is_creator` |

`is_creator` is true when the video's own channel wrote the comment or reply (e.g. chapter lists or
"thanks for watching"). **Filter these out before measuring audience opinion.** The API returns at most 5
replies per thread, so `reply_count` can be larger than the number of `reply` rows. For audience size use
`view_count`, not the number of collected comments: comments are capped at `max_comments_per_video`.

**App reviews** (`kind = review`) have `extra.rating` (1-5 stars), `app_version` and `country`.
Reviews are kept even when they don't name the brand, because they are reviews of that brand's own app.
**MI:** the ratings are already turned into weak labels in `data/labelled/appstore_reviews_labelled.csv`
(1-2 negative, 3 neutral, 4-5 positive; 6,573 reviews, 366 Arabic). Only 4% are neutral, so check
per-class scores, not just accuracy.

To read `extra` from the CSV: `df["extra"].apply(json.loads)`.

The CSV is saved as UTF-8 with a BOM, so Arabic displays correctly in Excel. To load it in Python:
`pd.read_csv("data/processed/mentions.csv")`.

### Share of voice

Share of voice = a brand's part of all the conversation about the brands being compared. **Don't compute
it by counting rows in `mentions.csv`:** every source is capped per search (15 videos per keyword,
300 comments per video, 100 news items per query, the newest reviews), so all three brands get roughly
the same number of rows by design. Use measures that aren't capped:

| Measure | Where | Why it's fair |
|---|---|---|
| **Views of the top videos** | `brand_metrics.csv`: `top_videos_views_relevant` (one row per search, without videos about another airline that the search also returned), summed per brand and day. `top_videos_views` is the same with every result | Same day, same searches, same number of videos (15 per search) for every brand. **Don't** sum `view_count` over the videos in `mentions.csv`: the dataset collects different videos on different days, so the brand collected most often would win |
| **Store ratings** | `brand_metrics.csv`: `ratings_count` (App Store per country, Google Play) | The stores' own totals, not a sample |
| **YouTube search volume** | `brand_metrics.csv`: `search_total_results` | YouTube's own estimate, but it **stops at 1,000,000**, so it only separates brands on the narrower Arabic searches |
| **News articles per day** | `kind == "article"`, count per brand per `created_at` day | Fair once collection has run for a while: each daily run picks up that day's new articles, which stay well under the 100 cap |
| **Positive / negative share** | MI's sentiment per brand | The share of each brand's mentions that are negative *is* comparable, because it's a ratio |

`data/processed/brand_metrics.csv` gets one row per brand, source, metric and day (columns `date`,
`collected_at`, `brand`, `source`, `metric`, `detail`, `value`), so it is also a time series.
`installs` is Google Play's install count and `average_rating` the store's star average.

Views are dominated by a few viral videos (one Qatar Airways Short has 140 million views), and a video
found by two searches counts in both. Report views share next to ratings share, not on its own.

### Labelled reviews for the sentiment model: `data/labelled/skytrax_reviews.csv`

**MI:** 1,696 Skytrax passenger reviews of Emirates (689), Etihad (515) and Qatar Airways (492), each
with a rating, for training and testing the sentiment model. Rebuild it with `python prepare_skytrax.py`
(it downloads the data once). It is **not** in `mentions.csv`: the reviews are from 2013-2015, so use them
to measure the model, not as current opinion.

| Column | Meaning |
|---|---|
| `text_sentiment`, `text_clean`, `lang` | Same cleaning as `mentions.csv` (all English) |
| `label` | From the 1-10 `overall_rating`: 1-4 `negative` (543), 5-6 `neutral` (238), 7-10 `positive` (915) |
| `label_binary` | `recommended`: 1 = would recommend (1,018), 0 = would not (678) |
| `seat_comfort_rating`, `cabin_staff_rating`, `food_beverages_rating`, `inflight_entertainment_rating`, `value_money_rating` | 1-5 per aspect, for aspect-level checks |
| `split` | `train` (1,142), `val` (194) or `test` (360). Fixed: the same review is always in the same split. Use `val` for early stopping and tuning; **report scores on `test` only**. The test set is the same 360 reviews as before |
| `id`, `review_group` | `id` is now unique: 50 groups of rows that shared an id got a short suffix (20 of them in test, so match old results on `review_group`). `review_group` is the old id and decides the split |
| `brand`, `cabin`, `date`, `author_country` | Metadata |

Source: [Skytrax User Reviews Dataset](https://github.com/quankiquanki/skytrax-reviews-dataset)
(reviews from airlinequality.com, scraped August 2015, released as CC0). Cite it in the report.

## 5. Model-ready data for the RNN, LSTM and Transformer

`scripts/build_model_data.py` turns the labelled sets and the mentions into padded index arrays, so all
three neural models use the same tokens, vocabulary (built on train only) and splits:

| Folder | Labels | max_len | Train / val / test |
|---|---|---|---|
| `data/model_ready/skytrax` | `label` (0 negative, 1 neutral, 2 positive), `label_binary` | 301 | 1,142 / 194 / 360 |
| `data/model_ready/appstore` | `label` | 78 | 4,534 / 984 / 1,055 |
| `data/model_ready/mentions` | none (MT) | 59 | 17,970 / 5,132 / 4,317 |

```python
import torch
from smm.datasets import load_split, load_vocab, make_loader, set_seed

set_seed(42)                                                    # same weights and batches on every run
train = load_split("data/model_ready/skytrax", "train")        # dict of numpy arrays
val = load_split("data/model_ready/skytrax", "val")
itos = load_vocab("data/model_ready/skytrax/vocab.json")       # index -> token; 0 = <pad>, 1 = <unk>
embedding = torch.nn.Embedding(len(itos), 64, padding_idx=0)
print(train["x"].shape, train["lengths"][:5], train["label"][:5], train["ids"][:2])

loader = make_loader(train, label="label", batch_size=32, shuffle=True)
for x, lengths, y in loader:                                    # x: (32, 301) LongTensor
    packed = torch.nn.utils.rnn.pack_padded_sequence(
        embedding(x), lengths, batch_first=True, enforce_sorted=False)
    ...
```

Transformers use their own tokenizer: read `data/model_ready/<name>/text.csv` (`id`, `split`,
`text_sentiment`, `text_clean`, labels). `info.json` records the vocabulary size, how `max_len` was
chosen, and the unknown-word rate per split.

## 6. Project layout

```
smm/collectors/      reddit.py, youtube.py, news.py, appstores.py   (one file per source)
smm/preprocessing/   cleaning.py → language.py → normalize.py → tokenize.py → dedup.py
                     pipeline.py runs them in order, plus the date and relevance filters and the funnel
smm/stats.py         counts per brand, source, language, channel and keyword; the funnel table
smm/privacy.py       salted author hashes, @handle masking
smm/splits.py        leakage-safe train / val / test splits
smm/news_dedup.py    the same story from two news sources
smm/labelled.py      Skytrax labelled reviews (run by prepare_skytrax.py)
smm/appreviews.py    app reviews labelled from their stars
smm/hard_negatives.py, smm/gold.py   relevance hard negatives; the evaluation sample, LLM labels and the human check
smm/datasets.py      vocabulary, encoding, loaders for the neural models
smm/metrics.py       precision / recall / F1, confusion matrix, Cohen's kappa (written by hand)
smm/snapshot.py      frozen, checksummed copies of the data
smm/models/          hmm_pos.py (HMM POS tagger), gru_relevance.py (GRU relevance classifier)
scripts/             one script per task (table in section 3), run_daily.ps1
tests/               256 unit tests (no internet or API keys needed)
docs/                methodology.md, data_dictionary.md, relevance_labelling_guide.md
reports/             stats.md, eda_summary.md, figures/, *_results.json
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
