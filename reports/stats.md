# Data collection and preprocessing report

**Raw mentions collected:** 289040  
**Date range:** ['2006-05-18', '2026-12-13']  
**After preprocessing:** 26683 (262357 removed)

## Mentions per source (raw)

| Source | Count |
|---|---|
| youtube | 163699 |
| google_play | 89021 |
| app_store | 26399 |
| news_rss | 8701 |
| newsapi | 1220 |

## Mentions per keyword (raw)

| Keyword | Count |
|---|---|
| (none) | 115420 |
| Fly Emirates | 29244 |
| Emirates airline | 19391 |
| Qatar Airways | 14506 |
| درجة رجال الأعمال طيران الإمارات | 13817 |
| طيران الإمارات | 13532 |
| Qatar Airways flight | 12186 |
| درجة رجال الأعمال القطرية | 11632 |
| Etihad Airways | 11173 |
| درجة رجال الأعمال طيران الاتحاد | 9236 |
| تجربة الخطوط القطرية | 8390 |
| الخطوط الجوية القطرية | 7271 |
| Etihad flight | 6235 |
| تجربة طيران الإمارات | 6063 |
| تجربة طيران الاتحاد | 5532 |
| طيران الاتحاد | 5412 |

## Top channels (raw)

| Channel | Count |
|---|---|
| Google Play (AE) | 89021 |
| Ossy Flies I اوسي يطير | 19224 |
| Emirates | 15950 |
| Lounge Guru | 9496 |
| App Store (US) | 8200 |
| App Store (GB) | 8171 |
| Nonstop Dan | 7786 |
| App Store (AE) | 6375 |
| Luxury Travel Club | 5858 |
| Josh Cahill | 5672 |
| Razgriz Flight & Spotting | 4806 |
| Adam W | 4738 |
| Sam Chui | 4210 |
| ابو شايع  | 4182 |
| Ahmed Show | 3889 |

## Records removed during preprocessing

| Reason | Count |
|---|---|
| duplicate_id | 242935 |
| empty_after_cleaning | 1613 |
| too_short | 4114 |
| other_language | 1339 |
| too_old | 8028 |
| not_about_brand | 2809 |
| duplicate_text | 1519 |

## Data funnel (rows left after each step)

- **Repeat collections:** the same post collected again by another daily run or keyword.
- **Quality filters:** empty after cleaning, fewer than 2 tokens, not Arabic/English, older than `min_date`.
- **Relevance filter:** not about the brand (keyword rules; comments and replies under a relevant video and reviews of the brand's app count as relevant).
- **Final:** repeated texts removed (reposts, syndicated headlines, copy-paste spam). There is no other spam filter.

| Brand | Source | Raw records | After repeat collections | After quality filters | After relevance filter | Final | Kept (of unique) |
|---|---|---:|---:|---:|---:|---:|---:|
| Emirates | app_store | 13206 | 1757 | 254 | 254 | 253 | 14.4% |
| Emirates | google_play | 40851 | 4549 | 2497 | 2496 | 1959 | 43.1% |
| Emirates | news_rss | 3196 | 541 | 419 | 326 | 318 | 58.8% |
| Emirates | newsapi | 78 | 10 | 10 | 1 | 1 | 10.0% |
| Emirates | youtube | 78773 | 11502 | 9433 | 8476 | 8082 | 70.3% |
| **Emirates** | **all** | 136104 | 18359 | 12613 | 11553 | 10613 | 57.8% |
| Qatar Airways | app_store | 6093 | 1214 | 540 | 540 | 538 | 44.3% |
| Qatar Airways | google_play | 24650 | 4115 | 1642 | 1642 | 1525 | 37.1% |
| Qatar Airways | news_rss | 3106 | 557 | 481 | 380 | 365 | 65.5% |
| Qatar Airways | newsapi | 722 | 111 | 110 | 38 | 38 | 34.2% |
| Qatar Airways | youtube | 50157 | 8338 | 6697 | 5652 | 5402 | 64.8% |
| **Qatar Airways** | **all** | 84728 | 14335 | 9470 | 8252 | 7868 | 54.9% |
| Etihad | app_store | 7100 | 1631 | 719 | 719 | 717 | 44.0% |
| Etihad | google_play | 23520 | 3925 | 1646 | 1646 | 1599 | 40.7% |
| Etihad | news_rss | 2399 | 493 | 398 | 305 | 292 | 59.2% |
| Etihad | newsapi | 420 | 77 | 77 | 45 | 45 | 58.4% |
| Etihad | youtube | 34769 | 7285 | 6088 | 5682 | 5549 | 76.2% |
| **Etihad** | **all** | 68208 | 13411 | 8928 | 8397 | 8202 | 61.2% |
| **All brands** | **all** | 289040 | 46105 | 31011 | 28202 | 26683 | 57.9% |

## Mentions per brand and source (clean)

| Brand | app_store | google_play | news_rss | newsapi | youtube | Total |
|---|---|---|---|---|---|---|
| Emirates | 253 | 1959 | 318 | 1 | 8082 | 10613 |
| Qatar Airways | 538 | 1525 | 365 | 38 | 5402 | 7868 |
| Etihad | 717 | 1599 | 292 | 45 | 5549 | 8202 |

These are **sampled** counts: every source has a cap per search, so they are not share of voice on their own. See the README section "Share of voice".

## Mentions per source (clean)

| Source | Count |
|---|---|
| youtube | 19033 |
| google_play | 5083 |
| app_store | 1508 |
| news_rss | 975 |
| newsapi | 84 |

## Mentions per source type (clean)

| Source type | Count |
|---|---|
| comment | 14276 |
| review | 6591 |
| reply | 4522 |
| news | 1059 |
| video | 235 |

## Mentions per language (clean)

| Language | Count |
|---|---|
| en | 22643 |
| ar | 4026 |
| mixed | 14 |

Average tokens per mention: **17.2**

## Most frequent words (stopwords removed)

| Token | Count |
|---|---|
| app | 3252 |
| flight | 2529 |
| class | 1581 |
| airline | 1420 |
| like | 1365 |
| good | 1308 |
| one | 1284 |
| time | 1222 |
| experience | 1200 |
| business | 1161 |
| best | 1160 |
| service | 1093 |
| first | 1056 |
| airlines | 996 |
| great | 993 |
| video | 964 |
| love | 929 |
| even | 915 |
| fly | 891 |
| use | 853 |
| always | 786 |
| flights | 747 |
| economy | 733 |
| easy | 726 |
| never | 713 |
| much | 690 |
| nice | 638 |
| really | 632 |
| dubai | 622 |
| travel | 620 |
