# Data collection and preprocessing report

**Raw mentions collected:** 331378  
**Date range:** ['2006-05-18', '2026-12-13']  
**After preprocessing:** 27489 (303889 removed)

## Mentions per source (raw)

| Source | Count |
|---|---|
| youtube | 187450 |
| google_play | 101589 |
| app_store | 30993 |
| news_rss | 9940 |
| newsapi | 1406 |

## Mentions per keyword (raw)

| Keyword | Count |
|---|---|
| (none) | 132582 |
| Fly Emirates | 32360 |
| Emirates airline | 22058 |
| Qatar Airways | 17004 |
| درجة رجال الأعمال طيران الإمارات | 15747 |
| طيران الإمارات | 14861 |
| Qatar Airways flight | 14227 |
| درجة رجال الأعمال القطرية | 13663 |
| Etihad Airways | 12691 |
| درجة رجال الأعمال طيران الاتحاد | 10822 |
| تجربة الخطوط القطرية | 9714 |
| الخطوط الجوية القطرية | 8444 |
| Etihad flight | 7300 |
| تجربة طيران الإمارات | 7169 |
| تجربة طيران الاتحاد | 6435 |
| طيران الاتحاد | 6301 |

## Top channels (raw)

| Channel | Count |
|---|---|
| Google Play (AE) | 101589 |
| Ossy Flies I اوسي يطير | 22097 |
| Emirates | 17998 |
| Lounge Guru | 11344 |
| App Store (US) | 9700 |
| App Store (GB) | 9628 |
| Nonstop Dan | 8796 |
| App Store (AE) | 7450 |
| Luxury Travel Club | 6662 |
| Josh Cahill | 6144 |
| Adam W | 5528 |
| Sam Chui | 4908 |
| ابو شايع  | 4882 |
| Razgriz Flight & Spotting | 4806 |
| Ahmed Show | 4382 |

## Records removed during preprocessing

| Reason | Count |
|---|---|
| duplicate_id | 284215 |
| empty_after_cleaning | 1637 |
| too_short | 4282 |
| other_language | 1365 |
| too_old | 8029 |
| not_about_brand | 2810 |
| duplicate_text | 1551 |

## Data funnel (rows left after each step)

- **Repeat collections:** the same post collected again by another daily run or keyword.
- **Quality filters:** empty after cleaning, fewer than 2 tokens, not Arabic/English, older than `min_date`.
- **Relevance filter:** not about the brand (keyword rules; comments and replies under a relevant video and reviews of the brand's app count as relevant).
- **Final:** repeated texts removed (reposts, syndicated headlines, copy-paste spam). There is no other spam filter.

| Brand | Source | Raw records | After repeat collections | After quality filters | After relevance filter | Final | Kept (of unique) |
|---|---|---:|---:|---:|---:|---:|---:|
| Emirates | app_store | 14963 | 1757 | 254 | 254 | 253 | 14.4% |
| Emirates | google_play | 45390 | 4550 | 2498 | 2497 | 1959 | 43.1% |
| Emirates | news_rss | 3594 | 542 | 420 | 326 | 318 | 58.7% |
| Emirates | newsapi | 87 | 10 | 10 | 1 | 1 | 10.0% |
| Emirates | youtube | 88514 | 11503 | 9434 | 8477 | 8083 | 70.3% |
| **Emirates** | **all** | 152548 | 18362 | 12616 | 11555 | 10614 | 57.8% |
| Qatar Airways | app_store | 7302 | 1214 | 540 | 540 | 538 | 44.3% |
| Qatar Airways | google_play | 28759 | 4115 | 1642 | 1642 | 1525 | 37.1% |
| Qatar Airways | news_rss | 3548 | 557 | 481 | 380 | 365 | 65.5% |
| Qatar Airways | newsapi | 826 | 111 | 110 | 38 | 38 | 34.2% |
| Qatar Airways | youtube | 58678 | 9384 | 7526 | 6481 | 6200 | 66.1% |
| **Qatar Airways** | **all** | 99113 | 15381 | 10299 | 9081 | 8666 | 56.3% |
| Etihad | app_store | 8728 | 1631 | 719 | 719 | 717 | 44.0% |
| Etihad | google_play | 27440 | 3925 | 1646 | 1646 | 1599 | 40.7% |
| Etihad | news_rss | 2798 | 497 | 401 | 308 | 295 | 59.4% |
| Etihad | newsapi | 493 | 77 | 77 | 45 | 45 | 58.4% |
| Etihad | youtube | 40258 | 7290 | 6092 | 5686 | 5553 | 76.2% |
| **Etihad** | **all** | 79717 | 13420 | 8935 | 8404 | 8209 | 61.2% |
| **All brands** | **all** | 331378 | 47163 | 31850 | 29040 | 27489 | 58.3% |

## Mentions per brand and source (clean)

| Brand | app_store | google_play | news_rss | newsapi | youtube | Total |
|---|---|---|---|---|---|---|
| Emirates | 253 | 1959 | 318 | 1 | 8083 | 10614 |
| Qatar Airways | 538 | 1525 | 365 | 38 | 6200 | 8666 |
| Etihad | 717 | 1599 | 295 | 45 | 5553 | 8209 |

These are **sampled** counts: every source has a cap per search, so they are not share of voice on their own. See the README section "Share of voice".

## Mentions per source (clean)

| Source | Count |
|---|---|
| youtube | 19836 |
| google_play | 5083 |
| app_store | 1508 |
| news_rss | 978 |
| newsapi | 84 |

## Mentions per source type (clean)

| Source type | Count |
|---|---|
| comment | 14903 |
| review | 6591 |
| reply | 4688 |
| news | 1062 |
| video | 245 |

## Mentions per language (clean)

| Language | Count |
|---|---|
| en | 23444 |
| ar | 4030 |
| mixed | 15 |

Average tokens per mention: **17.2**

## Most frequent words (stopwords removed)

| Token | Count |
|---|---|
| app | 3252 |
| flight | 2598 |
| class | 1615 |
| airline | 1433 |
| like | 1422 |
| one | 1346 |
| good | 1345 |
| time | 1250 |
| experience | 1217 |
| best | 1208 |
| business | 1172 |
| service | 1101 |
| first | 1090 |
| airlines | 1026 |
| great | 1024 |
| video | 1012 |
| love | 969 |
| even | 932 |
| fly | 921 |
| use | 860 |
| always | 808 |
| economy | 774 |
| flights | 761 |
| never | 733 |
| easy | 727 |
| much | 715 |
| nice | 653 |
| really | 646 |
| dubai | 637 |
| flying | 631 |
