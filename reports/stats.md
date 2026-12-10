# Data collection and preprocessing report

**Raw mentions collected:** 137900  
**Date range:** ['2009-04-30', '2026-12-08']  
**After preprocessing:** 21918 (115982 removed)

## Mentions per source (raw)

| Source | Count |
|---|---|
| youtube | 80532 |
| google_play | 38751 |
| app_store | 13607 |
| news_rss | 4532 |
| newsapi | 478 |

## Mentions per keyword (raw)

| Keyword | Count |
|---|---|
| (none) | 52358 |
| Fly Emirates | 19363 |
| Emirates airline | 12917 |
| درجة رجال الأعمال طيران الإمارات | 8683 |
| طيران الإمارات | 8622 |
| Qatar Airways | 5065 |
| Qatar Airways flight | 4493 |
| Etihad Airways | 3896 |
| تجربة طيران الإمارات | 3530 |
| درجة رجال الأعمال القطرية | 3362 |
| الخطوط الجوية القطرية | 3239 |
| تجربة الخطوط القطرية | 3115 |
| درجة رجال الأعمال طيران الاتحاد | 2956 |
| Etihad flight | 2651 |
| تجربة طيران الاتحاد | 2024 |
| طيران الاتحاد | 1626 |

## Top channels (raw)

| Channel | Count |
|---|---|
| Google Play (AE) | 38751 |
| Emirates | 10926 |
| Ossy Flies I اوسي يطير | 9893 |
| App Store (GB) | 4414 |
| Razgriz Flight & Spotting | 4407 |
| Nonstop Dan | 4089 |
| App Store (AE) | 3650 |
| App Store (US) | 3650 |
| Luxury Travel Club | 3022 |
| Ahmed Show | 2902 |
| Lounge Guru | 2479 |
| Josh Cahill | 1892 |
| Bruna Fava | 1800 |
| Sam Chui | 1759 |
| حكاوي - عمرو عابدين | 1655 |

## Records removed during preprocessing

| Reason | Count |
|---|---|
| duplicate_id | 97064 |
| empty_after_cleaning | 1301 |
| too_short | 3659 |
| other_language | 1143 |
| too_old | 7976 |
| not_about_brand | 3520 |
| duplicate_text | 1319 |

## Data funnel (rows left after each step)

- **Repeat collections:** the same post collected again by another daily run or keyword.
- **Quality filters:** empty after cleaning, fewer than 2 tokens, not Arabic/English, older than `min_date`.
- **Relevance filter:** not about the brand (keyword rules; comments and replies under a relevant video and reviews of the brand's app count as relevant).
- **Final:** repeated texts removed (reposts, syndicated headlines, copy-paste spam). There is no other spam filter.

| Brand | Source | Raw records | After repeat collections | After quality filters | After relevance filter | Final | Kept (of unique) |
|---|---|---:|---:|---:|---:|---:|---:|
| Emirates | app_store | 7935 | 1757 | 254 | 254 | 253 | 14.4% |
| Emirates | google_play | 22695 | 4541 | 2490 | 2489 | 1955 | 43.1% |
| Emirates | news_rss | 2400 | 443 | 343 | 271 | 265 | 59.8% |
| Emirates | newsapi | 42 | 9 | 9 | 1 | 1 | 11.1% |
| Emirates | youtube | 50673 | 9864 | 8273 | 6944 | 6648 | 67.4% |
| **Emirates** | **all** | 83745 | 16614 | 11369 | 9959 | 9122 | 54.9% |
| Qatar Airways | app_store | 2416 | 1208 | 534 | 534 | 534 | 44.2% |
| Qatar Airways | google_play | 8216 | 4108 | 1636 | 1636 | 1522 | 37.0% |
| Qatar Airways | news_rss | 1335 | 427 | 364 | 282 | 277 | 64.9% |
| Qatar Airways | newsapi | 306 | 97 | 97 | 34 | 34 | 35.1% |
| Qatar Airways | youtube | 17633 | 6951 | 5492 | 4013 | 3805 | 54.7% |
| **Qatar Airways** | **all** | 29906 | 12791 | 8123 | 6499 | 6172 | 48.3% |
| Etihad | app_store | 3256 | 1628 | 716 | 716 | 714 | 43.9% |
| Etihad | google_play | 7840 | 3920 | 1642 | 1642 | 1596 | 40.7% |
| Etihad | news_rss | 797 | 403 | 326 | 248 | 244 | 60.5% |
| Etihad | newsapi | 130 | 63 | 63 | 36 | 36 | 57.1% |
| Etihad | youtube | 12226 | 5417 | 4518 | 4137 | 4034 | 74.5% |
| **Etihad** | **all** | 24249 | 11431 | 7265 | 6779 | 6624 | 57.9% |
| **All brands** | **all** | 137900 | 40836 | 26757 | 23237 | 21918 | 53.7% |

## Mentions per brand and source (clean)

| Brand | app_store | google_play | news_rss | newsapi | youtube | Total |
|---|---|---|---|---|---|---|
| Emirates | 253 | 1955 | 265 | 1 | 6648 | 9122 |
| Qatar Airways | 534 | 1522 | 277 | 34 | 3805 | 6172 |
| Etihad | 714 | 1596 | 244 | 36 | 4034 | 6624 |

These are **sampled** counts: every source has a cap per search, so they are not share of voice on their own. See the README section "Share of voice".

## Mentions per source (clean)

| Source | Count |
|---|---|
| youtube | 14487 |
| google_play | 5073 |
| app_store | 1501 |
| news_rss | 786 |
| newsapi | 71 |

## Mentions per source type (clean)

| Source type | Count |
|---|---|
| comment | 10811 |
| review | 6574 |
| reply | 3506 |
| news | 857 |
| video | 170 |

## Mentions per language (clean)

| Language | Count |
|---|---|
| en | 18765 |
| ar | 3139 |
| mixed | 14 |

Average tokens per mention: **17.2**

## Most frequent words (stopwords removed)

| Token | Count |
|---|---|
| app | 3235 |
| flight | 2072 |
| airline | 1250 |
| class | 1168 |
| good | 1131 |
| like | 1082 |
| one | 1075 |
| time | 1074 |
| experience | 988 |
| best | 970 |
| service | 937 |
| first | 850 |
| business | 827 |
| great | 823 |
| use | 809 |
| even | 790 |
| love | 780 |
| video | 738 |
| airlines | 735 |
| easy | 712 |
| fly | 700 |
| always | 655 |
| flights | 612 |
| never | 602 |
| much | 555 |
| economy | 530 |
| really | 525 |
| nice | 520 |
| booking | 518 |
| travel | 508 |
