# Data collection and preprocessing report

**Raw mentions collected:** 94599  
**Date range:** ['2009-04-30', '2026-12-08']  
**After preprocessing:** 20743 (73856 removed)

## Mentions per source (raw)

| Source | Count |
|---|---|
| youtube | 55812 |
| google_play | 26184 |
| app_store | 9014 |
| news_rss | 3287 |
| newsapi | 302 |

## Mentions per keyword (raw)

| Keyword | Count |
|---|---|
| (none) | 35198 |
| Fly Emirates | 15596 |
| Emirates airline | 10148 |
| درجة رجال الأعمال طيران الإمارات | 6818 |
| طيران الإمارات | 6395 |
| تجربة طيران الإمارات | 2912 |
| Qatar Airways | 2664 |
| Etihad Airways | 2611 |
| Qatar Airways flight | 2309 |
| درجة رجال الأعمال القطرية | 2091 |
| Etihad flight | 1597 |
| الخطوط الجوية القطرية | 1561 |
| تجربة الخطوط القطرية | 1561 |
| درجة رجال الأعمال طيران الاتحاد | 1425 |
| تجربة طيران الاتحاد | 900 |
| طيران الاتحاد | 813 |

## Top channels (raw)

| Channel | Count |
|---|---|
| Google Play (AE) | 26184 |
| Emirates | 8956 |
| Ossy Flies I اوسي يطير | 6747 |
| Razgriz Flight & Spotting | 3207 |
| App Store (GB) | 2957 |
| Nonstop Dan | 2810 |
| App Store (AE) | 2575 |
| Ahmed Show | 2419 |
| App Store (US) | 2150 |
| Luxury Travel Club | 2106 |
| Lounge Guru | 1771 |
| Bruna Fava | 1440 |
| Sam Chui | 1407 |
| حكاوي - عمرو عابدين | 1324 |
| Elemer Aviation  | 1278 |

## Records removed during preprocessing

| Reason | Count |
|---|---|
| duplicate_id | 56016 |
| empty_after_cleaning | 1147 |
| too_short | 3491 |
| other_language | 1088 |
| too_old | 7973 |
| not_about_brand | 2862 |
| duplicate_text | 1279 |

## Mentions per brand and source (clean)

| Brand | app_store | google_play | news_rss | newsapi | youtube | Total |
|---|---|---|---|---|---|---|
| Emirates | 253 | 1955 | 262 | 1 | 6281 | 8752 |
| Qatar Airways | 534 | 1524 | 259 | 34 | 3339 | 5690 |
| Etihad | 714 | 1596 | 233 | 36 | 3722 | 6301 |

These are **sampled** counts: every source has a cap per search, so they are not share of voice on their own. See the README section "Share of voice".

## Mentions per source (clean)

| Source | Count |
|---|---|
| youtube | 13342 |
| google_play | 5075 |
| app_store | 1501 |
| news_rss | 754 |
| newsapi | 71 |

## Mentions per language (clean)

| Language | Count |
|---|---|
| en | 18181 |
| ar | 2548 |
| mixed | 14 |

Average tokens per mention: **17.4**

## Most frequent words (stopwords removed)

| Token | Count |
|---|---|
| app | 3235 |
| flight | 2022 |
| airline | 1220 |
| class | 1127 |
| good | 1085 |
| time | 1057 |
| one | 1048 |
| like | 1047 |
| experience | 975 |
| best | 947 |
| service | 915 |
| first | 822 |
| use | 806 |
| great | 804 |
| business | 804 |
| even | 780 |
| love | 757 |
| video | 712 |
| airlines | 711 |
| easy | 709 |
| fly | 677 |
| always | 644 |
| flights | 593 |
| never | 591 |
| much | 538 |
| booking | 517 |
| economy | 513 |
| really | 511 |
| nice | 503 |
| login | 500 |
