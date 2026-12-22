# Audience insights: Emirates, Qatar Airways and Etihad

Draft by MT (Part 2). Data: the frozen collection (tag `data-freeze-2026-12-13`, mentions from
2025-01-01 to 2026-12-13) and the final topic model (run on commit 7bd7594). No model was run for
this note: every number comes from a committed table in `reports/analysis/` or from
`data/processed/mentions_analysis.csv` via `python analyze.py --insights-tables` (pandas only),
which writes `tables/insights_personas.csv` and `tables/insights_store_timing.csv`.

**How to read the citations.** Each claim names its table in brackets, e.g. [by_channel]
= `reports/analysis/tables/by_channel.csv`; [brand_overview] etc. likewise.

**Definitions and caveats (apply throughout).**
- *Audience comments* = YouTube comments and replies not written by the video's own channel.
  [brand_overview] counts all of them, including low-content ones ("wow", prayers); the topic
  and persona tables use the topic input, which leaves low-content comments out.
- *Audience rows* (personas) = YouTube comments and replies plus app-store reviews in the topic
  input: Emirates 8,037, Qatar Airways 6,641, Etihad 6,747 [insights_personas]. News and video
  descriptions are not audience.
- Comment counts are **capped samples** (a fixed number of videos per search and comments per
  video), so they show *where* talk happens, not how large each audience is. Reach is in
  [share_of_voice].
- `popular_%` = share of items with 10+ likes (comments, replies) or 10+ "helpful" votes
  (reviews). Likes are extremely skewed, so means are misleading and medians are almost always 0.
- Home time zones: Dubai UTC+4 (Emirates), Doha UTC+3 (Qatar Airways), Abu Dhabi UTC+4 (Etihad).
- There is no sentiment score in Part 2. "Complaint" and "praise" below mean topics whose words
  are clearly negative (login, bad experience) or positive (easy to use, love).

---

## 1. Influencers: where the conversation happens

Top YouTube channels by audience comments (official channel in **bold**) [by_channel]:

| airline | channel | audience comments | popular_% | Arabic % | note |
|---|---|---|---|---|---|
| Emirates | **Emirates** (official) | 1,978 | 5.9 | 0.6 | 8 videos |
| Emirates | Nonstop Dan | 550 | 5.6 | 0.0 | |
| Emirates | Luxury Travel Club | 425 | 12.9 | 0.0 | |
| Emirates | Ossy Flies I اوسي يطير | 403 | 8.7 | 98.3 | Arabic creator |
| Emirates | Sam Chui | 347 | 6.1 | 0.6 | |
| Emirates | Bayleigh Daily | 297 | 13.1 | 0.0 | 11,667 likes |
| Qatar Airways | **Qatar Airways** (official) | 720 | 16.5 | 32.9 | 7 videos |
| Qatar Airways | Josh Cahill | 506 | 22.9 | 0.0 | 24,001 likes |
| Qatar Airways | The Points Guy / Departures | 439 | 7.5 | 0.0 | |
| Qatar Airways | Adam W | 424 | 16.0 | 0.2 | 71,587 likes |
| Qatar Airways | Just Planes | 315 | 4.8 | 0.9 | |
| Qatar Airways | Lounge Guru | 302 | 5.3 | 1.0 | |
| Etihad | Lounge Guru | 1,214 | 11.6 | 0.1 | 5 videos, 40,737 likes |
| Etihad | Sky Sports News | 730 | 20.4 | 0.0 | 1 video |
| Etihad | Ossy Flies I اوسي يطير | 359 | 7.5 | 96.7 | Arabic creator |
| Etihad | Ankit & Swapnil | 350 | 8.9 | 0.0 | |
| Etihad | Fly Man Yann | 342 | 5.8 | 0.0 | |
| Etihad | **Etihad Airways** (official) | 325 | 10.5 | 1.4 | 5 videos |

Findings:
- **Most of the conversation is on independent creators.** The official channel carries 26.8%
  of Emirates' YouTube audience comments, 12.5% of Qatar Airways' and 6.2% of Etihad's
  [brand_overview]. Monitoring only the official channels would miss 73–94% of the talk.
- **Emirates' own channel is its biggest venue but its least engaging one**: 1,978 audience
  comments with only 5.9% popular, against 12.9–13.5% under Luxury Travel Club, Bayleigh Daily and
  PureBusiness [by_channel].
- **Qatar Airways' official channel works well**: 16.5% popular and 32.9% Arabic, the only
  official channel with a sizeable Arabic audience (Emirates 0.6%, Etihad 1.4%) [by_channel].
- **The most engaged independent venues are a risk as well as a chance.** Qatar Airways' top
  independent video is Josh Cahill's "Still BANNED by QATAR AIRWAYS? Let's fly them and see what
  HAPPENS!" (506 comments, 22.9% popular); Etihad's is Sky Sports News' "Manchester City principal
  sponsor Etihad Airways considering legal action against Premier League" (730 comments, 20.4%
  popular) [by_channel, top_videos]. In Arabic, one of Emirates' ten biggest comment sections is a
  video about the flight 521 accident (حكاوي - عمرو عابدين, 286 comments) [top_videos].
- **Single viral comments distort likes**: Adam W's 424 comments hold 71,587 likes, one of them
  33,277 [by_channel, top_videos]. Rank creators by `popular_%`, not total likes.
- **Creators shared by the airlines**: Lounge Guru, Nonstop Dan, Ossy Flies and Khiz & Eesa appear
  in the top channels of two or three airlines [by_channel], so they are contested placements.
- **Arabic creators**: Ossy Flies (Emirates 403, Etihad 359 audience comments); for Qatar Airways
  Anas Khalid أنس خالد (267), Ahmed Elawady - احمد العوضى (243) and مستر طيران / Mr Tayaran (241);
  all 96–99% Arabic [by_channel].

## 2. Engagement by content type

Compared **within one kind across the airlines only**. The units differ (likes on comments
and videos, "helpful" votes on reviews, nothing on news) [engagement_by_content_type].

| kind (scope) | unit | Emirates | Qatar Airways | Etihad |
|---|---|---|---|---|
| comments (audience) | popular_% | 6.4 | 9.3 | 9.3 |
| replies (audience) | popular_% | 5.3 | 7.1 | 9.4 (median 1 like) |
| reviews (all) | popular_% helpful votes | 1.9 | **12.8** (mean 10.8, max 1,842) | 1.1 |
| videos (all) | median likes | 637 (91 videos) | 538 (80) | **948** (74) |
| news articles | – | no engagement | no engagement | no engagement |

- **Comments and replies**: Emirates' audience engages least (6.4% of comments popular vs 9.3% for
  the other two). Etihad's replies are the most engaged (9.4% popular, median 1 like), so its
  threads become conversations [engagement_by_content_type].
- **Reviews**: Qatar Airways' reviews get "helpful" votes far more often (12.8% with 10+ votes vs
  1.9% and 1.1%) [engagement_by_content_type]. Other users read and vote on its reviews, so
  unanswered complaints there are more visible. (The committed tables do not split this by store.)
- **Videos**: Etihad's collected videos have the highest median likes (948). The means (Qatar
  Airways 41,255, max 2.85 M) are driven by single viral videos [engagement_by_content_type].
- **Most engaging topics** (YouTube comments, topics with 40+ comments, excluding the left-out
  topics) [engagement_by_topic, topics_left_out]: Emirates T18 headphones 12.5% (48 comments),
  T10 flights/cancellations 9.9%, T14 business class 9.3%; Qatar Airways T15 creators (Sam Chui,
  Josh Cahill) 20.9%, T3 love/beautiful 10.9%, T8 "enjoyed, channel" 10.5%; Etihad T9 premium
  economy 15.6%, T16 alcohol 12.6%.

## 3. Activity: when the audience is active

### YouTube (audience comments; each video's first 48 h skipped so upload times don't distort it)

| airline | peak (home time) | peak (UTC) | share of comments in that 3 h | busiest days | quietest day | busiest vs quietest |
|---|---|---|---|---|---|---|
| Emirates | 17:00–20:00 Dubai | 13–16 | 15.7% | Sun 760, Sat 754 | Tue 689 | +10% |
| Qatar Airways | 20:00–23:00 Doha | 17–20 | 17.0% | Sun 629, Sat 611 | **Fri 504** | +25% |
| Etihad | 19:00–22:00 Abu Dhabi | 15–18 | 16.5% | Tue 462, Sat 448 | Thu 409 | +13% |

Sources: peaks from [brand_overview] and [comments_by_hour_utc]; days from [comments_by_weekday]
(UTC days); figures `figures/comments_by_hour_*.png` and `figures/weekday_hour_heatmap_*.png`.
The YouTube audience writes mostly in English ([brand_overview] gives an Arabic share of 11.8–21.9%
of audience comments) and is spread worldwide. A Gulf evening peak is also a European
afternoon and a US East Coast morning.

### App stores (review times, home time zone) [insights_store_timing]

| airline | store | reviews | peak (home time) | share in that 3 h | busiest day | quietest day | countries |
|---|---|---|---|---|---|---|---|
| Emirates | Google Play | 1,959 | 18–21 | 16.1% | Thu | Sat | AE 100% |
| Emirates | App Store | 253 | 19–22 | 17.0% | Mon | Wed | AE 40%, US 30%, GB 25% |
| Qatar Airways | Google Play | 1,525 | 17–20 | 16.4% | Wed | Sun | AE 100% |
| Qatar Airways | App Store | 538 | 17–20 | 17.7% | Thu | Fri | US 53%, GB 33%, SA 8% |
| Etihad | Google Play | 1,599 | **14–17** | 15.7% | Tue | Sun | AE 100% |
| Etihad | App Store | 717 | 17–20 | 18.8% | Sun | Wed | US 35%, GB 30%, AE 28% |

- Google Play was collected in the UAE store only, so its home-time peak is a real local reading.
  Reviews come in the late afternoon and evening (Emirates 18–21, Qatar Airways 17–20); Etihad's
  peak is earlier, 14–17. The weekday spread is small (busiest day 1.15–1.28× the quietest)
  [insights_store_timing].
- The App Store sample is mostly US and UK for Qatar Airways (85%) and Etihad (64%), so 17–20 Gulf
  time (13–17 UTC) is a Western morning or afternoon. Emirates' App Store sample is small (253), and
  its weekday spread (1.85×) is noise-prone [insights_store_timing].
- News is left out: feed timestamps sit on the outlet's default hour, not on audience activity.
  YouTube is not in this table because `mentions_analysis.csv` has no video id, so the 48 h
  upload skip can't be applied there.

## 4. Audience personas

Each persona is a filter on platform, topic and language (rules in `config.json` →
`analysis.personas`, topic ids from [topics]). Personas can overlap: an Arabic comment on seats
counts as both Arabic-speaking and enthusiast. "Share" is the share of the airline's audience rows
[insights_personas].

| persona | rule | Emirates | Qatar Airways | Etihad |
|---|---|---|---|---|
| A. Cabin and creator watchers | YouTube + topics T8, T9, T11, T12, T14, T15, T16, T18, T25 | 16.1% (1,295) | 17.6% (1,170) | 17.7% (1,193) |
| B. App users | Google Play + App Store reviews | 27.5% (2,212) | 31.1% (2,063) | **34.3%** (2,316) |
| C. Arabic-speaking audience | language = Arabic | 10.8% (871) | **15.4%** (1,021) | 8.3% (557) |
| D. Sports fans | topics T5 (Man City / Premier League), T23 (F1) | 0.7% (54) | 1.5% (102) | 8.7% (588) |
| none of the above | – | 46.5% | 39.4% | 34.2% |

### A. Cabin and creator watchers (aviation enthusiasts on YouTube). Confirmed.
- **Who**: viewers of flight-review and cabin videos who comment on seats, classes, food, drinks,
  gadgets and the reviewers themselves. **16–18% of every airline's audience** [insights_personas].
- **Where**: YouTube only, mostly English (Arabic 5.2% Emirates, 12.1% Qatar Airways, 4.3%
  Etihad). Main channels: Emirates: Luxury Travel Club, Nonstop Dan, the official channel. Qatar
  Airways: Josh Cahill, The Points Guy / Departures, Lounge Guru. Etihad: Lounge Guru (429 rows),
  Khiz & Eesa, Fly Man Yann [insights_personas].
- **What**: Emirates: seats (T12 21.1%), the channel itself (T8 20.2%), premium economy (T9
  19.3%). Qatar Airways: the reviewers and the "ban" story (T15 19.2%), seats (T12 18.8%).
  Etihad: premium economy (T9 21.0%), food (T11 19.9%), seats (T12 16.6%) [insights_personas].
  Etihad's food (lift 2.5) and Qatar Airways' creator talk (lift 2.6) are distinctive for them
  [distinctive_topics].

### B. App users (Google Play / App Store). Confirmed: the largest persona.
- **Who**: customers managing bookings in the app. **27.5% (Emirates) to 34.3% (Etihad) of the
  audience** [insights_personas].
- **Where**: mostly Google Play UAE (Emirates 88.6%, Qatar Airways 73.9%, Etihad 69.0%), the rest
  the App Store (mostly US and UK for Qatar Airways and Etihad; 40% UAE for Emirates)
  [insights_store_timing]. Arabic only 2.3–8.0% [insights_personas], although Google Play
  was collected in the Arabic and the English UAE locale.
- **What**: the three airlines differ sharply.
  - **Emirates**: mostly praise: easy to use (T1) 38.6% of its store reviews, love/beautiful (T3)
    14.1% [insights_personas]. Ease of use and easy check-in are Emirates' most distinctive topics
    (lift 3.8 and 2.1) [distinctive_topics].
  - **Etihad**: mostly problems: login/OTP (T4) 39.9%, app/booking (T2) 28.3% [insights_personas].
    Login (lift 2.7), currency change (T28, 2.4), bad experience (T19, 2.0) and the app (T2, 1.7)
    are all distinctive for Etihad [distinctive_topics].
  - **Qatar Airways** is in between: app/booking (T2) 26.5%, login (T4) 25.6%, easy to use (T1)
    10.2% [insights_personas, topic_share_by_brand].

### C. Arabic-speaking audience. Confirmed, but it talks little about the product.
- **Who and how many**: 10.8% / 15.4% / 8.3% of audience rows (Emirates / Qatar Airways / Etihad)
  [insights_personas]. Counting low-content comments too (often prayers and short praise) it is
  17.2% / 21.9% / 11.8% of audience comments [brand_overview].
- **Where**: mostly YouTube (Emirates 94.3%, Qatar Airways 83.7%, Etihad 73.1%), on Arabic
  creators: Ossy Flies, حكايات اسكربت and حكاوي (Emirates); Mr Tayaran, Ahmed Elawady and Anas
  Khalid (Qatar Airways); Ossy Flies and Auto Catch (Etihad). Etihad's Arabic audience is the most
  app-based: 26.9% of it on the stores (15.8% Google Play + 11.1% App Store) [insights_personas].
- **What**: blessings and admiration (T7 ماشاء الله: 35.6% / 28.8% / 20.5%), emotional reactions
  (T6) and general airline talk (T0) [insights_personas]. The alcohol topic (T16) is 22.8% Arabic
  [topics]. Few comments are concrete product feedback.

### D. Sports fans (Etihad / Man City). Not a stable persona: one news event.
- Etihad's 8.7% (588 rows) comes almost entirely from one video. 516 of them are on Sky Sports
  News [insights_personas], and 74.1% of the Man City topic comes from that single video about
  Etihad considering legal action [topic_flags, top_videos]. It is very engaging (20.6% popular)
  [engagement_by_topic], but it is a sponsorship news spike, not a lasting audience segment. The
  topic is therefore left out of the distinctive table [topics_left_out].
- Qatar Airways (1.5%, 102 rows) has a small F1 audience: 19 of its sports-fan rows are on the
  FORMULA 1 channel, and F1 (T23) has lift 1.9 for Qatar Airways [insights_personas,
  distinctive_topics]. Not all of these rows are sport, though: 20 are on the Josh Cahill "banned"
  video, where "ban" and "legal action" words pull comments into the Man City topic
  [insights_personas].
- Emirates: 0.7%, negligible [insights_personas].

### The rest (34–47%): general YouTube viewers
About half of the uncovered rows are general airline talk ("best airline", T0: 44.8% / 47.4% /
46.9%), plus reactions (T6) and praise (T3), mostly under the official channels and big creators
[insights_personas]. They are reachable through the same creators as persona A, but have no
specific topic to target.

## 5. Recommendations

### Emirates
1. **YouTube, own channel**: it holds 26.8% of the talk but has the lowest engagement (5.9%
   popular) [brand_overview, by_channel]. Reply to and pin comments, and post content that invites
   discussion (cabin and product reveals rather than announcements).
2. **YouTube, creators**: partner with high-engagement premium-cabin creators (Luxury Travel Club
   12.9%, Bayleigh Daily 13.1%, PureBusiness 13.5%) [by_channel], with seats, premium economy and
   business class as the themes (persona A: T12 21.1%, T9 19.3%; business class lift 1.5)
   [insights_personas, distinctive_topics].
3. **When**: posts and ad bursts live just before **17:00 Dubai** (peak 17–20), with weekends
   slightly busier (Sun, Sat) [brand_overview, comments_by_weekday].
4. **App stores**: use the strength. Ease of use and easy check-in (lift 3.8 and 2.1)
   [distinctive_topics] belong in the store listing and app-install ads. Login is only 7.5% of
   reviews, but keep watching it [insights_personas]. Answer Google Play reviews in the 18–21
   Dubai window [insights_store_timing].
5. **Arabic**: Ossy Flies and Arabic storytelling channels (حكايات اسكربت, حكاوي) reach the
   Arabic audience. Monitor the flight-521 accident video's comment section (286 comments)
   [by_channel, top_videos].

### Qatar Airways
1. **Reputation first**: its most engaged independent venue is Josh Cahill's "Still BANNED by
   QATAR AIRWAYS?" video (22.9% popular), and creator talk (T15) is its most distinctive topic
   (lift 2.6, 20.9% popular) [by_channel, top_videos, distinctive_topics, engagement_by_topic].
   Track creator controversies and respond publicly rather than leaving the story to the creators.
2. **YouTube, own channel**: keep it bilingual. It is the most engaging official channel (16.5%)
   and a third of its audience writes in Arabic [by_channel].
3. **When**: just before **20:00 Doha** (peak 20–23), Sundays and Saturdays. **Friday is the
   quietest day** (25% below Sunday) [brand_overview, comments_by_weekday].
4. **Topics**: F1 (lift 1.9) and headphones/Wi-Fi (lift 1.6) are distinctive [distinctive_topics].
   F1 sponsorship and connectivity content fit YouTube, though the F1 audience is small (54 rows).
5. **App stores**: app/booking (26.5%) and login (25.6%) issues dominate [insights_personas]. Its
   reviews draw "helpful" votes far more than the others' (12.8% popular) [engagement_by_content_type],
   so reply visibly. The App Store audience is mostly US/UK, so staff replies across 17–20 Doha and
   the Western daytime [insights_store_timing].
6. **Arabic**: the largest Arabic share of the three (15.4% of audience rows) [insights_personas].
   Mr Tayaran, Ahmed Elawady and Anas Khalid are the Arabic creators to work with. One of Mr
   Tayaran's videos, "كيف الخطوط القطرية خدعت أستراليا ؟" ("How Qatar Airways tricked Australia?"),
   is worth monitoring [by_channel, top_videos].

### Etihad
1. **App stores are the priority**: app users are 34.3% of Etihad's audience, and login/OTP (39.9%)
   plus app/booking (28.3%) make up two thirds of its store reviews [insights_personas]. Login,
   currency change, bad experience and the app are all distinctive for Etihad [distinctive_topics].
   Fix login/OTP and currency selection first, then announce the fixes in release notes and in
   replies to reviews.
2. **When to reply on the stores**: Google Play peaks **14–17 Abu Dhabi** and is busiest on
   Tuesdays. The App Store (mostly US/UK) peaks at 17–20 Abu Dhabi time [insights_store_timing].
3. **YouTube, creators**: 94% of the talk is off the official channel [brand_overview]. Lounge Guru
   is the main venue (1,214 comments over 5 videos, 11.6% popular) [by_channel]. Lead with premium
   economy (most engaging Etihad topic, 15.6%) and food (lift 2.5) [engagement_by_topic,
   distinctive_topics].
4. **When**: just before **19:00 Abu Dhabi** (peak 19–22), Tuesdays and Saturdays
   [brand_overview, comments_by_weekday].
5. **Sports**: treat Man City as event monitoring, not a targeting segment. The one Sky Sports News
   video drew 730 comments at 20.4% popular [by_channel, topic_flags]. Prepare statements for
   sponsorship news.
6. **Arabic**: the lowest Arabic share (8.3%) [insights_personas]. Ossy Flies and Auto Catch are
   the channels, and a quarter of the Arabic audience is on the app stores, so answer Arabic
   reviews in Arabic.

### Per platform

| platform | who is there | what to do | when (home time) | topics to address |
|---|---|---|---|---|
| YouTube, independent creators | personas A, C and general viewers; 73–94% of YouTube talk [brand_overview] | sponsor or partner, in-stream ads on their videos, reply in their comment sections | before the peak: Emirates 17:00, Qatar Airways 20:00, Etihad 19:00 [brand_overview] | cabins, seats, premium economy, food; creator controversies (Qatar Airways) |
| YouTube, official channels | Emirates 26.8%, Qatar Airways 12.5%, Etihad 6.2% of talk [brand_overview] | Emirates: raise engagement (5.9%); Qatar Airways: keep bilingual; Etihad: grow | same | product reveals; Arabic versions |
| Google Play (UAE) | persona B, 69–89% of reviews [insights_personas] | reply to reviews, release notes, app-install ads | Emirates 18–21, Qatar Airways 17–20, Etihad 14–17 [insights_store_timing] | Etihad and Qatar Airways: login, booking; Emirates: ease of use |
| App Store (mostly US/UK) | persona B, 11–31% of reviews [insights_personas] | same, staffed in Western daytime | 17–22 Gulf time ≈ 13–18 UTC [insights_store_timing] | same |
| Arabic YouTube creators | persona C [insights_personas] | partner with Arabic creators, Arabic replies | as YouTube | aspirational and emotional content; monitor accident and controversy videos |

## Limits

- Capped samples: channel and comment counts show where talk happens, not audience size
  ([share_of_voice] gives reach).
- Persona rules use topic ids chosen by hand from [topics]. They overlap, and their sizes depend on
  the topic model (topic coherence and validation are in `evaluation.md`).
- No sentiment: praise and complaint come from topic words only.
- App Store samples are small (253–717 reviews per airline), and weekday patterns there are noisy.
- YouTube weekdays are UTC days [comments_by_weekday]; at a +3/+4 h offset only late-evening
  comments shift by a day.
