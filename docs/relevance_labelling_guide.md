# Relevance labelling guide

Files (in `data/labelled/`):

| File | Who | Rows |
|---|---|---|
| `relevance_gold_TODO_A.csv` | the rows to label (blank labels) | 300 |
| `relevance_gold_LLM_round1.csv` | first labelling by the LLM assistant, with the first version of this guide | 300 |
| `relevance_gold_human_check.csv` | human check: a random 50 of the first labels, checked by Lujayn | 50 |
| `relevance_gold_LLM.csv` | **final labels**: all 300 rows relabelled by the LLM with the clarified guide (11 Dec) | 300 |

No second human check was made of the relabelled rows (see methodology §8 and §12).

The plan originally had a second human annotator (file B); this was dropped (see
docs/methodology.md §8).

Rules for the process:

- Do **not** open `relevance_gold_key.csv` while labelling. It contains the rule filter's decisions, and seeing them would bias the labels.
- Open the files in Excel. They are UTF-8 with a BOM, so Arabic displays correctly. Save as CSV UTF-8.
- **Human check:** for each row of a check file, read `text` and `context_title`, then write in `human_agrees` `1` if the LLM's label (`llm_is_relevant`) is right under the rules below, `0` if it is wrong, or leave it blank if you are unsure. Add a reason in `notes` when you disagree.

## The question

> **Is this text about the airline named in the `brand` column, or audience engagement with content
> about that airline?**

Write `1` (yes) or `0` (no) in `is_relevant`. If you really cannot decide, leave the cell empty and write the reason in `notes`; empty rows are left out of the evaluation.

Judge each row for **its own brand only**. A comment about Emirates in a row whose brand is "Etihad" is `0`.

## 1 = about the airline

- **The airline's own services:** its flights, cabins and seats, crew, food, lounges, baggage, delays, prices, routes.
- **Its app and website:** booking, check-in and other app reviews.
- **Its loyalty programme:**
  - Emirates: Skywards
  - Qatar Airways: Privilege Club
  - Etihad: Etihad Guest
- **The airline as a business:** company news, results, orders for aircraft, legal action, partnerships.
- **The airline as a sponsor:** for example "Emirates renews its Arsenal deal".
- **Comparisons that name the airline:** "Qatar is better than Emirates" is `1` for both brands.
- **Comments that refer to the airline through their video.** Use `context_title` to see what the comment answers: "the seat looks amazing" under a video titled "Emirates A380 first class" is `1`.

## 0 = not about the airline

- **Another meaning of the name:**
  - the country or one of its emirates ("United Arab Emirates", "الإمارات" meaning the country)
  - a stadium: Emirates Stadium, "the Emirates" (Arsenal), Etihad Stadium, "the Etihad" (Man City)
  - a bank: Emirates NBD, Qatar National Bank
  - a mall, a hotel or a club: Mall of the Emirates, Emirates Palace, نادي الاتحاد
  - a train: Etihad Rail, قطارات الاتحاد
  - Qatar the country
- **Only about another airline**, or about air travel in general with no link to this one.
- **Spam or self-promotion**, even under an airline video: "will my channel be monetized?", links,
  ads, "check out my channel". This is the one exception to the rule below.

## Comments and replies under a video (clarified 11 Dec 2026)

**A comment or reply under a video about this airline is `1`, whatever it says (praise or questions
for the YouTuber, greetings, prayers, jokes); it is `0` only if the video itself is not about this
airline (another airline, a stadium, a club, the country), or if it is spam / self-promotion.**

(The first version of this guide labelled greetings, prayers and YouTuber praise `0`. The human check
of round 1 disagreed on 12 such rows, so the definition was changed; see methodology §8. Rows with no
opinion about the airline are kept as relevant and marked `low_content` in `mentions.csv` instead.)

## Edge cases

| Text | Label | Why |
|---|---|---|
| "Love your videos, which camera do you use?" under an Emirates video | 1 | engagement with a video about the airline |
| "اللهم صل على محمد" under an Emirates flight review | 1 | engagement with a video about the airline |
| "Will my channel be monetized?" under an Etihad video | 0 | self-promotion |
| "Nice video" under a video about Etihad Stadium | 0 | the video is not about the airline |
| "Which seat is this, the A380?" under an Emirates video | 1 | about the airline's product |
| "Arsenal beat Chelsea at the Emirates" | 0 | the stadium |
| "Emirates and Arsenal extend shirt sponsorship" | 1 | the airline as a sponsor |
| "UAE aviation sector grows 10%" | 0 | unless the airline is named |
| An app review with no airline words ("keeps crashing at login") | 1 | a review of the airline's app |
| "طيران قطر" news about Qatar Airways | 1 | |
| "قطر" meaning the country | 0 | |

## After labelling

Run `python scripts/eval_relevance.py`. It reports:

- The LLM–human agreement on the checked rows (agreement rate and Cohen's kappa; above 0.6 is usually seen as substantial agreement) and the rows where the human disagreed. Those rows take the human's label.
- Precision, recall and F1 of the rule filter and of the GRU, overall and per brand, source, language and origin.
