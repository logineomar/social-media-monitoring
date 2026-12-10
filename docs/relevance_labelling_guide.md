# Relevance labelling guide

Files (in `data/labelled/`):

| File | Who | Rows |
|---|---|---|
| `relevance_gold_TODO_A.csv` | Annotator A (Lujayn) | 300 |
| `relevance_gold_TODO_B.csv` | Annotator B (a second person) | 100 of the same rows, in a different order |

Rules for the process:

- Do **not** open `relevance_gold_key.csv` while labelling. It contains the rule filter's decisions, and seeing them would bias your labels.
- B must not see A's file, and A must not see B's.
- Before starting, write your name in the `annotator` column (replace "A" or "B").
- Open the file in Excel. It is UTF-8 with a BOM, so Arabic displays correctly. Save it as CSV UTF-8.

## The question

> **Is this text about the airline named in the `brand` column?**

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
- **No real content, even under an airline video:**
  - greetings and "first!"
  - religious phrases ("سبحان الله", "ماشاءالله")
  - "nice video", or praise for the YouTuber only
  - spam, or questions about the song in the video

## Edge cases

| Text | Label | Why |
|---|---|---|
| "Love your videos, which camera do you use?" under an Emirates video | 0 | about the YouTuber |
| "Which seat is this, the A380?" under an Emirates video | 1 | about the airline's product |
| "Arsenal beat Chelsea at the Emirates" | 0 | the stadium |
| "Emirates and Arsenal extend shirt sponsorship" | 1 | the airline as a sponsor |
| "UAE aviation sector grows 10%" | 0 | unless the airline is named |
| An app review with no airline words ("keeps crashing at login") | 1 | a review of the airline's app |
| "طيران قطر" news about Qatar Airways | 1 | |
| "قطر" meaning the country | 0 | |

## After labelling

Run `python scripts/eval_relevance.py`. It reports:

- Cohen's kappa between A and B (above 0.6 is usually seen as substantial agreement), and the rows where you disagree. Talk these through and correct A's file if A was wrong; A's file is the gold standard.
- Precision, recall and F1 of the rule filter, and of the GRU once trained, overall and per brand, source, language and origin.
