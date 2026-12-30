# Week 2: English and multilingual models, results

Trained on the night of 22 December 2026 with `tools/train_english.py train`: 33 runs, 79 minutes on an RTX 3060 Laptop.
The official test was run once, on 24 December 2026, after the choice was locked in git (`26394ea`).

## Official test

Numbers as they came out of `tools/test_english.py test` (all details: `week2_test_results.json`). Brackets are 95%
intervals from resampling whole reviews.

| Metric | Dev | Restaurants 2016 (676 sentences) | Hotels 2015 (266 sentences) |
|---|---|---|---|
| A, categories, micro-F1 | 0.779 | **0.770** [0.739, 0.800] | **0.467** [0.413, 0.523] |
| A, 9 aspects, micro-F1 | 0.844 | **0.828** [0.799, 0.856] | **0.549** [0.493, 0.599] |
| B, accuracy | 0.922 | **0.886** [0.861, 0.908] | **0.847** [0.789, 0.900] |
| B, macro-F1 | 0.794 | **0.755** [0.693, 0.800] | **0.662** [0.586, 0.738] |
| C, exact span F1 | 0.887 | **0.872** [0.832, 0.914] | **0.766** [0.722, 0.821] |
| C, partial span F1 | 0.916 | **0.916** | **0.810** |
| End to end, 9 aspects, F1 | 0.778 | **0.719** [0.684, 0.755] | **0.473** [0.412, 0.527] |

B on the tests covers every gold opinion, including conflicting ones; dev leaves those out. B and C are given the
correct category; only the end-to-end row uses predicted ones. Restaurant food and drinks are merged into our own
categories, so these are not comparable with published SemEval scores.

F1 per aspect (support in brackets):

| | Place | Food, drinks | Service | Price | Facilities | Location | Rooms | Room amenities | Cleanliness |
|---|---|---|---|---|---|---|---|---|---|
| Restaurants | 0.749 (173) | 0.881 (273) | 0.860 (145) | 0.845 (44) | 0.739 (57) | 0.696 (13) | none | none | none |
| Hotels | 0.692 (77) | 0.773 (18) | 0.718 (52) | 0.754 (30) | 0.244 (31) | 0.650 (24) | **0** (40) | **0** (2) | **0** (22) |

## Known limitations

* **Neutral is weak.** English dev has only 8 neutral opinions and the training file 101 of 2,507 (4%), so neutral could
  be neither learned well nor tuned reliably. Test F1 is 0.514 on restaurants (44 examples; 19 found) and 0.286 on
  hotels (12 examples; 5 found). Missed neutral opinions on the restaurant test were mostly called negative (19 of 25).
* **English hotels do not work well enough.** The models learned from restaurants only: 123 of the 339 hotel opinions (36%) are
  in categories that never occur in the training data. Rooms, room amenities and cleanliness are never predicted, and
  facilities are predicted 92 times where 31 are correct labels. Do not present English hotel analysis as a working
  feature.
* **Sentences that mix praise and complaints are weak.** When one restaurant test sentence has opinions with different
  polarities (42 sentences, 96 opinions), polarity accuracy is 0.583, against 0.924 for the rest. The model often gives
  the whole sentence one polarity: "The pasta was delicious but the waiter was rude" gets negative for the food too. Hotels
  show the same (0.463 against 0.919). Counted afterwards from the saved test predictions; the test was not run again.
* The hotel test is 30 reviews, so its intervals are wide.

## Clause rule for mixed sentences (added after the official test)

`app/clauses.py` splits a sentence at contrast words (but, however, although, while, yet / لكن، بس، بينما، إلا أن) and takes
the polarity of an aspect from the clause with its predicted target word. No retraining. On dev the plain rule helped
English but hurt Arabic (5 fixed, 15 broken), so two conditions were added, both chosen on dev:

1. Another aspect must have its target in a different clause ("clean but simple" is one opinion, not two).
2. Only positive to negative changes, or the reverse, are accepted; neutral is left alone.

The rule was then committed (`7b1f4b4`) and measured. The official results above are unchanged and stay the reference:
the rule was written after seeing that the 58% group was weak, so this is a follow-up, not a second blind test.

| | Restaurants EN 2016 | Hotels AR 2016 | Hotels EN 2015 (off in the app) |
|---|---|---|---|
| Mixed sentences, accuracy | 0.583 to **0.615** (96 opinions) | 0.701 to **0.702** (541) | 0.463 to 0.444 (54) |
| All opinions, accuracy | 0.886 to **0.889** | 0.8917 to **0.8921** | 0.847 to 0.844 |
| Macro-F1 | 0.755 to **0.758** | 0.7712 to **0.7713** | 0.662 to 0.660 |
| End to end, 9 aspects, F1 | 0.719, unchanged | 0.6808 to **0.6813** | 0.473, unchanged |
| Opinions fixed / broken | 5 / 2 | 4 / 3 | 0 / 1 |

**The gain is small and could be chance** (a net 3 of 859 English opinions, 1 of 2,604 Arabic). Only 52 of the 96 mixed
English opinions are in a sentence with one of these words, and many have no target word or share a clause. Mixed
sentences therefore remain a known weakness. Details: `clause_results.json`, `tools/test_clauses.py`.

The rule runs in "Analyze a review" and in uploads. The demo database and the saved agent runs were made without it.

## The agents in English

`app/agent.py` answers in the language of the question (here on the hotel data; the restaurants are in [ENGLISH_DEMO.md](ENGLISH_DEMO.md)). Arabic
questions keep the evaluated Analyst prompt; English ones get the same rules in English wording, and the 20 demo hotels can be named in English. Live
runs with Qwen3-4B (`tools/test_agent_language.py`, `agent_language_results.json`). Before: 24 and 25 December 2026. After: 29 December, with the
[rules about percentages](#rules-about-percentages) below.

| | English, 17 questions: before | after | Arabic, 26 questions: before | after |
|---|---|---|---|---|
| Percentages shown that are right | 50 of 52 | 51 of 51 | 63 of 70 | 64 of 64 |
| Quotes shown that are letter for letter in the cited review | 16 of 16 | 16 of 16 | 48 of 48 | 38 of 38 |
| Citations shown that a tool really returned | 16 of 16 | 16 of 16 | 58 of 58 | 47 of 47 |
| Task success | 17 of 17 | 17 of 17 | 24 of 26 | 24 of 26 |
| Answer in the question's language | 17 of 17 | 17 of 17 | 26 of 26 | 26 of 26 |
| Drafts: the first one passed the Verifier | 9 of 13 | 9 of 13 | 8 of 20 | 8 of 20 |
| Answers shown with a warning | 0 | 0 | 4 | 0 |
| Seconds per question, mean and longest | 26 and 57 | 26 and 60 | 50 and 220 | 40 and 121 |

"Right" percentages: a tool gave this share for the aspect and the polarity that the line names, with this n. A second script, which reads the database
and shares no code with the rules, agrees on every percentage in the table.

* **Not a blind test.** The English prompts were corrected on these 17 questions, the Arabic planner was changed because of T09 and T14, and the rules
  about percentages were made with the answers to all of them, so the results are optimistic. The LLM does not sample: the same prompts give the same
  answer, so after a change that touches only some runs, only those were run again.
* **New questions**, 13 in English and 13 in Arabic, each written before it was first asked. Ten were asked first: 7 right. E2 and E4 named the
  wrong aspect as the biggest problem without a warning, because the LLM had not looked at the ranking; F4 (whose prices do guests like better?) was
  refused, although the data can answer it. A rule fixed E2 and E4. The next four (E6, E7, F6, F7) were right at once, but F6 gave
  the share of the rooms under "cleanliness of the rooms", and the second check doubted a right ranking in F7. The rules were changed once more. The
  next four (E8, E9, F8, F9) were asked once, on that code: 4 of 4 right by reading, F9 with a warning. In the file E9 counts as wrong,
  because the automatic score takes the words "غير متوفر" in a quoted review for a refusal.
* **Questions about prices** (F4). The prompt of the course project says that there are no prices in money, and the Planner refused opinions about
  prices for the same reason. Now a question with a word about prices gets a note that tells the two apart (`PLANNER_PRICE`); all other questions
  keep their prompt. Answering them showed three more problems, all in comparisons: the Verifier wanted the biggest problem of the hotel first; the
  LLM mixed up which hotel is better when guests dislike the prices of both; and so did the second check. Now the ranking rule accepts the aspect that
  the question names, `compare_hotels` names the hotel whose prices guests like more, and the second check cannot overrule that.
  The eight new questions (E10 to E13, F10 to F13) were used to find these problems, so their result is not proof for other questions. Now the
  two about money are refused and the six comparisons are right by reading; the file counts F13 (whose prices annoy guests more?) as wrong, because
  its summary names the hotel with the better prices. F10 has a warning. In a trial of the Planner alone it still refused one of 12
  questions about opinions on prices, a comparison with "سعره مناسب أكتر".
* Four of the 30 saved tasks are in English, so the Arabic column has 26. The saved evaluation of the course project had 21 of 26 right, and 28 of its
  35 quotes were letter for letter in their review. The two
  failures, before and after, are T18 and T19: both name the right aspect in words that the automatic score does not know ("غرف الفندق").
* **Correction.** An earlier version of this page said that all 17 English quotes were found in their review. That was a
  fuzzy match. The strict rule finds 2 altered quotes in those runs and 7 in the saved Arabic ones, for example "4" for "٤".
* **Quote rule.** The Verifier rejects a quote that is not an exact part of the title, the body or a returned sentence of the
  cited review; only a "..." marking a cut at either end is ignored. From three words on, a quote without a citation must be in
  a returned review. In the drafts of the 43 questions it rejected 0 altered quotes in English and 3 in Arabic,
  next to 4 and 14 invented citations.
* **Last step without the LLM.** `remove_unverified` repeats the checks of citations, quotes and percentages on the final answer, and on the saved runs
  that the app shows. If every draft was rejected, the first one that is valid without its bad sentences is shown; if there is none,
  the answer carries a warning.
* **Trace.** Every draft is labelled "Rejected by verifier", "Accepted by verifier" or "Draft, not checked yet".
* **Planner.** In both languages it is told that the data has the number and the shares of opinions for every hotel and
  aspect. This fixed the English count question and two Arabic comparisons that it refused (T09, T14). `aspect_summary`
  ignores an extra `aspect` argument, which the LLM often sends; the error made it give up on a comparison.
* **Traveller filter.** After the planner change the Analyst answered T08 for solo travellers only (3 reviews of 300), which
  nobody had asked for. Tools now ignore that filter unless the question names a type of traveller.
* Refusal reasons are in the question's language. With the agent, both review pipelines and search loaded, the app used 5.7 of
  the 6 GB on the GPU.

### Rules about percentages

The rules of the course project (`runtime.py`) only ask whether a number occurs in a tool result. Reading the 53 answers of 24 and 25 December again
showed what that lets through: 9 of 139 percentages, in 5 answers.

| Answer | What it said | What the tools said |
|---|---|---|
| T19 | "المواقف: 94.7% سلبي" (parking), and the same for the air conditioning and the furniture | 94.7% is the share of all opinions about room amenities |
| T21 | 87% unhappy with the internet, n=87 | 87 is the number of complaints about all facilities: 77.0% of 113 |
| T07 | "14.3% محايد (n=1)" and "1% مختلط (n=1)" | 1 of 9 opinions: 11.1% each |
| T11 | "below 5% in both cases" | 3.6% and 8.4% |
| T02, T21 | "93.8% of guests" | 93.8% of the opinions; one guest can give several |

Since 29 December 2026 `app/agent.py` checks this with code, for the hotels and the restaurants, in Arabic and in English:

* A percentage must be the share that a tool gave for the aspect and the polarity that its line names, with the right n. When the
  Verifier rejects one, it tells the LLM the right value, if the tools gave it.
* A line that names no aspect is read as going on about the question or the line above. "55.0% negative" under "the cleanliness of the rooms" is
  rejected, because 55.0% belongs to the rooms and cleanliness has 52.9%.
* A share belongs to the opinions about an aspect: not to guests, and not to one word of the reviews such as "parking" or "المواقف". For such a word
  only the number of complaints is known, and "87 complaints about the internet" is rejected when 87 is the number for all facilities.
* The biggest problem of a hotel must come from `priority_score`. Without that tool the LLM guessed the rooms in E2 and E4 (above).
* Some habits of the LLM are corrected without a new draft: "70.5% negative (n=103)" with the number of complaints as n becomes "(103 of 146)", "of
  reviews" becomes "of opinions", a quote with the same letters as its review gets its exact text ("لا يوجد" for "لايوجد"), a repeated line is dropped, and so is
  a placeholder such as "[R:unavailable]".
* The second check, by the LLM, no longer counts a rejection as a pass when its text was cut off (5 of 24 checks in the course evaluation were cut-off
  rejections), and it cannot overrule the ranking of `priority_score`, which code compares with the summary.
* An empty draft never passes.

The prompt of the Analyst did not change, and of the tools only `compare_hotels` for prices.

What the rules do not see:

* **The second number of "58% vs 36%".** Since the last change a percentage must belong to the hotel or restaurant that the text gives it to; before,
  one line gave Hilton Jeddah's 88% negative to Makkah Hilton (92.8%), and it was accepted. In "X is better (58% vs 36%)" the text does not say whose
  the 36% is, so any share of the compared hotels passes, as long as aspect and polarity fit. To measure this, the share of one hotel was put in the
  place of another one's in the saved comparisons: the rule saw 212 of 225, and the ones it missed were nearly all of this form. It rejects none of
  the 445 saved answers that were accepted before. It checks percentages only, not whose number of complaints a line gives.
* Unclear names of aspects. F7 calls the equipment of the rooms "خدمات الغرفة" (room services); its 97.3% is right for the equipment.
* A question about the biggest problem in words that `RANKING_RE` does not know.
* A line that names an aspect next to a narrower word, such as "المرافق، خصوصا المواقف: 77%".
* What other numbers without a percent sign count. C1 says "97 guests": the tool counted 97 opinions, and they come from 92 reviews.
* A paraphrase of a review without quotation marks, and what the LLM concludes from the numbers. F6 calls 55.0% for the rooms the highest
  negative share; room amenities have 76.5%. T06 calls 37.8% "of the positive opinions about the
  price", which makes no sense; the number is right.

## In the app

English is on for **restaurants** (`app/english.py`), the only business type it was measured on. Since 29 December 2026 cafés use the same
models as an experiment ([CAFE_RESULTS.md](CAFE_RESULTS.md#in-the-app)). Hotels and clinics still count and skip English sentences.
Any sentence with an Arabic letter goes to the unchanged Arabic models. On dev the app gives the same 380 (sentence,
category, polarity) predictions as the measured code. Without `data_local/models_en` the app stays Arabic only.

## Training data and dev

Data: SemEval-2016 English restaurants, 1,635 training and 293 dev sentences, split by review. Sentences that also occur
in the two official tests were removed, ignoring case and punctuation. XLM-R also gets the Arabic hotel training data,
with the same split as the Arabic models. The data is for academic, non-commercial use; the weights stay in
`data_local/models_en/`, outside git.

Metrics: Task A macro-F1 over the 9 categories that occur in English dev (threshold tuned on the same dev set), Task B
macro-F1, Task C exact span F1. Dev also chose the epoch, learning rate and seed, so these scores are optimistic.

## English: RoBERTa against DeBERTa-v3 (seed 42, best of 3 learning rates)

| Task | RoBERTa | DeBERTa-v3 | Better one, 3 seeds: mean (range) |
|---|---|---|---|
| A, aspects | **0.682** (5e-5) | 0.659 (3e-5) | RoBERTa 0.713 (0.682 to 0.732); micro-F1 0.787 |
| B, polarity | **0.768** (3e-5) | 0.759 (2e-5) | RoBERTa 0.772 (0.754 to 0.794) |
| C, target words | 0.845 (3e-5) | **0.884** (5e-5) | DeBERTa 0.881 (0.872 to 0.887) |

* Task C is a clear win for DeBERTa. For A and B the gap between encoders is smaller than the range between seeds of one
  encoder, so they are close to a tie; only the winner got extra seeds.
* English dev has only 8 neutral opinions out of 334. Neutral F1 (0.46 to 0.53 for the chosen setting) and therefore
  Task B macro-F1 can move a lot on one or two examples. Accuracy was 0.898 to 0.922.

## One multilingual model: XLM-R (word embeddings frozen, 3 seeds, mean)

| Task | English: XLM-R | English: best above | Arabic: XLM-R | Arabic: AraBERT, same dev split |
|---|---|---|---|---|
| A | 0.697 | 0.713 | 0.344 | **0.435** (3 seeds) |
| B | 0.741 | 0.772 | 0.749 | **0.783** (3 seeds) |
| C | 0.853 | 0.881 | **0.596** | 0.575 (1 seed) |

* XLM-R is lower on English in all three tasks, and clearly lower on Arabic aspects. The frozen embeddings and the
  untuned learning rate may cost it some of that.
* It scores slightly higher than AraBERT on Arabic target words, although its tokenizer limits it to 0.863 there. AraBERT
  has one seed for this task, so this is a hint, not a conclusion. The Arabic models stay unchanged.

## Locked choice (approved by Youssef before the official test)

RoBERTa for Tasks A and B, DeBERTa-v3 for Task C, and AraBERT unchanged for Arabic. Checkpoints: `roberta_A` (seed 44),
`roberta_B` (seed 44), `deberta_C` (seed 43).

Check: all nine saved checkpoints were reloaded and scored on dev again. The English scores matched exactly; XLM-R's
Arabic scores differed by at most 0.001.
