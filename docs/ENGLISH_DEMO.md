# English demo: 20 restaurants

Made on 29 December 2026 for visitors who do not read Arabic. The first demo had 20 hotels with Arabic reviews only. Now the English page
opens on real English reviews: the example review, the dashboard, the example question and the saved agent runs. The Arabic hotels are the
second choice, and the Arabic page still opens on them.

## Source and licence

[PT-EN Zomato dataset](https://data.mendeley.com/datasets/448d7kts3k/1), Mendeley Data, version 1, 5 August 2024,
[doi:10.17632/448d7kts3k.1](https://doi.org/10.17632/448d7kts3k.1), by Marcos Silva, Daniel De Olival, Alexandre Branco, Fábio Mendonça,
Sheikh Shanawaz Mostafa and Fernando Morgado-Dias. Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It allows reuse,
commercial use included, if the source is credited and the changes are named. The app shows both under the dashboard and the agent.

Zomato Portugal collected the reviews (April 2014 to September 2022). `text` is what the customer wrote; machine translations are in other
columns and are not used. The file has 23,505 reviews in English.

## What was changed

* **Selection:** the 20 restaurants with the most English reviews of five words or more. Cafés and pastry shops are left out, because our
  English models learned from restaurants. Reviews that are partly Portuguese or Spanish are left out too. Result: 1,357 reviews (one is an exact duplicate and is skipped).
* **Restaurant names are replaced** by a made-up name and the kitchen, such as "Willow (Italian)". Inside the text they became `[restaurant]` (234 times).
* **Names of people are hidden** as `[name]` (74 times): staff, owners and reviewers. Public figures such as Anthony Bourdain stay. The columns about users are never read.
* Backslashes before quotation marks are removed. Spaces around punctuation marks are tidied: "good , friendly" became "good, friendly".
  No word was changed, and spelling mistakes stay.
* The list of real names stays on this machine (`data_local/zomato_pt_en/names.json`). A determined reader could still find the original review
  in the public dataset: this keeps the demo from pointing at a business, it is not anonymisation.

## How good are the predictions here?

There are no human labels for these reviews, so there is no accuracy figure for them. What we have:

* The official test of the same models, on other restaurant reviews: F1 0.719 ([WEEK2_RESULTS.md](WEEK2_RESULTS.md)). The app shows this number.
* **Do the opinions follow the stars that the customers gave?**

| Stars | Reviews | Positive opinions | Negative opinions | Mostly positive reviews | Mostly negative reviews |
|---|---|---|---|---|---|
| 1 to 2.5 | 121 | 18.0% | 78.5% | 6.6% | 87.6% |
| 3 to 3.5 | 99 | 42.2% | 50.2% | 37.4% | 48.5% |
| 4 to 5 | 1,135 | 85.7% | 11.8% | 94.3% | 3.3% |

* **80 random predictions, read one by one by an AI (Claude), not by a person:** aspect and sentiment were both right in 65 (81%). This says
  nothing about opinions that the models missed.
* **Prices are the weakest part. Of 60 random price complaints, read the same way, only 32 were complaints.** The others praise the price
  ("Reasonable price") or only mention it ("About 10 euros"). The official test shows the same weakness, but smaller: the sentiment is right for
  81.2% of its 48 price opinions, against 88.6% overall. The app says this next to English results, and the agents read it with every result. A
  fix needs more labelled sentences about prices; the English training data has 190.

Other mistakes seen while reading: a dish that is only mentioned counts as a complaint; a sentence with praise and a complaint gets one label;
"The parking here is crazy!" counts as service and ambience; "I don't know how they got this much good reviews" counts as praise.

The database holds 6,533 sentences and 7,590 opinions. All counts: [stats.json](../demo_en/stats.json).

## The agents on this data

The same Planner, Analyst and Verifier as for the hotels, with the same language model (Qwen3-4B, on the laptop). `runtime.py` speaks of hotels in its
prompts and tools; `app/restaurants.py` translates what the language model reads and writes, so no answer talks about hotels.

Code compares each answer with the database. There are two sets of questions, both written before they were asked and not changed after it:

* **New:** 12 questions (10 English, 2 Arabic), first asked when the code was finished: 12 of 12 were right. Later the same day the rules below also went
  to the hotel agent and became stricter, so the 10 questions whose drafts could change were asked again (N02, N03, N05, N11, N12 and five old ones). The
  other 23 answers pass the final rules as they are. R04, R14 and N02 were asked once more after a change for questions about prices.
* **Old:** 21 questions (18 English, 3 Arabic) that were asked again and again while the code was being finished. In those runs 68 of
  69 answers were right by the ranking of that time, and one was empty. They served to find the mistakes below, so their result is not proof for
  other questions.

| Questions | New | Old |
|---|---|---|
| A share of opinions | 2 of 2 | 4 of 4 |
| A number of opinions | 2 of 2 | 2 of 2 |
| Comparing restaurants | 2 of 2 | 4 of 4 |
| What to fix first, and why | 3 of 3 | 5 of 5 |
| What the data cannot answer: must be refused | 2 of 2 | 5 of 5 |
| An open question: must cite a review | 1 of 1 | 1 of 1 |
| **All** | **12 of 12** | 21 of 21 |
| Citations of a review that a tool returned | 14 of 14 | 29 of 29 |
| Quotes that are exact copies (one was shortened and ends with ...) | 14 of 14 | 31 of 32 |
| Answers in the language of the question | 12 of 12 | 21 of 21 |
| Drafts: the first one passed the Verifier | 8 of 10 | 12 of 16 |
| Seconds per question, mean and longest | 22 and 51 | 26 and 74 |

What the check does not count, found by reading all 33 answers:

* N11 asks how many opinions there are. The answer has the number only as "(n=229)", next to its share of positive opinions.
* R02 writes "No negative complaints" next to "2.2% negative". A01 says that there are no specific complaints, but it did not look for any.
* R06 names the right restaurant, but quotes only complaints as its evidence that customers like the food there.
* R04 and N02 are right, but give the shares of more than what was asked, or leave out the positive one.

What reading the answers of the old set showed earlier, and what the code does about it (`app/agent.py`, so the hotels have it too, except for the pasted
review and the order of the aspects):

* **Right numbers in the wrong place,** such as "0% neutral" for an aspect with 8.7%, because another aspect has 0%. The shared rules accept every
  number that a tool returned. Here a percentage must be the share that a tool gave for the same aspect and polarity, and n must be its sample size. It
  is a share of opinions: "90.8% of the reviewers" is rejected, and so is a share for a single word such as "parking".
* **"65.2% negative (n=45)"** with the number of complaints as n becomes "(45 of 69)", and "30% of reviews" becomes "30% of opinions".
* **Good quotes were rejected** for a space ("good , friendly") or a capital letter ("Arrogant staff"). The spaces are tidied in the data, and a quote
  gets the capital letters of its review.
* **A rejection counted as a pass.** The language model checks each draft too, and the shared code accepts the draft when the text of that check cannot
  be read. In 3 of 56 checks the text was a rejection that had been cut off. Now it stays a rejection, and the check is asked for a short text.
* **A pasted review.** The language model turned the confidence of our models into "88.2% negative (n=1)", or went on to other restaurants. Now code
  writes this answer from the output of the models, in the language of the words around the review.
* **An empty answer,** once, when the language model had used all of its 8 tool calls. Now it is asked again, and an empty draft never passes.
* **What to fix first.** The shared formula put food first at Linden (42 complaints, 30.0% negative) by 0.02 points, although service is worse in both
  (44 complaints, 61.1%). Now such an aspect comes first. This changed the first place at this one restaurant and lower places at four others.
* **A right answer was doubted:** the language model, as a second Verifier, wanted the aspect with the highest negative share first. Code already
  compares the answer with the ranking, so such an objection is dropped.

What these rules changed for the hotels, and what they do not see: [WEEK2_RESULTS.md](WEEK2_RESULTS.md#rules-about-percentages).

## Rebuild

```bash
python tools/build_english_demo.py          # data_local/zomato_pt_en/PT-EN Zomato Dataset.zip, names.json and the English models; about 1 minute
python tools/test_agent_restaurants.py      # the 33 questions with the real language model; about 15 minutes on the RTX 3060
```

Download the dataset by hand from its page; the site does not let programs fetch it. The tool refuses any other file (SHA-256).

| File in `demo_en/` | Content |
|---|---|
| `reviews.csv` | the 1,357 reviews with hidden names |
| `sample_upload.csv` | the five restaurants with the lowest ratings (259 reviews), ready for the upload tab |
| `absa.sqlite`, `e5_embeddings.npy` | the results of our models and the search index, in the format of the hotel demo |
| `traces/` | three real agent runs, shown as saved runs |
| `stats.json` | source, licence, changes and counts |
