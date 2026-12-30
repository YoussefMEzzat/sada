# Cafés: before and after training

The café models of 29 December 2026 are [below](#after-training-29-december-2026), and so is [their place in the app](#in-the-app).
This first part is the starting point.

## Before: the hotel models on café reviews

Measured on 22 December 2026 with `tools/measure_cafe.py`. No training and no tuning: these are the models as they are.
Data: [Arabic café reviews, Riyadh](https://zenodo.org/records/17781916) (Zenodo, CC BY 4.0, collected from Google Maps).
The file stays in `data_local/`, outside git, and no review text is published here.

### Data quality

| Check | Rows |
|---|---|
| Rows in the file | 3,000 |
| Label leaked into the review text (removed) | 507 |
| ... of these, leaked label differs from the label column (column kept) | 26 |
| Same text with contradictory labels (dropped) | 30 |
| Exact duplicates (dropped) | 188 |
| **Measured** | **2,782** |

* Reading samples also shows labels that look wrong, for example clear praise marked negative. Not counted, so there is
  no error rate, but part of the "errors" below are label errors.
* Each review has one labelled aspect, even when it mentions several. Precision and F1 therefore cannot be computed.
  The scores are recalls and must not be compared with the SemEval F1 of 0.681.
* Food and drinks both map to FOOD_DRINKS. The lounge label has no exact match: facilities, the place in general and
  location all count as a hit, which is generous (facilities alone: 32.1%).

### Results (95% bootstrap interval)

| Café label | n | Aspect found | Aspect and polarity right | Hotel test, aspect recall |
|---|---|---|---|---|
| Prices | 316 | 94.0% (91.1-96.5) | 77.2% | 69.8% |
| Lounge | 514 | 85.2% (82.3-88.1) | 69.3% | no equivalent |
| Service | 641 | 61.9% (58.3-65.5) | 53.5% | 90.6% |
| Food | 419 | 36.8% (32.5-41.3) | 30.1% | 80.2% (food and drinks) |
| Drinks | 892 | 31.6% (28.6-34.5) | 24.4% | 80.2% (food and drinks) |
| **All** | 2,782 | **56.4%** (54.4-58.2) | **46.3%** (44.3-48.1) | end to end 68.4% |

* Polarity when the aspect is given: 80.5% (79.0-81.9), macro-F1 0.618. Hotel test: 89.2%. Always answering "positive"
  would give 64.2% here.
* Recall by polarity: negative 92.2%, positive 85.2%, neutral 13.7%.
* 21.5% of the reviews get no opinion at all.

The hotel column comes from `outputs/metrics.json`. It is scored per sentence and with all aspects labelled, so it is a
reference point, not a strict comparison.

### Reading

The main problem is finding food and drinks, not polarity. A likely cause is vocabulary: donut, coffee shop, latte, mocha,
croissant and cookie words (in Arabic) never occur in the 4,802 hotel training sentences.

## After training (29 December 2026)

Tasks A (aspect) and B (polarity) were trained on 4,096 hotel sentences plus 553 café sentences; 147 café sentences were kept for
dev. All numbers: [cafe_training_results.json](cafe_training_results.json), made by `python tools/train_cafe.py compare`.
**These are not the final numbers.** The 300 café TEST sentences are not labelled yet and were not used.

| | Hotel models | Café models | Gain (95% interval) |
|---|---|---|---|
| **1,804 public reviews that training never saw, labelled by other people** | | | |
| Labelled aspect found | 58.0% | 82.5% | +24.5 (22.2 to 26.4) |
| Aspect and polarity right | 49.8% | **71.6%** | +21.7 (19.6 to 23.7) |
| Polarity right when the aspect is given | 83.4% | 86.3% | +2.9 (1.8 to 3.9) |
| Reviews where nothing is found | 21.0% | 4.7% | |
| Aspects named per review | 0.97 | 1.13 | |
| **147 café dev sentences, Claude's labels** | | | |
| End-to-end F1 (aspect and polarity) | 43.3% | 74.5% | +31.2 (23.2 to 39.6) |
| Aspect F1 | 48.5% | 82.1% | +33.6 (25.3 to 42.3) |
| Sentences with every opinion right | 47 (32%) | 97 (66%) | |
| **691 hotel dev sentences** | | | |
| End-to-end F1 | 70.3% | 70.2% | -0.1 (-1.4 to +1.4) |

On the unseen public reviews:

| Label | n | Aspect found, before | After | | Polarity | n | Right when the aspect is given, before | After |
|---|---|---|---|---|---|---|---|---|
| Food | 249 | 38.2% | 90.8% | | Negative | 496 | 91.9% | 89.9% |
| Drinks | 529 | 28.7% | 85.8% | | Positive | 1,206 | 85.9% | 90.9% |
| Lounge | 358 | 84.1% | 88.5% | | Neutral | 102 | 11.8% | 13.7% |
| Prices | 225 | 94.7% | 93.8% | | | | | |
| Service | 443 | 64.6% | 63.4% | | | | | |

### What is still weak

* **Neutral barely works:** 14 of 102. Training had 31 neutral café opinions.
* **Service did not improve.** Some rows with the public label "service" are about parking, crowding or payment (seen while reading, not counted).
* **Complaints.** The café Task B alone reads too many complaints as praise: 86.3% of the negative reviews right, against 91.9%
  before, and 386 of 439 on hotel dev against 413. So Task B is the average of the hotel and the café model. That was decided on dev
  (mean score 0.8434 against 0.8409), but the idea came after a first look at the public reviews. Polarity of complaints is still 2 points
  below the hotel models. Because more aspects are found, complaints with the right aspect *and* polarity still rise from 58.7% to 64.7%.
* A bare drink name ("iced latte") is sometimes read as an opinion, and praise plus criticism of the same aspect in one sentence gets one polarity.

### How to read the numbers

* **Train and dev labels come from Claude, not from people.** Café dev therefore shows agreement with those labels, and it was also used
  to choose the settings, the epoch and the threshold (0.7), so it is optimistic.
* **The public reviews are the more independent check.** Reviews that share a sentence, or a near-copy of one, with train, dev or TEST are left
  out. Limits: one labelled aspect per review, so only recall can be measured; some labels are wrong; same source and city as the training data.
* **Part of the gain needs no training.** The hotel models with a lower threshold (0.5) already get 63.2% right on the public reviews. They pay for
  it with wrong aspects: 1.34 aspects per review, and a precision of 57% on café dev against 85% for the café models. Training adds 8.3 points
  (6.4 to 9.9) on top of that.
* **Hotels keep their own models.** `models/` was not changed, so nothing changes for hotels, and the official hotel test was not used here.

### Runs

10 runs, 48 minutes on an RTX 3060 Laptop (6 GB). Three set-ups with seed 42, then two more seeds of the best one. "x3" means that each café
sentence is used three times per epoch. Chosen by the mean of both dev scores. Task A: macro-F1 over 34 categories (hotels), micro-F1 over
aspects (cafés). Task B: macro-F1.

| Task | Starts from | Café sentences | Seed | Hotel dev | Café dev | Mean |
|---|---|---|---|---|---|---|
| A | AraBERT | x1 | 42 | 0.4298 | 0.8094 | 0.6196 |
| A | AraBERT | x3 | 42 | 0.4432 | 0.8148 | 0.6290 |
| A | hotel model | x3 | 42 | 0.4698 | 0.8169 | 0.6433 |
| **A** | **hotel model** | **x3** | **43** | 0.4725 | 0.8207 | **0.6466** |
| A | hotel model | x3 | 44 | 0.4744 | 0.8121 | 0.6432 |
| B | AraBERT | x1 | 42 | 0.7534 | 0.8514 | 0.8024 |
| **B** | **AraBERT** | **x3** | **42** | 0.7913 | 0.8905 | **0.8409** |
| B | hotel model | x3 | 42 | 0.7930 | 0.8159 | 0.8044 |
| B | AraBERT | x3 | 43 | 0.7540 | 0.8959 | 0.8250 |
| B | AraBERT | x3 | 44 | 0.7727 | 0.8857 | 0.8292 |
| **B** | average of the hotel model and the chosen run | | | 0.8063 | 0.8804 | **0.8434** |

Task C (target words) was not retrained. The weights are in `data_local/models_cafe/` (521 MB), outside git.

## In the app

Choose "Café" as the business type, for one review or for a file. It is marked experimental. The code is `app/cafe.py`, and
`tools/train_cafe.py` measures that same class. Hotels, restaurants and clinics gave the same results as before on 66 test rows.

* **Same score as above.** The 1,804 unseen reviews, sent through the upload tab as one file, get aspect and polarity right in **71.7%**. The
  same file sent as "Restaurant", which uses the hotel models, gets 50.9%. (The app also reads the 74 English sentences in it, which the
  tables above leave out.) It took 17 seconds, model loading included.
* **English is an experiment here.** English sentences go to the English restaurant models. They were never measured on cafés, and only 8 of
  their 2,000 training sentences mention coffee or a café. In a quick try with 20 made-up sentences most opinions were found, but "Great coffee
  and friendly baristas" was read as praise for the place instead of the coffee.
* **Example of what goes wrong in Arabic** (made-up sentence): "استنيت نص ساعة على كوباية شاي" is a complaint about waiting, but it is counted as a
  complaint about the tea.
* **GPU memory.** With the café and the English models both loaded, the agent's language model does not fit in 6 GB any more and gets about
  6 times slower. So both are loaded when a sentence needs them (1 to 2 seconds) and dropped before the agent answers.

| Loaded beside the hotel models, the search model and the agent's model | 4,500-token prompt, 60 new tokens |
|---|---|
| nothing | 6.2 s |
| café models | 6.2 s |
| English models | 7.3 s |
| café and English models | 35.8 s |

* Without `data_local/models_cafe/` the choice is not shown. It also runs without a GPU.
