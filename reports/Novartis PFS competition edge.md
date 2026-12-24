# Novartis PFS competition: what is left to gain

23 December 2026. Sources: official pages, forum, public notebooks, the training data, and three literature passes in `research_notes/`.

## Summary

- **Our starting point is competitive on the registry half.** A 30-feature Cox model scores 0.642 in cross-validation. Averaging its ranks with TabPFN v2 gives 0.648, and the average wins 13 of 15 folds.
- **The registry half is the weaker one.** A diagnostic submission puts version 2 at about 0.64 on registry patients and 0.76 on trial patients. The trial half still has no labels, so we cannot validate changes to it.
- **The best remaining ideas are cheap and conservative:** published risk factors as a prior, a separate model per study, cross-population tests, and one sound early submission.
- **No open patient-level dataset is clearly usable.** Published results are.

## Corrections to the original brief

| Brief | What we found |
|---|---|
| Top public score about 0.70 to 0.71 | Top is 0.77 on 23 December, followed by a large group at 0.72. We do not know what the leader does. |
| Best public CV 0.6251 to 0.6271 | Several public notebooks report 0.640 to 0.645. Folds differ, so these are not exact comparisons. |
| Interpret metastasis sites and medication segments clinically | The host asked participants not to recover the meaning of masked columns. |
| Strongest single feature is therapy timing, C 0.603 | Confirmed at 0.60 to 0.61, but only among the 608 patients with a recorded prior drug start date. Over everyone it is about 0.57. |
| ECOG worsens in 8.5% of patients | 7.7% of all patients, or 8.5% of those with an ECOG record. Progression 68% against 52%. |
| Row counts, events, median PFS, missingness | Confirmed. |

`Datasets/data.csv` and the Wisconsin Diagnostic folder predict benign or malignant tumours. They have no survival outcome and are not useful here.

## Measured results

Harrell C on registry patients. Same folds for all three models, 5 folds x 3 splits.

| Model | Mean C | Folds won against Cox |
|---|---|---|
| Ridge Cox, 30 features | 0.6420 | |
| TabPFN v2, same features, martingale residual target | 0.6462 | 10 of 15 |
| Rank average of both | **0.6481** | 13 of 15 |

The gain of the average is 0.006. The 15 folds reuse the same 1,146 patients, so they are not 15 independent tests.

Cross-population test: train on one kind of registry patient, score the other. This is a proxy for shift, not a trial score.

| Train on, then score | Cox | TabPFN | Average |
|---|---|---|---|
| few ECOG records, then many | 0.636 | 0.640 | 0.645 |
| many ECOG records, then few | 0.609 | 0.623 | 0.620 |
| no prior systemic therapy, then prior | 0.604 | 0.627 | 0.624 |
| prior systemic therapy, then none | 0.595 | 0.601 | 0.602 |
| age 60 and over, then under 60 | 0.580 | 0.603 | 0.595 |
| under 60, then 60 and over | 0.593 | 0.600 | 0.600 |

Both TabPFN and the average beat the Cox in all six directions. The mean gain of the average is 0.012. The six tests overlap, because they reuse the same patients.

**Leaderboard noise.** Resampling our own predictions at public size gives a standard deviation of 0.022. At private size it is 0.017. Registry patients stood in for trial patients.

**First submission, 23 December.** The Cox and TabPFN average scored **0.70** public. On the leaderboard that day, 1,330 of 3,279 teams showed 0.71 or more and 843 showed 0.70.

**Follow-up test: published-effect prior and XGBoost.** Same folds and shift directions as above.

| Model | CV, 15 folds | Shift, 6 directions |
|---|---|---|
| Cox + TabPFN (submitted) | 0.6484 | 0.6143 |
| Prior Cox + TabPFN | 0.6490 | 0.6167 |
| Prior Cox + TabPFN + XGBoost | 0.6492 | 0.6170 |

All gains here are below our 0.005 threshold, so they count as ties. Outside the average, the prior helped the plain Cox under shift (+0.005, 4 of 6) and with 200 training patients (+0.005, 25 of 25).

**What the public Frontier Program notebook does, and what we took from it.** Read on 23 December: [matterhorn3838/novartis-frontier-program](https://www.kaggle.com/code/matterhorn3838/novartis-frontier-program), version 16.

- The title features add little. In its own log, the MedGemma branch scores 0.623 and the two neural networks 0.616 and 0.623. Together they get about 15% of the final weight.
- Most of the weight goes to Cox models, boosted trees and "progressed by day N" classifiers, blended with different weights per study. Its strongest part with a printed score is a set of pair rankers at 0.654.
- That 0.654 averages 12 repeats and scores all patients at once. Measured in a similar way with 3 repeats, our first submission scores 0.650 and the second 0.653.
- Some of its features give masked columns a medical meaning, for example one metastasis code as "liver". The host asked participants not to do that, so we did not copy those features.

We tested its rule-safe ideas with our own code (`src/rich_check.py`): more detail on treatment timing, average vital signs and quality of life, pair rankers, and day-N classifiers.

| Model | CV, 25 splits | Seeds 3 and 4 only, 10 splits | Shift, 6 directions |
|---|---|---|---|
| Cox + TabPFN (first submission) | 0.6493 | 0.6507 | 0.6143 |
| Pair ranker alone, 76 features | 0.6435 | 0.6433 | 0.6037 |
| Day-N classifiers alone | 0.6313 | 0.6350 | 0.5918 |
| Prior Cox + TabPFN + pair ranker (second submission) | **0.6517** | **0.6524** | **0.6183** |

We chose the second submission on seeds 0 to 2 and checked it on seeds 3 and 4, where the gain fell from 0.0029 to 0.0017. It wins 20 of 25 splits but only 3 of 6 shift directions. The gain is below our 0.005 threshold, so treat it as small and likely, not proven. **It scored 0.70 public, the same as the first submission.** The leaderboard rounds to two decimals, so we cannot see a change of this size.

**Diagnostic submission, 23 December.** We sent version 2 with every trial patient tied, so the trial half scores exactly 0.5. The public score was **0.57**.

| Half | Public C-index of version 2 | Range from rounding alone |
|---|---|---|
| Registry | 0.64 | 0.63 to 0.65 |
| Trial | 0.76 | 0.74 to 0.78 |

The registry reading agrees with cross-validation (0.652). Each half is also a small sample: we estimate a standard deviation of about 0.03 per half, so the trial value could be partly luck. The working conclusion is that the registry half is the weaker one, and cross-validation can measure it. Do not select this submission (`60344500`) as final.

TabPFN itself gets worse with the 76 features: 0.6393 against 0.6443 on 10 splits, and 0.6052 against 0.6158 under shift. It stays on the 30 clinical features.

**Registry-only model, 23 December.** Visit counts and safety counts are unsafe for trial patients, because the two studies record data differently. The hidden registry patients should be recorded like our training patients, so a model for them may use these facts. We compared changes with version 2 on seeds 0 to 2 (15 splits):

| Change inside the average | Difference | Splits won |
|---|---|---|
| Visit counts and missing flags in the pair ranker, safety and history counts in the Cox | **+0.0022** | 13 to 14 of 15 |
| Both groups in both models | +0.0017 | 10 |
| Best of the blend weights tried, same models | +0.0004 | 9 |
| TabPFN with both groups | +0.0008 | 9 |
| TabPFN on deviance residuals | -0.0002 | 6 |
| TabPFN as "progressed by day N" classifiers | -0.0015 | 4 |
| Changes over time in weight, ECG, ECOG and quality of life | -0.0070 | 0 |
| All masked safety, history and medicine codes | -0.0120 | 1 |

We chose the first row and tested it once on five new seeds (3 to 7): **0.6544 against 0.6523, +0.0021, 19 of 25 splits.** New seeds reshuffle the same patients, so we also resampled patients. That gives a 95% range of -0.0012 to +0.0057, with a gain in 89% of samples. The gain is likely but not proven, and it is below our 0.005 threshold. If it holds, it adds about 0.001 to the competition score, which the leaderboard cannot show.

Neither changed model is better alone (-0.0002 and -0.0003). The gain comes only from averaging models that see different facts. More than 30 variants were compared, and most made no difference, so this set of tables looks close to its limit for these methods.

The notebook uses the new models for registry patients only. Trial predictions are the same as in version 2. **Version 3 scored 0.70 public on 24 December (`60409059`), the same as versions 1 and 2.** A change this small is invisible at two decimals, so this neither confirms nor rejects the gain.

**A fourth model: TabICL v2, 24 December.** A second pretrained table model with a BSD licence, trained on the same 30 facts and target as TabPFN.

| Test | Version 3 | With TabICL | Difference | Won |
|---|---|---|---|---|
| Registry CV, seeds 3 and 4 (chosen here) | 0.6545 | 0.6563 | +0.0018 | 8 of 10 |
| Registry CV, seeds 5 to 7 (new) | 0.6542 | 0.6553 | +0.0011 | 10 of 15 |
| Shift, 6 directions (against version 2) | 0.6183 | 0.6197 | +0.0014 | 4 of 6 |

Alone, TabICL is slightly weaker than TabPFN (0.6460 against 0.6480 on the new seeds). TabICL on 76 facts, or in place of TabPFN, did not help. The gain is again below our 0.005 threshold.

**Version 5** is version 4 with age group and menopause status hidden from the trial models. Older age was protective in a registry study but had no effect in pooled trials (step 4 below). We have no trial labels, so only the leaderboard can test this, and one public score is too noisy to settle it.

Both were submitted on 24 December (`60410134` and `60410225`). **Version 4 scored 0.70 and version 5 scored 0.69.** Only the trial predictions differ between them, so hiding age did not help on the public trial patients. The rounded scores allow a true gap anywhere from almost zero to 0.02, so this is weak evidence. We keep age in the trial models. On the same day the top three teams were at 0.79, 0.78 and 0.76.

## What more we can do, in order

1. **Done: submit the Cox and TabPFN average early.** It gives a real baseline, and an earlier submission wins ties. TabPFN v2 allows commercial use with attribution ("Built with PriorLabs-TabPFN").
2. **Measure the two halves separately.** Done on 23 December: registry about 0.64, trial about 0.76. See the diagnostic submission above.
3. **Pull the Cox toward published effects instead of zero.** Use only openly named columns: ECOG, grade, age, stage at diagnosis, dates and therapy partner. One forum test reports a gain when training patients were few and unlike the scored ones, but it also set signs on masked columns. Ours must not.
4. **Shrink age for the trial model.** Tried as version 5 on 24 December: 0.69 against 0.70, not kept. Older age was protective in the RIBANNA registry but had no effect in the pooled MONARCH trials.
5. **Build a separate, smaller trial model.** No visit counts, missing flags, QRS, PR or columns that are constant in training.
6. **Add one or two different models, then stop.** Candidates: XGBoost started from the Cox score, and TabICL (BSD licence). Public results show larger ensembles add little.
7. **Test missing tables.** Hide one table at a time and check that the ranking holds.
8. **Ask the host two questions.** May specific masked codes be combined into one feature? May ODbL or GENIE BPC data be used?

## What to skip

- **CORAL, adversarial training, heavy reweighting.** We found no evidence of a survival benefit at about 1,000 patients.
- **MSK-CHORD, SEER, Project Data Sphere.** Licence or access terms do not fit.
- **TabPFN 2.5 and later.** Weights are non-commercial.
- **Chasing hundredths on the public leaderboard.**

## Limits

- Nothing here measures performance on trial patients.
- We chose the 30 features after reading public notebooks that used the same training data, so CV may be slightly optimistic.
- TabPFN ran with one setting on CPU. We did not tune it.
- Published effect sizes come from other cohorts. See the notes for which were read in full and which only as abstracts.

## Sources

[Official pages](../docs/official_pages.md) · Host answers on [masked columns](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/771591), [test data use](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/771221) and [external data](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/769844) · Forum on [domain shift](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/770784) and [trial validation](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/771403) · Notebooks: [What survives distribution shift](https://www.kaggle.com/code/areebbb/novartis-what-survives-distribution-shift-0-72), [Five questions](https://www.kaggle.com/code/lucifer19/novartis-five-questions-vs-337-features), [Her history matters](https://www.kaggle.com/code/sadamtorres/her-history-matters-what-worked-what-didn-t)
