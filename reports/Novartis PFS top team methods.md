# Public 0.72 recipes reveal modest gains

*25 December 2026. Leaderboard figures are from the public file of 24 December, 21:44.*

**The 0.72 group mostly shares one public recipe, and nobody has explained the four scores above it.** The recipe, "V13", differs from our 0.70 model mainly in the registry half: about half of its vote comes from one wide panel of boosted trees, extra trees and Cox models, while ours comes from linear, kernel and pretrained table models. Its blend weights look tuned on the public leaderboard, and registry cross-validation (CV) scores them below equal weights. Copying it is therefore not a proven improvement. The best rule-safe additions are "progressed by day N?" classifiers on treatment history, and models trained on average progression-free time. A small tree panel for registry patients is worth building as a hedge. **My estimate is +0.002 to +0.005 on the competition score if the first two work, and possibly nothing.** That is too small for the leaderboard to show, and it does not explain or reach 0.76 to 0.79.

> **Update, 26 December 2026.** We ran experiments 1 and 2 on seeds 8 to 10. Day-N classifiers added +0.0016 (registry models) and +0.0018 (trial-safe models). The progression-free time target changed the average by -0.0002 to +0.0004. Both miss the 0.002 limit set below, so both are dropped and version 4 stays. Experiment 3, the tree panel at 20% of the registry vote, changed CV by -0.0007 (won 5 of 15) and the cross-population tests by 0.0000 (won 4 of 6). It is not an improvement and can only be a hedge. The hedge's confirming check was not run. Experiment 4, the stage-change and treatment-coverage facts, changed CV by -0.0004 for both the registry and the trial-safe models (won 6 of 15 each) and the cross-population tests by -0.0009 and -0.0007. It is dropped. Experiment 5, the Student-t survival-time model at 20% of the vote, changed CV by +0.0004 (registry) and +0.0007 (trial-safe), and the cross-population tests by -0.0007 and -0.0008. That is a tie, so it is dropped too. Experiment 6, similarity weighting, changed the cross-population tests by -0.0005 and +0.0001 (won 3 of 6) and is dropped. Day-N models were then retested once on seeds 11 to 15, together with larger TabPFN and TabICL averages: +0.0010 (registry) and +0.0015 (trial-safe), won 15 of 25 each. The cross-population tests gained +0.0018 in both halves (won 5 of 6). The gain comes from day-N; the larger averages did not help. CV is still below 0.002. It was submitted as version 6 (public 0.70), but version 4 stays the main model.

## Ranked experiments: two for real gains, one hedge, three long shots

C means the C-index: the share of comparable patient pairs put in the right order, where 0.5 is chance. The score averages the two studies, so **+0.004 C in one half adds only 0.002 to the score**. All sizes below are my estimates, not measurements.

| Rank | Experiment | Half changed | Expected change in that half's C | Evidence |
|---|---|---|---|---|
| 1 | CatBoost "progressed by day N?" classifiers, history columns only | Both, one at a time | 0 to +0.004 | Moderate |
| 2 | Average progression-free time as an extra training target | Trial first, then registry | 0 to +0.003 | Moderate, one main source |
| 3 | Tree panel at 20% of the vote, as a hedge | Registry only | CV: -0.002 to +0.001. Public: unclear, up to +0.02 | Conflicting |
| 4 | Stage-change and treatment-coverage facts | Registry first | 0 to +0.002 | Weak |
| 5 | Student-t survival-time model | Registry first | 0 to +0.001 | Weak, mixed |
| 6 | Test-time adaptation | Trial only | Unknown, probably within ±0.002 | No controlled leaderboard result |

### The same test applies to every experiment

Seeds 0 to 7 are already used, so choose on seeds 8 to 10 (15 splits) and confirm once on seeds 11 to 15 (25 splits). Also run the six cross-population tests, which train on one kind of registry patient and score another. Resample patients for the error range, because new seeds only reshuffle the same 1,146 people.

No single idea here is likely to clear our 0.005 threshold. So carry forward any idea that gains at least 0.002 on the choosing seeds and does not lose on the cross-population tests. Then combine the survivors into **one bundle, fixed in advance, and confirm it once**. A bundle gain below 0.005 is a tie, and version 4 stays.

For the trial half, registry CV is only a stand-in. Use trial-safe facts only, and require at least 4 of 6 cross-population wins.

### 1. Day-N classifiers on treatment history

**What to build.** Small CatBoost models that ask "has this patient progressed by day N?" at seven time points. Weight them for patients whose follow-up ended early. Use disease and prior-treatment columns only, and fill blanks with medians.

**Evidence for.** The public compact version, which also contains a pair ranker, scores **0.660 and 0.659** on two sets of five folds. The author's own model was beaten in all ten ([samfawzi82](https://www.kaggle.com/code/samfawzi82/registry-to-trial-transferable-cox-blend)). A second author's folds put it level with the best component, at 0.656 ([prvsiyan](https://www.kaggle.com/code/prvsiyan/breasts-and-hope)). In a third notebook, adding day-N models to the registry half gained 0.0043 in CV and the public score stayed at 0.71 ([areebbb](https://www.kaggle.com/code/areebbb/novartis-what-survives-distribution-shift-0-72)).

**Evidence against.** We already have a pair ranker, and nobody has isolated the classifiers' share. Our earlier XGBoost version was weak: 0.631 alone ([our log](Novartis%20PFS%20competition%20edge.md)). It used 76 columns, including visit averages, and kept blanks. The new test changes the learner, the columns and the blank handling.

**Stop rule.** Test it once at 20% of the vote. Drop it if the gain on the choosing seeds is below 0.002. Do not tune time points or tree settings to rescue it.

### 2. Average progression-free time as a target

**What to build.** Restricted mean survival time (RMST) is the average progression-free time up to a fixed limit. It gives each patient one number to predict, even when follow-up ended early. Use limits of 1, 2 and 3 years. Try it in TabPFN and TabICL, plus a simple ridge and tree version. Compute the targets inside each training fold.

**Evidence for.** Adding a 30% RMST head to V13's three largest parts gained **+0.0061 on ordinary splits and +0.0074 on shifted splits** with the trial recipe, winning 8 of 8. The registry recipe gained +0.0028 and +0.0066, winning 7 of 8 ([leoprovorov](https://www.kaggle.com/code/leoprovorov/novartis-day-100-risk-set)). This is the only addition I found with steady gains under shift.

**Evidence against.** Those gains are typed results from one author, measured against a weaker base than ours. In another notebook's log, TabPFN on RMST targets scores only 0.638 alone ([superduperspacezebra](https://www.kaggle.com/code/superduperspacezebra/novartis-bc-day-99-frontier-survival-ensemble)). Ours scores about 0.646 to 0.648 on its current target, although folds and features differ. Two other targets we tried in TabPFN gave -0.0002 and -0.0015. Test RMST as an **addition**, not only as a replacement.

**Stop rule.** Two variants only: replace the target, and add a 20% head. Drop both if neither gains 0.002 on the choosing seeds and wins 4 of 6 cross-population tests.

### 3. A registry tree panel, as a hedge

**What to build.** Our own mix of boosted Cox models and extra trees on wide summaries, with masked codes kept as plain numbers. Give it 20% of the registry vote and leave the trial predictions untouched.

**Evidence.** Public swaps favour it and CV does not; the next section covers this conflict. A first check on our saved fold predictions leans against trees:

| Tree model added | Seeds | Change at 20% of the vote | Change at 50% |
|---|---|---|---|
| XGBoost day-N models, added to version 4 | 3 and 4 | -0.0009 (won 4 of 10) | -0.0058 (won 1 of 10) |
| XGBoost Cox, added to version 3 | 0 to 2 | -0.0005 | -0.0020 |

These are not the public panel. One is a weak model, and the other starts from our own Cox score.

**Stop rule.** Drop it if it costs more than 0.003 in CV on the confirming seeds, or loses on the cross-population tests by more than 0.005. If it gains in CV, it joins the bundle. If it lands in between, it can only be a hedge for the second final selection. **That needs your explicit exception to our rule that a change must win in CV.** Decide before seeing its public score.

### 4. Stage-change and treatment-coverage facts

**What to build.** Stage change since diagnosis, number of sites per year since diagnosis, merged treated days in the last five years, and longest treatment run. None needs a masked code decoded.

**Evidence.** The stage and date family gained +0.0034 (standard error 0.0014) with the published weights, but only +0.0012 under the author's stricter test. The prior-therapy family gave +0.0015, then +0.0008. The source is `ghazarosbarseghyan91`'s daily study, which I do not link because it embeds patient IDs. About 25 ideas were tried on the same five folds, so one gain of this size can be chance.

**Stop rule.** One batch, one run in our Cox and pair ranker. Drop it below 0.002, and do not pick single columns afterwards. In one public example, choosing features on the scoring folds looked like +0.015 but was really -0.005 ([malyshevdanil](https://www.kaggle.com/code/malyshevdanil/novartis-compact-clinical-cox-no-missing-flags)).

### 5. Student-t survival-time model

**What to build.** A model that predicts log time to progression and is less disturbed by extreme cases.

**Evidence.** One participant reports 0.6545 for a kernel version against 0.6537 for a kernel pair ranker, which is a tie ([forum](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/769858)). A different survival-time model won all ten registry folds (+0.0067), yet the public score fell from 0.71 to 0.70 when it entered both halves ([areebbb](https://www.kaggle.com/code/areebbb/novartis-what-survives-distribution-shift-0-72)).

**Stop rule.** Run it only if experiments 1 and 2 both fail. One setting, one run.

### 6. Test-time adaptation

**What to build.** Let the notebook use the unlabelled test features when it runs, for example by weighting training patients who resemble trial patients, or by refitting on the model's own predictions.

**Evidence.** The host calls this "generally acceptable" if everything runs inside the notebook without manual labels, but keeps the right to judge fairness ([host answer](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/771221)). Permission is not proof of benefit. The only number I found is a claimed +0.0013 on four shifted registry hold-outs ([superduperspacezebra](https://www.kaggle.com/code/superduperspacezebra/novartis-bc-day-99-frontier-survival-ensemble)). Another notebook codes three such methods and leaves them switched off ([samfawzi82](https://www.kaggle.com/code/samfawzi82/registry-to-trial-transferable-cox-blend)). The forum notes suggest it as a next step, but that is an inference, so it ranks last.

**Stop rule.** Try one method, similarity weighting, on the six cross-population tests, treating the scored group as unlabelled. Stop unless it gains at least 0.005 on average and wins 5 of 6. The six downloaded test patients are synthetic and cannot be used to judge it.

## The 0.72 group is one recipe, copied widely

**576 of 3,667 teams stood at 0.72 or above, and 572 of them at exactly 0.72** ([leaderboard](https://www.kaggle.com/competitions/novartis-breastcancer/leaderboard)). Three days earlier only nine teams were there ([prvsiyan](https://www.kaggle.com/code/prvsiyan/breasts-and-hope)). That jump fits mass copying, and one forum poster says the same ([thread](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/771706)).

The nine 0.72-family notebooks we compared all rest on [caoyupeng's V13](https://www.kaggle.com/code/caoyupeng/novartis-bc-v13-peak-072), so they count as one result. Their scores are the authors' claims; no downloaded log contains a leaderboard score.

| | V13 family | Our version 4 |
|---|---|---|
| Main vote | Wide panel of boosted Cox, extra trees and ridge Cox, about 51% once nested use is counted | TabPFN v2 and TabICL v2, 50% together |
| Day-N classifiers | Yes, in two components | None |
| Kernel pair ranker | About 3 to 4% | 25% |
| Inputs | Wide summaries of most tables | 30 to 76 selected facts, plus counts for registry patients |
| Weights | Fixed and unequal | Equal |
| Trial half | Nearly the same models, slightly different mix | Same four models without recording facts |

The script calls its weights "exact parabola peak weights". Another author reads that as a search on the public board, and I agree, although caoyupeng does not say so ([prvsiyan](https://www.kaggle.com/code/prvsiyan/breasts-and-hope)). Part of the 0.72 is then probably luck on the public patients.

**Our trial half does not look behind.** Our diagnostic, run on version 2, implied about 0.76 trial and 0.64 registry. One public author measured 0.76 and 0.66 for a 0.71 recipe by reversing the registry order ([prvsiyan](https://www.kaggle.com/code/prvsiyan/breasts-and-hope)). The registry gap of 0.02 is where the recipes differ, but it is smaller than the 0.03 noise in each half.

**The four top teams remain unexplained.** We found no post or notebook by the teams at 0.79, 0.78, 0.76 and 0.73. With the trial half at 0.76, a score of 0.79 would need 0.82 on registry patients, far above anything reported. Real trial-side insight, outside data, heavy use of public scores or luck are all possible. The evidence cannot separate them, and it shows no wrongdoing.

## CV and public scores disagree about the registry half

**Public scores favour the tree-led panel.** Replacing it with kernels plus TabPFN, which resembles our registry half, moved one author from 0.71 to 0.70 ([prvsiyan](https://www.kaggle.com/code/prvsiyan/breasts-and-hope)). Replacing it with a compact clinical blend moved another from 0.71 to 0.69. Giving pair rankers half the registry vote gained 0.010 in CV and lost 0.01 in public ([areebbb](https://www.kaggle.com/code/areebbb/novartis-what-survives-distribution-shift-0-72)). A third author reports the same pattern ([babuml](https://www.kaggle.com/code/babuml/bcprediction-v14-c)).

**Registry folds say the opposite.** The wide panel is the weakest V13 component at 0.621, against 0.656 for the pair-ranker ensemble. Equal weights beat the published ones in all five folds, **0.645 against 0.635** ([prvsiyan](https://www.kaggle.com/code/prvsiyan/breasts-and-hope)). In another test, removing the panel's direct vote raised registry C by 0.0034 on average, but only in two of four folds ([helloromiro](https://www.kaggle.com/code/helloromiro/day-99-ranking-breast-cancer-progression)).

**The public evidence is thinner than it looks.** By our estimate from the official test sizes, the public board holds only about 200 registry patients, and every swap above was scored on those same people. When I resampled our saved predictions at that size, the gap between two quite different rankers varied by about 0.014 C (one standard deviation). A drop of 0.01 in the score means roughly 0.02 C in one half, or anywhere from almost 0 to 0.04 after rounding. That is about 1.4 standard deviations, which is suggestive but not proof.

Two results also cut the other way. Equal registry weights, which shrink the panel's vote, kept 0.72 and moved their author up 45 places ([evgendvorkin](https://www.kaggle.com/code/evgendvorkin/the-first-100-days-breast-cancer-deep-eda)). A newer registry recipe, not published, stayed at 0.71 but passed 164 teams ([prvsiyan](https://www.kaggle.com/code/prvsiyan/breasts-and-hope)). So the public score does not simply reward more panel weight.

**What this means for choosing.** Keep CV and the cross-population tests as the judge. They use all 1,146 labelled patients, while a public score rests on about 320 people and two decimals. But CV has its own blind spot: hidden registry patients may differ in ways our folds repeat. The sensible response is a hedge, not a switch. We have two final selections, so one can be the CV winner and the other can carry the small tree panel, if it passes experiment 3's limits. Do not adjust its weight after seeing a public score.

## Some public ideas stay off limits

**Guessed meanings of masked columns.** The host asked participants not to recover them ([host answer](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/771591)). V13's pair-ranker ensemble and interval model contain such features, and so does every copy. Its 0.654 to 0.657 is therefore not a fair target for a rule-safe model. The wide panel and the day-N parts mostly keep codes as numbers, but write our own version and treat every code alike.

**The notebook with patient IDs.** `ghazarosbarseghyan91`'s daily study embeds IDs with per-patient ranks. Do not download, copy or blend them. This report uses only its summary results.

**Outside patient data with an unclear licence.** The host requires terms that allow the Sponsor's internal use ([host answer](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/769844)). Mixing outside patients with ours is still an unanswered question. The one public attempt gained 0.0010 in CV and nothing in public.

**Non-commercial models.** Stay on TabPFN v2; later weights do not fit the rules. SurvivalPFN's code is Apache 2.0 ([repository](https://github.com/rgklab/SurvivalPFN)), but we have not checked its weights page. One author reports 0.72 without it ([babuml](https://www.kaggle.com/code/babuml/bcprediction-v14-c)), so skip it.

**Probed trial characteristics matched to named studies.** This sits too close to the ban on de-anonymization. Do not use such figures or build on them.

**Team rule for trial patients.** Copying the wide panel unchanged would give them missing-value flags and recording counts, which our rules exclude.

## Conclusion

The public material offers a different kind of model more than a better one. Our registry CV of about 0.655 already matches the best repeated-CV figures reported, so the missing 0.02 is probably part modelling choice and part luck on the public sample. I cannot say how much of each.

Start with experiments 1 and 2, because both can be judged on labelled patients. Build the tree panel next, and decide on the hedge before any public score arrives. If the bundle ties, keeping version 4 is a sound result: the private board uses the other 65% of patients, where public-tuned weights have no guarantee.

**Limits of this report.** Public CV figures come from different folds and are not directly comparable with ours. V13 has not been run on our splits. No notebook was executed. The tree check used predictions saved from earlier runs on seeds we had already used, so treat it as a lead.
