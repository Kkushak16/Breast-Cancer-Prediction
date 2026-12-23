# RULES: Novartis Breast Cancer Progression Prediction

Read this file before any work in this folder. Copied from the official pages and host replies on 2026-12-23.
If this file and the [competition site](https://www.kaggle.com/competitions/novartis-breastcancer/rules) differ, the site wins. Local copy: [docs/official_pages.md](docs/official_pages.md).

Each rule is tagged:

- **[OFFICIAL]** competition rule or site text. Breaking it risks disqualification.
- **[HOST]** written host answer on the forum. The Sponsor keeps the final decision.
- **[TEAM]** our own discipline. It can change if we record the reason.

## 1. Hard limits

1. **[OFFICIAL B5a]** Use the competition data only for this competition and on Kaggle forums.
2. **[OFFICIAL B5b]** Never publish or redistribute the data, or give it to anyone who has not accepted the rules. `Datasets/` stays git-ignored.
3. **[TEAM]** This folder is its own git repo: `github.com/Kkushak16/Breast-Cancer-Prediction` (public). Never commit it to the parent repo `D:\Antigravity`. Before each push, check that no patient rows, IDs, per-patient predictions or fitted per-patient outputs are staged.
4. **[TEAM]** Never send patient rows to an outside service: no hosted LLM, AutoML site or online converter.
5. **[OFFICIAL C13c]** Never try to de-anonymize the data, by linkage or in any other way. If the data identifies a person, stop using it and tell the Sponsor at once.
6. **[HOST]** Never try to recover the meaning or values of masked columns. See section 2.
7. **[OFFICIAL C4b]** No hand labelling or human prediction of test records.
8. **[OFFICIAL C5a]** One Kaggle account per person.
9. **[OFFICIAL B1, C5d, C6a]** Maximum team size is 5. No private sharing of code or data outside the team. Code may be shared if it is available to all participants on the Kaggle forums.
10. **[OFFICIAL B4]** Government officials cannot receive a prize. Healthcare professionals need a compliance review first.

## 2. Masked columns

Masked: `METALOC1-6`, `RECSTATUS1-3`, `AEACNRIB`, `SAESOC/SAEHLG`, `CTCSOC/CTCHLG`, `MHSOC/MHHLG`, `CMATC`, `PTMEDNAM`.

1. Use them as numbered codes. The model learns their effect from training labels.
2. Never name a feature after a guessed meaning (no "liver" or "HER2" label on a numbered code).
3. Never set the sign or size of a masked column's effect from literature. That needs a guess at its meaning. The host has not yet answered [this question](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/771591).
4. Counts over a masked group (for example the number of positive `METALOC` columns) need no decoding. Combining specific codes is an [open question](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/771737). Avoid it until the host answers.
5. Check public notebooks for this before copying. Several label masked sites by guess.

Literature priors are allowed on columns the data page names openly: `ECOG`, `HISTGRAD`, `AGEGROUP`, `MENOSTAT`, `STAGE*`, `THERAPY1-5`, quality-of-life scores, vital signs, ECG and prior-therapy dates.

## 3. External data and models

1. **[OFFICIAL B7a]** External data must be public and free to every participant, or meet the Reasonableness Standard.
2. **[OFFICIAL B10]** Its licence must permit the Sponsor's internal research, development, evaluation and business use. This applies to pretrained weights too.
3. **[HOST]** A free account with click-through terms is generally fine if open to all. Non-commercial licences are advised against. Controlled access (dbGaP, Vivli, CSDR) generally does not qualify. Published literature, including digitized curves, is generally fine if cited.
4. **[OFFICIAL C13c]** Never join or match outside patients to competition patients.
5. **[TEAM]** Pooled training on outside patients that share columns is an unanswered host question. Do not do it until answered.
6. **[TEAM]** Before use, record source, version, licence and URL in `docs/external_sources.md`.
7. **[TEAM]** TabPFN: use v2 weights only (Apache 2.0 plus attribution). Newer weights are non-commercial, and the `tabpfn` package loads them by default. Pin the version, pass the v2 path and turn telemetry off. TabICL is BSD-3-Clause.

## 4. Test data use

1. **[HOST]** Unsupervised use of test features and pseudo-labels from our own model are generally acceptable. Everything must run inside the submission notebook, on data supplied at rerun, with no manual labels, and be reproducible.
2. The downloaded test set is 6 synthetic patients. Never tune, validate or draw conclusions on it.
3. Read test files dynamically. Never hardcode IDs or row counts. Expect about 920 patients.

## 5. Submission contract

1. **[OFFICIAL]** Kaggle Notebook, CPU or GPU, at most 9 hours, internet off. Output is `submission.csv`.
2. Exactly two columns, `USUBJID,prediction`. One row per test patient, no duplicates, finite numbers only.
3. Higher prediction means earlier progression.
4. **[OFFICIAL B2, C18]** Three submissions per day. Two final selections. If we select none, Kaggle selects for us.
5. **[OFFICIAL C7]** The private leaderboard decides winners. On a tie, the earlier submission wins, so submit a sound model early.
6. **[TEAM]** Claude never submits, publishes a notebook or posts on the forum without a yes from the user for that action.
7. Winners must deliver training code, inference code, environment details and a method description that reproduces the result (B8). Fix seeds and pin versions from day one.

## 6. Dates (23:59 UTC)

| Event | Date |
|---|---|
| Entry deadline and team merger deadline | 2027-03-11 |
| Final submission | 2027-03-18 |

## 7. Modelling discipline [TEAM]

1. The score is the mean of two C-indices, one per `STUDYTYPE`. Always report the two strata separately. Never quote a pooled C-index.
2. Training has no trial patients. Never call a registry CV score a "trial score". Call it a proxy.
3. Fit every imputer, scaler, feature filter and blend weight inside the training fold.
4. Compare models on the same repeated folds. Report mean paired difference and folds won, not one mean.
5. Keep one set of fold seeds sealed. Open it once per frozen candidate.
6. Accept a change only if it wins on registry CV **and** does not lose on the cross-population tests. Report both.
7. Visit counts, last recorded day and missing-table flags describe the recording process. Keep them out of the trial head.
8. `QRSINTERV` and `PRINTERV` are always missing for trial patients. Keep them out of the trial head.
9. `THERAPY5` and the other columns that are constant in training cannot get a learned effect. Drop them.
10. Predict within each study separately, then rank. Shifts between studies do not affect the score.
11. Never pick a final model on the public leaderboard alone. It shows two decimals on about 320 patients.
12. Change one stratum at a time per submission. Otherwise the result cannot be attributed.
13. Log every experiment, including failures: what changed, seeds, CV, cross-population result, public score.
