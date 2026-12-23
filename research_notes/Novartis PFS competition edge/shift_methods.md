# Small-sample survival ranking under domain shift

**Ranked shortlist** (ranking and gain sizes are my judgement, not measured on this dataset; "supported" = evidence cited below)

| # | Technique | Expected gain | Evidence | Main failure mode |
|---|---|---|---|---|
| 1 | Drop or harmonise features that encode registry recording habits; use test X without labels only to check availability, missingness and range | Mostly trial stratum; size unknown | Inference | Dropping prognostic features merely because they shift |
| 2 | Ridge Cox shrunk toward literature coefficients | Small on registry CV, possibly larger on trial | One colorectal study, patient-level source data | Mismatched prior; wrong coding, units or sign |
| 3 | Rank-average of 3-5 diverse models (ridge Cox, RSF/GBM Cox, TabICL on a survival target) | Small, reduces variance | Supported by CIBMTR practice | Tuning weights on CV noise |
| 4 | Event classifier plus event-time ranker, merged | Uncertain here | Won CIBMTR | Censoring means something different here |
| 5 | TabICLv2 (BSD) on few features | About equal to Cox/RSF | Benchmarks mixed | More than 100 features; naive censoring |
| 6 | Mild, clipped density-ratio weights | About 0, can be negative | Weak | Weight concentration on few patients |
| 7 | CORAL, pseudo-labels, domain-adversarial nets | About 0 or negative | No survival evidence found at this size | Amplifies registry bias |

## Unsupervised adaptation: what works at this size, and when does it hurt?

### Takeaway
I found no evidence that generic unsupervised adaptation reliably improves survival ranking at n of about 1,000. Choosing portable features is the safer use of test X.

### Cited Findings
- TableShift (15 tabular binary tasks with real shifts): out-of-distribution accuracy tracks in-distribution accuracy; robustness methods narrow the gap but lower in-distribution accuracy; the gap is tied to label-distribution shift. This is classification, not survival. — [TableShift](https://arxiv.org/abs/2312.07577)
- The target/source density ratio is hard to estimate in high dimensions, which motivates a lower-dimensional representation. — [Latent-space weighting](https://arxiv.org/pdf/2610.15571) (search extract only)
- For censored outcomes with an unlabelled target, one method uses Kaplan-Meier pseudo-observations and multicalibration, with propensity weighting as the comparator. — [Multicalibration for survival](https://arxiv.org/html/2405.15948v4) (search extract only; it did not show C-index gains)

### Inferences
- Weighting corrects covariate shift, not a changed feature-outcome relation. "Visit count" may mean different things in registry and trial, so removal is better than weighting.
- With about 290 features, a domain classifier may separate the groups almost perfectly. Fit it on 5-15 clinical features only.
- Monotone within-group recalibration cannot change C within a group. Adding a constant per STUDYTYPE is therefore useless; only within-group order matters.
- Pseudo-labels add no outcome information.

**Implementation**
- Weights: `sklearn` logistic regression; clip (for example 0.2-5); report effective sample size `(sum w)^2 / sum w^2`; reject if below about 50% of n (my rule of thumb). Pass as `sample_weight` (XGBoost) or `weights_col` (lifelines). Runs offline on CPU, inside the notebook because real test X is hidden.

### Gaps
- No head-to-head of these methods on C-index at n of about 1,000 was found. CORAL and self-training were not searched separately.

## Priors: shrinking toward literature coefficients

### Takeaway
The best-motivated modelling change for the trial stratum. Published gains come from large, well-matched patient-level sources, so expect much less from literature hazard ratios.

### Cited Findings
- `survkl` maximises `l(b) - eta * KL(external || internal)`. This equals replacing each event indicator with `(delta + eta * delta_ext)/(1 + eta)`. Published coefficients or any risk score suffice; ridge, lasso and elastic-net versions exist; eta and lambda are chosen by CV. The vignette gives no performance results. — [survkl Methods](https://cran.r-project.org/web/packages/survkl/vignettes/Methods.html)
- Colorectal study, 27,379 SEER source patients: Cox-type network C rose 0.787 to 0.811 at the full target sample, and 0.696 to 0.808 at n=100. — [Transfer study](https://arxiv.org/html/2501.12421v1)

### Inferences
- At 606 events, strong features are already estimated reasonably, so the prior matters mainly for sparse, often-missing or registry-distorted features.
- CV on registry data will understate any trial benefit and tends to choose too small a prior weight. Fix a moderate weight in advance and require only that registry CV does not fall materially.

**Implementation (no R needed)**
- Ridge toward `b0`: write `b = b0 + d`, use `X @ b0` as a fixed offset and penalise only `d`. XGBoost: pass it as `base_margin` with `objective="survival:cox"`. Linear: a short scipy/PyTorch Breslow partial likelihood with penalty `lambda * ||b - b0||^2`.

### Gaps
- No study found tests literature-only priors for metastatic breast cancer PFS from registry to trial.

## Tabular foundation models and licences

### Takeaway
TabICL is the clean licence choice. TabPFN 2.5 and later are allowed for entering Kaggle but not for sponsor commercial use. On C-index these models roughly match, not beat, Cox and RSF.

### Cited Findings
**Performance**
- 54 static datasets, mean C-index: MITRA-CF 0.699, CoxPH 0.695, RSF 0.692, TabPFN-2.5 0.665-0.675. — [BinSurv](https://arxiv.org/html/2601.22259)
- Nine clinical datasets: METABRIC (n=1,904) TabICL 0.651 zero-shot / 0.664 fine-tuned vs 0.654 best conventional; GBSG (n=2,232) 0.672 / 0.670 vs 0.675; WHAS500 (n=500) 0.681 / 0.783 vs 0.778. Fine-tuning usually helped. The paper has internal number inconsistencies. — [Survival-aware adaptation](https://arxiv.org/html/2606.12006v1), [code](https://github.com/kaylode/survival-fm) (repository and licence not checked)

**Licences** (reading of the texts, not legal advice)

| Model | Licence | Sponsor commercial/internal business use |
|---|---|---|
| TabICL | BSD-3-Clause [code](https://raw.githubusercontent.com/soda-inria/tabicl/main/LICENSE) and [weights card](https://huggingface.co/jingang/TabICL); the `forecast` module is Apache-2.0 | Yes, keep notices |
| TabPFN v2 | [Prior Labs License 1.1](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt): Apache 2.0 plus attribution | Yes. If distributed: include licence, display "Built with PriorLabs-TabPFN"; distributed models trained on its outputs need names starting "TabPFN" |
| TabPFN 2.5 | [Non-commercial](https://huggingface.co/Prior-Labs/tabpfn_2_5/raw/main/LICENSE) | No, without a paid licence |
| TabPFN 3.5 (package default) | [Non-commercial](https://huggingface.co/Prior-Labs/tabpfn_3_5/raw/main/LICENSE) | No, without a paid licence |

- The 2.5 and 3.5 licences name Kaggle-type contests as permitted, provided results are not used in commercial decisions, deliverables or products. Outputs are also non-commercial only. — [3.5 licence](https://huggingface.co/Prior-Labs/tabpfn_3_5/raw/main/LICENSE), [2.5 licence](https://huggingface.co/Prior-Labs/tabpfn_2_5/raw/main/LICENSE)

**Limits and offline use**
- TabICLv2 was pre-trained on 300-48K rows and 2-100 columns, and may degrade well beyond 100 features. Pass a local `.ckpt` as `model_path`. — [TabICL README](https://raw.githubusercontent.com/soda-inria/tabicl/main/README.md)
- TabPFN works offline once weights are downloaded. Calling `TabPFNRegressor()` loads non-commercial 3.5; use `create_default_for_version(ModelVersion.V2)`. Older versions have a 1,000-row CPU limit by default, so use a GPU. — [TabPFN README](https://cdn.jsdelivr.net/gh/PriorLabs/TabPFN@main/README.md)

### Inferences
- For a prize-eligible entry, use TabICL or TabPFN v2 only, and pin the version. Permission to enter a contest does not let a winner grant the sponsor commercial rights.
- Feed 30-80 selected features. Either classify "progressed by t" at several horizons with censoring weights, or regress an out-of-fold-safe Cox/Kaplan-Meier pseudo-target.

### Gaps
- The competition's exact winner-licence wording was not checked here. The TabPFN v2 regressor licence is linked by the README but only the classifier text was read.

## Lessons from CIBMTR

### Takeaway
Top teams split the problem into "will the event occur" and "in what order", then merged and ensembled. The structure transfers; its size of benefit may not.

### Cited Findings
- First place: classifiers for P(efs=0) and regressors trained separately, joined by a merge function; the regressor focuses on ranking efs=1. Models included XGBoost, LightGBM, CatBoost, NN/TabM, GNN and pairwise-rank-loss networks. Merge parameters used 5-fold validation; weights used Optuna; the split was stratified on event and race. CV 0.6965. — [1st place write-up](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/writeups/minerppdy-1st-place-solution-2-targets-and-ensembl) (from search extract, which also says 2nd and 4th were similar; the page body did not load)
- A team reporting 24th: single CatBoost LB 0.688, full ensemble private 0.694. Its best-CV submission scored 0.694 private; its best-public submission scored 0.690. Feature selection and language models did not help. — [24th solution](https://github.com/Lizhecheng02/Kaggle-CIBMTR)

### Inferences
- The large ensemble added only about 0.006 over one CatBoost, and the CV-chosen submission won. Both favour small ensembles and trusting CV.
- CIBMTR's classifier trick exploits censored patients having long follow-up. Here, test it with follow-up time in mind: registry censoring may reflect data cut-off, and the pattern may differ in trials.

### Gaps
- Merge formula and ablations were not retrievable.

## Statistical noise and validation practice

### Takeaway
One test stratum has a C-index standard error (SE) of about 0.02-0.04. Differences below about 0.01 cannot be resolved by the leaderboard.

### Cited Findings
- High variance in a selection criterion causes over-fitting in model selection, with effects comparable to differences between algorithms. — [Cawley & Talbot 2010](https://jmlr.csail.mit.edu/papers/v11/cawley10a.html)
- Ordinary t-tests on CV folds underestimate variance and inflate false positives; Nadeau-Bengio corrections address resampled, k-fold and repeated k-fold designs. — [correctR](https://cran.r-project.org/web/packages/correctR/readme/README.html)

**Own simulation** (not a published source: exponential hazards, random censoring, 49% events, true C about 0.62-0.64; 1,500 runs, 400 for n=1,146)

| n | SE of C | SE of difference, scores correlated 0.90 | SE of difference, scores correlated 0.64 |
|---|---|---|---|
| 120 | 0.040 | 0.020 | 0.038 |
| 346 | 0.024 | 0.012 | 0.021 |
| 574 | 0.018 | 0.009 | 0.017 |
| 1,146 | 0.013 | 0.006 | 0.012 |

### Inferences
- Mean of the two strata (346 and 574): SE about 0.015; paired difference about 0.007 for similar models and 0.013 for dissimilar ones.
- A model truly better by 0.005 would win on the full test set only about 65-75% of the time.
- Repeating CV removes split and seed noise, not the noise from having only 1,146 patients.

**Protocol**
1. Fix folds: 5-fold x 10 repeats, stratified by event and time; all preprocessing, selection and target transforms inside folds.
2. Compare models on identical splits. Bootstrap patients on repeat-averaged out-of-fold scores for the paired difference.
3. Accept a change only if it is positive in most repeats, does not hurt trial-like slices, and has a prior rationale. Treat gains below 0.005 as ties and keep the simpler model.
4. Log every experiment; nest CV for tuning.
5. Use coarse ensemble weights. Choose two final submissions that differ in design: one best-CV, one portable-feature/prior-heavy.

### Gaps
- Real censoring will shift these SEs; rerun by bootstrapping real out-of-fold predictions.
