# Prognostic factors for PFS on CDK4/6 inhibitor + endocrine therapy (HR+/HER2- advanced breast cancer)

HR > 1 = faster progression. Source tags: **[T]** table/full text read; **[A]** abstract only; **[S]** search summary only, unverified. RW = real-world. PMC papers were read through the Europe PMC API. Published aggregate evidence only; nothing here maps to masked competition columns.

## Which baseline factors have multivariable HRs, and how large are they?

### Takeaway
Best single prior set: the French first-line cohort (n=4,283), where adjusted HRs are only 1.2-1.3 each. Liver metastases, endocrine resistance/short treatment-free interval (TFI) and later line are stronger (about 1.5-3), but those estimates come from small cohorts and are probably inflated.

### Cited Findings

| Factor (contrast) | HR (95% CI) | Population | Source |
|---|---|---|---|
| Non-visceral vs visceral | **0.82 (0.75-0.89)** adj | RW France, 1st line, n=4,283 | [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC12933627) |
| ≥3 vs <3 metastatic sites | **1.32 (1.20-1.46)** adj | same | same |
| Grade III vs I/II | **1.31 (1.19-1.43)** adj | same | same |
| De novo vs recurrent | **0.81 (0.75-0.87)** adj | same | same |
| Age ≥65 vs <65 | **0.98 (0.91-1.05)** adj | same | same |
| Visceral yes vs no | 1.47 (1.08-2.00) adj | RW China, mixed lines, n=344 | [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC11504203) |
| Liver yes vs no | 2.78 (2.06-3.77) **univariable** | same | same |
| ECOG ≥1 vs 0 | 1.42 (1.00-2.00) adj | same | same |
| PgR >10% vs ≤10% | 0.73 (0.53-0.99) adj | same | same |
| Ki-67 >30% vs ≤30% | 1.89 (1.40-2.55) adj | same | same |
| Line 1 / 2 / 3-4 vs ≥5 | 0.18 / 0.31 / 0.49 adj | same | same |
| Age ≤60 vs >60 | 1.26 (0.77-2.08) adj | same | same |
| De novo; menopausal status; prior adjuvant chemo; adjuvant ET | all null, univariable | same | same |
| Nonsteroidal AI vs fulvestrant | 0.64 (0.46-0.89) uni → **1.07 (0.74-1.56) adj** | same | same |
| Endocrine resistant vs sensitive | 2.50 (1.34-4.65) adj | RW, ribociclib-dominant, n=92 | [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC12654086) |
| ≥3 vs <3 sites | 3.06 (1.39-6.76) adj | same | same |
| Line ≥3 vs 1 | 2.51 (1.12-5.63) adj | same | same |
| ECOG ≥2 vs 0-1 | 2.10 (1.03-4.31) uni → 1.25 (0.48-3.22) adj | same | same |
| Visceral disease | 1.72 (1.22-2.41) adj, 4-month landmark | RW ribociclib, n=259, 142 events | [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC13565387) |
| Line >2 vs 1 | 3.59 (2.23-5.81) adj | same | same |
| ECOG ≥2 vs 0-1 | 1.35 (0.62-2.98) adj | same | same |
| Age >75 vs ≤75 | 0.77 (0.67-0.90) adj; ribociclib only 0.93 (0.76-1.13) | RW Italy PALMARES-2, 1st line, n=1,982 | [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC13138180) |
| Ribociclib vs palbociclib | 0.83 (0.73-0.95) adj | same study | [A](https://doi.org/10.1016/j.annonc.2025.03.023) |
| Fulvestrant vs AI | 0.67 (0.32-1.36) adj | RW, elderly | [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC11505617) |
| BMI ≥25 vs <25 | 0.99 (0.55-1.76) adj | same | same |

### Inferences
- Suggested sign priors: liver +, visceral +, site count +, grade 3 +, PgR-negative +, ECOG +, short TFI/endocrine resistance +, later line +, de novo −, bone-only −.
- Suggested log-HR magnitudes (my judgement): 0.2-0.3 for visceral, sites, grade, de novo, PgR; 0.3-0.4 for ECOG; 0.5-0.8 for liver and endocrine resistance; about 0 for menopausal status, endocrine partner and BMI once line and resistance are included.
- The endocrine-partner effect vanishes after adjustment: fulvestrant marks later line/resistance (confounding by indication).
- Age should be weak or slightly protective, not harmful.

### Gaps
- No verified adjusted HR for liver, bone-only, TFI in months, or prior chemotherapy for advanced disease on PFS. PALMARES-2 has a fully adjusted forest plot, but as a figure, not extractable text.

## Do factors differ between trials and real-world registries?

### Takeaway
Direction is broadly consistent. Main differences: ECOG looks prognostic in trials but nearly flat in RIBANNA, and age is strongly protective in RIBANNA but absent in MONARCH.

### Cited Findings
- **MONARCH 2+3 (trials; abemaciclib or placebo).** Multivariable p-values: liver <.0001, bone-only .0007, grade .0017, ECOG .0020, PgR .0070. Age was null (p=.93), as was prior (neo)adjuvant chemo (p=.32). Visceral disease and organ count were significant univariably but dropped out of the stepwise model. In MONARCH 3, TFI (p=.0225) and time from diagnosis to recurrence (p=.0224) were univariably prognostic; de novo was null (p=.93). The table reports **p-values, not HRs** — [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC6299082)
- **RIBECCA (phase 3b, ribociclib + letrozole, n=487).** Multivariable Cox: higher ECOG, higher grade and PgR-negative were unfavourable. Median PFS (mPFS) was 21.8 months in first-line postmenopausal vs 11.0 in premenopausal/pretreated patients. HRs are not in the abstract — [A](https://doi.org/10.1016/j.ejca.2023.113480)
- **CompLEEment-1 (phase 3b), median time to progression.** Overall 27.1 months; visceral 22.9; visceral + ECOG 2, 18.8; visceral + prior chemo for advanced disease, 13.7 — [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC9073296)
- **RIBANNA (registry, first-line ribociclib, n=1,852), overall mPFS 35.0 months**, unadjusted subgroups — [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC13139987):

| Subgroup | mPFS, months (95% CI) |
|---|---|
| TFI ≤12 vs >12 months | 17.9 (15.0-20.4) vs 40.1 (32.6-45.8) |
| Grade 3 vs 1-2 | 26.3 (22.5-30.5) vs 38.0 (33.7-41.5) |
| CNS/liver/lung vs bone-only vs skin/nodes/other | 27.1 vs 38.8 vs 40.5 |
| Age ≤65 vs >65 | 28.0 (24.9-30.8) vs 43.6 (39.7-49.8) |
| ECOG 0 / 1 / >1 | 38.8 / 33.0 / 35.8 (overlapping CIs) |

- RIBANNA's Cox model adjusted for age, prior therapy, ECOG, grade and metastasis status, but the main text reports only treatment-cohort HRs. — same source.
- **Effects fade over time.** In RIBANNA, liver metastases and grade 3 were no longer adverse after 2 years of disease control; short TFI stayed adverse — [A](https://pmc.ncbi.nlm.nih.gov/articles/PMC12146538)

### Inferences
- Approximate HRs from RIBANNA median ratios (exponential assumption, unadjusted): TFI ≤12 months 2.2; age ≤65 1.6; grade 3 1.4; visceral-type vs bone-only 1.4; ECOG 1 vs 0 1.2.
- For transfer to a trial stratum: trust liver, grade, PgR and TFI. Shrink the registry age effect. Do not let a flat registry ECOG coefficient go negative.
- Fading effects imply non-proportional hazards; early-weighted or time-varying fits may suit liver and grade.

### Gaps
- No multivariable PFS HRs found from MONALEESA-2/3/7 in open text. RIBANNA covariate HRs may be in its supplement (not checked).

## What do early on-treatment signals (~3 months) show, and is there immortal-time bias?

### Takeaway
Evidence is weak and contradictory. Dose-reduction HRs range from 0.62 to 1.67 depending on design; "ever reduced" analyses are vulnerable to immortal-time bias. Treat these signals as low-confidence with strong shrinkage.

### Cited Findings

| Signal | PFS result | Design | Source |
|---|---|---|---|
| Dose adjustment (ever) | 0.89 (0.76-1.04) adj | RW US palbociclib, n=1,302 | [A](https://pmc.ncbi.nlm.nih.gov/articles/PMC11986547) |
| Dose reduction | 1.67 (1.02-2.72) | RW postmenopausal, n=164 | [A](https://doi.org/10.1080/14737140.2025.2490289) |
| Dose reduction | 0.62 (0.33-1.18) adj | RW, n=92 | [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC12654086) |
| Grade 3 neutropenia: dose kept vs delayed/reduced | 0.67 (0.45-0.99) adj | RW Korea | [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC10582537) |
| Any neutropenia, cycles 1-2 | 0.19 (0.07-0.52) adj; grade 3-4: 0.87 (0.51-1.47) unadjusted | Phase 2, **single-agent** palbociclib, 61 breast patients | [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC7492243) |
| Cycle-1 neutropenia; dose reduction | no PFS difference | RW, 1st line, n=150 | [A](https://pmc.ncbi.nlm.nih.gov/articles/PMC10473893) |
| Neutrophil/lymphocyte ratio change by ~12 weeks | 1.15 per SD (0.97-1.37) adj | RW ribociclib, **4-month landmark** | [A](https://pmc.ncbi.nlm.nih.gov/articles/PMC13565387) |
| PPI use | 2.09 (1.41-2.95) pooled; ribociclib 1.74 (1.02-2.97) | Meta-analysis, 9 studies, n=2,737 | [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC11102992) |
| PPI use | 6.82 (3.33-13.96) adj | RW, n=92; authors note possible confounding | [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC12654086) |

- RIBANNA mPFS by relative dose intensity: 40.9 months (lowest), 40.5 (middle), 28.6 (full dose). Low-intensity patients were older, and the authors warn against causal reading. Pooled MONALEESA shows the opposite order: 24.8, 24.9, 29.6 months — [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC13139987)
- The neutropenia study restricted exposure to the first 56 days specifically to limit immortal-time bias — [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC7492243)
- A Danish ESMO 2023 abstract using a 3-month landmark reported a death HR of 1.49 with dose reduction, and suggested immortal-time bias explains earlier favourable findings. Overall survival, not PFS — [S](https://oncologypro.esmo.org/meeting-resources/esmo-congress-2023/detrimental-effect-on-overall-survival-of-cdk4-6-inhibitor-dose-reduction-if-immortal-time-bias-is-considered)

### Inferences
- "Ever/average" exposures (RIBANNA dose intensity, ever-reduced) accumulate with time on treatment, so they favour long survivors. A fixed ~99-day window greatly reduces this but does not remove it: anyone progressing or leaving before the window closes has less time to record events, visits or questionnaires.
- Practical check: refit with only patients still at risk at the window's end. If a count-type feature loses its effect, it was probably measuring follow-up time.

### Gaps
- No PFS HRs found for change in EORTC QLQ-C30/BR23, ECOG change, weight loss or serious adverse events. The QoL papers found model time to deterioration by treatment arm, not QoL as a predictor.
- Search summaries mentioned a study with no PPI effect (19.3 vs 20.7 months) and a Dutch study with no effect of early neutropenia-related modifications [S]; neither was opened.

## What C-index do published PFS models achieve?

### Takeaway
About 0.71-0.74 at best with internal validation; about 0.62 for a simple clinical model from a landmark. No externally validated result was found.

### Cited Findings

| Model | C-index (95% CI) | Data | Source |
|---|---|---|---|
| MONALEESA-2/3/7 late fusion, clinical + genomic | 0.727 (0.641-0.799) | Trials; train 1,355, test 382 | [A](https://doi.org/10.64898/2026.10.09.26364892) |
| CoxNet and gradient boosting, baseline clinical | both 0.74 (0.67-0.80) | RW 1st line, n=459, 70/30 split | [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC12890713) |
| Clinical nomogram | 0.714 (0.640-0.787) | RW China, mixed lines, n=344 | [A](https://pmc.ncbi.nlm.nih.gov/articles/PMC11504203) |
| Multivariable Cox, 4-month landmark | 0.62 (apparent) | RW ribociclib, n=259 | [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC13565387) |

- In the n=459 study the penalised linear Cox matched boosting (GBM used depth 1, 16 trees). Top predictors: liver metastases, Ki-67, primary endocrine resistance — [T](https://pmc.ncbi.nlm.nih.gov/articles/PMC12890713)

### Inferences
- A clinical-only score around 0.70 is near the published ceiling. Mixed-line cohorts gain discrimination from line of therapy, so first-line-only data should score lower.
- Boosting's lack of advantage supports a heavily regularised Cox model with sign constraints.

### Gaps
- The medRxiv full text returned HTTP 403, so its clinical-only C-index, feature HRs and any landmark details are unverified.
