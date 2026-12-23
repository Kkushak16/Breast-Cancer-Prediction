# External datasets and published curves for the Novartis PFS model

Checked 2026-12-23. No patient files were downloaded, no accounts made, no terms accepted. **[U]** = unverified. Host rulings are as supplied in the assignment; I did not re-read the forum. Verdicts are my reading, not legal advice.

## Which external datasets are legal and useful?

### Takeaway
No openly licensed, patient-level CDK4/6-inhibitor cohort with confirmed PFS was found. The best usable resource is published aggregate evidence (RIBANNA, RIBECCA, MONALEESA). The only patient-level leads worth following up are two ODbL MSK breast studies and two CC BY ctDNA tables; their PFS content is unconfirmed.

### Cited Findings

| Dataset | Patients | HR+/HER2- metastatic | PFS / progression | CDK4/6i | Licence | Access | Verdict |
|---|---|---|---|---|---|---|---|
| [GENIE BPC BrCa 1.0-public](https://www.aacr.org/wp-content/uploads/2025/12/20231102_Breast-1.0-public_preview_graphics-1.pdf) | 1,130; age 18-56 at sequencing; sequenced 2013-18 | ER/PR/HER2 and stage recorded; subset count not stated | **Yes**: PFS-I (imaging), PFS-M (oncologist), per regimen | All systemic drugs recorded; CDK4/6i count not shown | Terms of access, text not seen **[U]**. PRISSMM content "informational and research purposes only" | [Account + terms](https://aacrprojectgenie.org/data/); **leaves Synapse 12/31/2026** | **Ask host** |
| [MSK-CHORD](https://github.com/cBioPortal/datahub/tree/master/public/msk_chord_2024) | 24,950; [5,368 breast](https://pmc.ncbi.nlm.nih.gov/articles/PMC11655358/) | Receptor status is NLP-derived; subset count not found | NLP radiology progression timeline, not adjudicated PFS | Treatment timeline exists; CDK4/6i count **[U]** | **CC BY-NC-ND 4.0**; commercial use by contact | Open download | **Avoid** |
| [MSK metastatic breast / INK4 2021](https://github.com/cBioPortal/datahub/tree/master/public/breast_ink4_msk_2021) | 1,365 tumour/normal pairs | Metastatic; HR+ share **[U]** | **[U]** (timeline file exists) | Built to study CDK4/6i resistance; exposure fields **[U]** | **ODbL 1.0** in repo | Open download | **Ask host** (share-alike), then check columns |
| [MSK breast 2018](https://github.com/cBioPortal/datahub/tree/master/public/breast_msk_2018) | 1,918 cancers; [1,501 HR+](https://pmc.ncbi.nlm.nih.gov/articles/PMC6327853/) | Mixed | **[U]** | **[U]** | ODbL 1.0 | Open download | Ask host; low priority |
| [METABRIC](https://github.com/cBioPortal/datahub/tree/master/public/brca_metabric) | 2,509 primary tumours | No, primary | Relapse/OS, not metastatic PFS **[U]** | Not expected: predates the class **[U]** | ODbL 1.0 | Open download | **Avoid**: wrong setting |
| [TCGA-BRCA](https://github.com/cBioPortal/datahub/tree/master/public/brca_tcga_pan_can_atlas_2018) | ~1,100 **[U]** | Almost none **[U]** | Derived progression interval **[U]** | No **[U]** | "Broad Institute GDAC TCGA Analysis Pipeline License" | Open download | **Avoid**: wrong setting |
| [Rotterdam](https://rdrr.io/cran/survival/man/rotterdam.html) | 2,982 primary | No | Relapse and death days | No | [LGPL ≥2](https://cran.r-project.org/web/packages/survival/index.html) (package) | R package | **Code tests only** |
| [GBSG2](https://rdrr.io/cran/TH.data/man/GBSG2.html) | 686 | No | Recurrence-free days | No | [GPL-3](https://cran.r-project.org/web/packages/TH.data/index.html) (package) | R package | **Code tests only** |
| [SEER](https://seer.cancer.gov/data-software/documentation/seerstat/nov2025/seer-dua-nov2025.html) | Very large | Stage/receptors **[U]** | No progression field **[U]** | No drug names **[U]** | Signed agreement: no release to others; **no AI/ML use by default** | Per-person agreement | **Avoid** |
| [Project Data Sphere](https://data.projectdatasphere.org/documents/resources_data_user_agreement.pdf) | Varies | Breast trial list not verified | Trial-dependent | None confirmed | Revocable, non-sublicensable, cancer-research purpose only; **no sharing with non-users** | Application + authorization | **Avoid** |
| PEARL ctDNA tables [S2](https://doi.org/10.1158/1078-0432.ccr-23-0956) / S3 (Figshare IDs 30710189, 30710186) | 201 / 120 | **Yes** | Abstract analyses PFS; whether the tables hold PFS times **[U]** | Palbociclib + fulvestrant vs capecitabine | Tables **CC BY** on Figshare; article CC BY-NC-ND | Open download | **Ask host** on the conflict; low value (genomic) |
| [BioItaLEE Data S1](https://doi.org/10.1158/1078-0432.ccr-25-0650) (Figshare 32675220) | 287 in trial | **Yes** | File described only as "correlation analysis"; paper says datasets are **not public** | **Ribociclib + letrozole** | File CC BY; article CC BY-NC-ND | Open download | Aggregate use only; **avoid** any patient rows |
| [Zenodo 10055012](https://zenodo.org/records/10055012) | Not shown | CDK4/6i-treated | Unknown | Yes | None stated | **Restricted**, request form | **Avoid** |

Repository search:
- PLOS: two relevant CDK4/6i cohorts. [Paper 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC8297817/) needs Indian Health Ministry clearance for data; [paper 2](https://doi.org/10.1371/journal.pone.0349196) gives raw data only by request to its ethics board.
- [A 2026 Scientific Reports CDK4/6i paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13047036/) says its data are "available" at Zenodo 10055012, but that record is restricted.
- [A 2026 Oncologist paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12923151/) gives a truncated Zenodo link with no record number.
- Dryad: 3 hits across three queries. The two for "ribociclib" are preclinical (e.g. [FGFR resistance](https://doi.org/10.5061/dryad.20j465p)); the third was not inspected.
- Figshare: results were mostly article supplements and summary tables.

### Inferences
- A free download is not enough. MSK-CHORD is open to everyone but fails the Sponsor commercial-use test.
- ODbL has no non-commercial clause, but its share-alike duty could burden a winning submission. Ask before use.
- GENIE BPC is the best structural match (treatment dates, two PFS definitions, performance status). Its young, sequenced cohort and older treatment era limit transfer to ribociclib patients.
- Adjuvant datasets (Rotterdam, GBSG2, METABRIC, TCGA) model relapse after surgery, a different outcome. Pretraining on them is unlikely to help.
- Suggested host question: "May we use (a) ODbL-licensed cBioPortal studies and (b) AACR GENIE BPC public data, given share-alike and terms-of-access conditions?"

### Gaps
- GENIE's full terms were not visible; its [FAQ](https://aacrprojectgenie.org/faq/) does not settle commercial use. The post-2026 download location is not announced.
- cBioPortal's API returned no usable data, so field names for the MSK studies are unconfirmed.
- Zenodo's API returned 403, so Zenodo was covered only by web search. An open cohort there could have been missed. Mendeley Data was not searched directly.

## Which ribociclib Kaplan-Meier curves and forest plots can be digitized?

### Takeaway
Start with RIBANNA (real-world) and the MONALEESA-2 subgroup review (trial). Both are CC BY and carry PFS curves. RIBANNA's conditional-PFS paper is the closest published analogue to a day-99 landmark problem.

### Cited Findings

| Study | Figure | Licence | Key numbers |
|---|---|---|---|
| [RIBANNA 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13139987/) | Fig 2-3: PFS KM, treatment cohorts | CC BY | 1,852 on ribociclib; mPFS 35.0 mo |
| [RIBANNA conditional PFS 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12146538/) | Fig 2 KM; Fig 4 subgroups (age, grade, liver/organ metastases, treatment-free interval) | CC BY-NC-ND | Median conditional PFS 40.5 mo if progression-free at 12 mo |
| [MONALEESA-2 subgroups](https://pmc.ncbi.nlm.nih.gov/articles/PMC6194611/) | Fig 1 PFS subgroup analysis; Fig 2-3 KM by age, visceral, high burden, de novo, prior CT/ET | CC BY | De novo ribociclib vs placebo HR 0.45 |
| [MONALEESA-2 de novo](https://pmc.ncbi.nlm.nih.gov/articles/PMC5847028/) | Fig 2 PFS KM | CC BY | - |
| MONALEESA-3 | Primary PFS paper is [JCO 2018](https://doi.org/10.1200/jco.2018.78.9909), not open access. [Open 2023 update](https://pmc.ncbi.nlm.nih.gov/articles/PMC10469877/) shows OS and **PFS2**, not PFS | 2023: CC BY | [mPFS 20.5 vs 12.8 mo, HR 0.59](https://pmc.ncbi.nlm.nih.gov/articles/PMC12146538/) |
| MONALEESA-7 | Primary PFS paper is [Lancet Oncol 2018](https://doi.org/10.1016/s1470-2045(18)30292-4), not open access. [Open 2022 update](https://pmc.ncbi.nlm.nih.gov/articles/PMC9377723/) has an OS forest plot and PFS2 | 2022: CC BY-NC-ND | [mPFS 23.8 vs 13.0 mo](https://pmc.ncbi.nlm.nih.gov/articles/PMC12146538/) |
| [CompLEEment-1](https://pmc.ncbi.nlm.nih.gov/articles/PMC8505291/) | Fig 1: **time to progression** KM, not PFS | CC BY | 3,246 patients; median TTP 27.1 mo |
| [RIBECCA final](https://doi.org/10.1016/j.ejca.2023.113480) | Multivariable Cox for PFS; figure numbers not checked | CC BY-NC-ND | 487 evaluable; mPFS 21.8 mo (first-line postmenopausal), 11.0 mo (premenopausal/pretreated) |
| [BioItaLEE](https://pmc.ncbi.nlm.nih.gov/articles/PMC13266340/) | Fig 2-3: PFS by ctDNA | CC BY-NC-ND | mPFS 23.4 mo |

- RIBECCA found worse PFS with higher ECOG, higher grade and negative progesterone receptor — [RIBECCA](https://doi.org/10.1016/j.ejca.2023.113480)
- In RIBANNA, liver metastases and grade 3 lost their adverse effect after 2 years of disease control, while a treatment-free interval of 12 months or less stayed adverse — [conditional PFS](https://pmc.ncbi.nlm.nih.gov/articles/PMC12146538/)

### Inferences
- **Use curves for priors, not pseudo-patients.** Digitized curves give times and events by one subgroup at a time, without joint covariates. They can guide feature choice, monotonic constraints or a small fixed clinical risk score. They add little to within-stratum ranking, which is all the C-index rewards.
- Treatment-effect HRs (ribociclib vs placebo) are **not** prognostic HRs. Compare ribociclib-arm curves between subgroups, or use RIBECCA's Cox model.
- Candidate priors: ECOG, grade, PR status, liver/visceral disease, treatment-free interval, line of therapy.
- Prefer CC BY figures. For CC BY-NC-ND papers, cite numerical facts rather than redistributing figures.

### Gaps
- No open pooled MONALEESA-2/3/7 PFS forest plot was found.
- Figures were identified from captions; image quality and numbers-at-risk tables were not inspected. RIBECCA full text was not read.

## Is the Wisconsin data (WDBC / WPBC) useful for PFS?

### Takeaway
No for both. WDBC has no survival outcome. The separate Prognostic set has recurrence times, but in a small non-metastatic cohort.

### Cited Findings
- WDBC: 569 instances, malignant/benign target, 30 cell-nucleus features, no time variable, CC BY 4.0 — [UCI 17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- WPBC: 198 instances, recur/non-recur plus recurrence or disease-free time, CC BY 4.0; patients had **no distant metastases at diagnosis** — [UCI 16](https://archive.ics.uci.edu/dataset/16/breast+cancer+wisconsin+prognostic)

### Inferences
- Both licences are fine; the content is not. Neither page describes the clinical, laboratory or treatment features this task relies on. Verdict: **avoid** both.

### Gaps
- None material.
