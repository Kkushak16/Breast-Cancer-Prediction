# Breast Cancer Progression Prediction

Work on the Kaggle competition [Novartis: Breast Cancer Progression Prediction](https://www.kaggle.com/competitions/novartis-breastcancer). The task is to rank patients with advanced breast cancer by how early their disease will progress, using their history and the first 99 days of treatment. The training data come from a registry. Half of the score comes from clinical-trial patients, for whom there are no training labels.

**This repo contains no patient data.** The competition rules forbid redistribution. Read [RULES.md](RULES.md) first.

| Path | What it is |
|---|---|
| [RULES.md](RULES.md) | Competition rules, host answers and our own discipline |
| [reports/Novartis PFS competition edge.md](reports/Novartis%20PFS%20competition%20edge.md) | What we know, what is left to gain, next steps |
| [reports/Novartis PFS top team methods.md](reports/Novartis%20PFS%20top%20team%20methods.md) | What the public 0.72 recipes do, and which ideas are worth testing |
| [src/metric.py](src/metric.py) | Domain-stratified C-index, checked against `lifelines` |
| [src/baseline_cox.py](src/baseline_cox.py) | 30-feature ridge Cox, shift proxies, leaderboard noise |
| [src/tabpfn_check.py](src/tabpfn_check.py) | TabPFN v2 against the Cox on identical folds |
| [src/prior_cox.py](src/prior_cox.py) | Ridge Cox that starts from published effects |
| [src/blend_check.py](src/blend_check.py) | First blend comparison on identical folds |
| [src/rich_check.py](src/rich_check.py) | Treatment-timing features and pair rankers |
| [src/registry_check.py](src/registry_check.py) | Extra facts for registry patients only, chosen and confirmed on separate seeds |
| [src/registry_tabpfn.py](src/registry_tabpfn.py) | Other training targets for TabPFN, none kept |
| [src/target_check.py](src/target_check.py) | "Progressed by day N?" models and average progression-free time as a target, none kept in version 4; version 6 uses the day-N models |
| [src/tree_check.py](src/tree_check.py) | Boosted Cox and extra trees for registry patients, no gain |
| [src/history_check.py](src/history_check.py) | Stage-change and treatment-coverage facts, no gain |
| [src/student_check.py](src/student_check.py) | Survival-time model with Student-t errors, a tie |
| [src/bundle_check.py](src/bundle_check.py) | Similarity weighting (no gain) and the version 6 bundle (small gain, below our limit) |
| [src/tabicl_check.py](src/tabicl_check.py) | TabICL v2 as a fourth model |
| [kaggle/](kaggle/) | Offline submission notebook, its builder and a local check |
| [docs/external_sources.md](docs/external_sources.md) | Outside models and packages, with licences |
| `research_notes/` | Sourced notes: prognostic factors, external data, methods |

## How the submission works

The first diagram shows where each part runs, the second how version 6 makes a prediction; version 4 is the same without the purple dashed part. Version 5 also hides age and menopause status from the trial models: `python kaggle/build_notebook.py AGEGROUP MENOSTAT`. Version 6 adds day-N models at 20% of the vote and larger TabPFN and TabICL averages: `python kaggle/build_notebook.py --bundle`. The committed notebook is version 6.

![On this computer, patient tables feed the model code, which is validated, copied into a notebook and checked for parity. The private notebook runs offline on Kaggle and is scored there. GitHub gets code and reports only.](docs/architecture.svg)

![Patient tables become clinical facts for everyone and recording facts for registry patients only. Four models rank patients, version 6 adds day-N models with 20% of the vote, the ranks are averaged inside each study, and checks run before submission.csv is written.](docs/pipeline.svg)

## Run it

Accept the competition rules on Kaggle, then:

```bash
kaggle competitions download novartis-breastcancer -p Datasets/novartis-breastcancer
cd Datasets/novartis-breastcancer && unzip novartis-breastcancer.zip && cd ../..

uv run --no-project --python 3.12 --with lifelines python src/metric.py
uv run --no-project --python 3.12 --with scikit-survival python src/baseline_cox.py

# TabPFN: fetch prior-labsai/tabpfn-v2-models/other/default with kagglehub first
uv run --no-project --python 3.12 --with "scikit-survival,tabpfn==2.2.1" python src/tabpfn_check.py 0
```

## Submission notebook

Edit `src/` or `kaggle/build_notebook.py`, not the `.ipynb`. The builder copies the model code from `src/`.

```bash
python kaggle/build_notebook.py
uv run --no-project --python 3.12 --with "scikit-survival,tabpfn==2.2.1,tabicl==2.2.1,catboost,pyarrow" python kaggle/check_notebook.py
kaggle kernels push -p kaggle   # private run, does not submit
```

Built with PriorLabs-TabPFN.
