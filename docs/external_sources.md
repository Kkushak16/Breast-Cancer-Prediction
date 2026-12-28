# External sources used in submissions

| Source | Version | Licence | URL |
|---|---|---|---|
| TabPFN v2 regressor weights | Kaggle model version 1 | Prior Labs License 1.1 (Apache 2.0 plus attribution) | https://www.kaggle.com/models/prior-labsai/tabpfn-v2-models |
| tabpfn | 2.2.1 | Prior Labs License 1.1 | https://pypi.org/project/tabpfn/2.2.1/ |
| tabpfn-common-utils | 0.2.23 | Apache 2.0 | https://pypi.org/project/tabpfn-common-utils/ |
| TabICL v2 regressor weights (from version 4) | `tabicl-regressor-v2-20260212.ckpt`, revision `4dcd344e` | BSD 3-Clause | https://huggingface.co/jingang/TabICL |
| tabicl (from version 4) | 2.2.1 | BSD 3-Clause, forecast module Apache 2.0 (not used) | https://pypi.org/project/tabicl/2.2.1/ |
| einops (from version 4) | 0.8.2 | MIT | https://pypi.org/project/einops/ |
| posthog | 8.20.1 | MIT | https://pypi.org/project/posthog/ |
| catboost (version 6 only) | the version in the Kaggle image | Apache 2.0 | https://pypi.org/project/catboost/ |
| distro | 1.9.0 | Apache 2.0 | https://pypi.org/project/distro/ |
| eval-type-backport | 0.4.0 | MIT | https://pypi.org/project/eval-type-backport/ |
| nvidia-ml-py | 13.620.70 | BSD | https://pypi.org/project/nvidia-ml-py/ |

`posthog` is TabPFN's telemetry client. The notebook turns telemetry off and runs without internet.
No external patient data is used.

## Ideas from public notebooks

No code was copied. The second submission uses ideas from [Novartis: Frontier Program](https://www.kaggle.com/code/matterhorn3838/novartis-frontier-program), which itself builds on other public notebooks: treatment-timing features, and a ranker trained on patient pairs with a second-degree kernel.

`src/tree_check.py` tests a tree panel, an idea from [caoyupeng's V13](https://www.kaggle.com/code/caoyupeng/novartis-bc-v13-peak-072). It is not used in a submission.

`src/history_check.py` tests stage-change and treatment-coverage facts, an idea from a public daily study by `ghazarosbarseghyan91`. It is not linked because it contains patient IDs. The facts are not used in a submission.

`src/student_check.py` tests a survival-time model with Student-t errors, an idea from a [forum post](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/769858). It is not used in a submission.

`src/target_check.py` tests two more ideas, the first used in version 6 only: "progressed by day N?" classifiers (goodpjw2008's seven time points, as described in [samfawzi82's notebook](https://www.kaggle.com/code/samfawzi82/registry-to-trial-transferable-cox-blend)) and average progression-free time as a target ([leoprovorov](https://www.kaggle.com/code/leoprovorov/novartis-day-100-risk-set)).
