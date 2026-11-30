# Analysis code

Reads the feature tables in `data/features/`, applies the trial exclusions, and writes tables and figures to `results/`.

| Script | What it does |
|---|---|
| `stats_tools.py` | Within-participant permutation tests (binary contrasts and repeated-measures correlations), mixed-model cross-checks, likelihood-ratio tests for categorical factors, Benjamini-Hochberg FDR |
| `run_analysis.py` | Behaviour, the two main questions and the ten further questions; writes `results/tables/*.csv` |
| `robustness.py` | Leave-one-participant-out checks, covariate adjustments and replication splits for the main findings |
| `make_figures.py` | Figures 1-8 in `results/figures/` |
| `insights.py` | Exploratory additional insights (awareness, pushback, ratings, detection, upselling, session trends, false alarms, gaze, blinks): `results/tables/insights_*`, figures 9-11 |

Run from the repository root, in this order:

```bash
pip install numpy scipy pandas statsmodels scikit-learn matplotlib
python analysis/run_analysis.py
python analysis/robustness.py
python analysis/make_figures.py
python analysis/insights.py
```

`run_analysis.py` takes about two minutes, mostly the permutation tests and the permutation null for the prediction models. The random seed is fixed, so results are reproducible.
