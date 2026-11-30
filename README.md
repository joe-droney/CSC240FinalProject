# CSC240: Predicting EPL home wins

Milos Bisenic, Joe Droney, Honghan Xu

This project implements the revised prospectus in `output/pdf/revised_prospectus.pdf`. It uses eleven EPL seasons (2014-15 through 2024-25), with 2024-25 held out from model selection.

## Start here with your group

`analysis.ipynb` is the current complete analysis. It includes the original classifiers plus clustering, five research articles, probability diagnostics, error analysis, and an exploratory histogram gradient boosting extension. All outputs are saved in the notebook, so GitHub can display the results without running Python.

Clone this repository, open its folder in VS Code, and create your own environment:

```sh
git clone https://github.com/joe-droney/CSC240FinalProject.git
cd CSC240FinalProject
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\Activate.ps1` instead. Install the Microsoft Python and Jupyter extensions in VS Code, open `analysis.ipynb`, and select this folder's `.venv` as the kernel. Run cells from top to bottom. The included `data/raw` files avoid downloads; missing CSVs are downloaded by the notebook.

Each teammate should use their own `.venv`; it is excluded from Git. Coordinate notebook edits so one person edits it at a time. Pull before starting, and commit and push finished changes before another person begins editing.

The scripts under `src/` and files under `outputs/` reproduce the **earlier baseline analysis**. The report and presentation notes are earlier drafts and do not yet include all notebook additions. Use the notebook as the current source of results. The revised prospectus is in `output/pdf/`.

## Run the earlier script-based analysis

Python 3.9 was used for the recorded run. From this folder:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/download.py
python -m unittest discover -s tests -v
python src/project.py
python src/report.py
```

Existing downloaded files are reused. The analysis itself runs offline. Downloads require an internet connection. Do not edit files inside `.venv/bin`; they are environment tools, not project source.

## Start reading

- `outputs/final_report.pdf`: earlier report draft; not yet updated for the expanded notebook or final IEEE formatting.
- `outputs/final_report.txt`: editable report prose.
- `analysis.ipynb`: the complete project with all analysis code, explanations, figures, and executed results. Its short loading cell reads CSVs from `data/raw` and downloads missing files; it does not require the separate Python scripts.
- `outputs/presentation_notes.txt`: a 6-8 minute speaking outline and questions to prepare for.
- `outputs/test_checks.txt`: recorded automated test results.
- `outputs/environment.json`: versions used in the completed run.
- `outputs/test_metrics.csv`: held-out metrics for every model and baseline.
- `outputs/hypothesis_comparisons.csv`: paired accuracy differences and calendar-week bootstrap intervals.
- `outputs/test_predictions.csv`: every final-test prediction and probability.
- `outputs/selected_configurations.json`: configurations selected exclusively on validation seasons.
- `outputs/data_audit.json`: season counts, missing values, and source-column checks.
- `data/raw/manifest.json`: data URLs and SHA-256 hashes.

## Design decisions fixed before final evaluation

Each match is a row; Y=1 means a home win, and Y=0 combines draws and away wins. Predictors compare each team's prior five league matches. All games on a date receive features before any results from that date are added to history. Histories cross season boundaries; newly promoted teams may initially lack EPL history. Rest is calendar days since the last recorded EPL match, including summer breaks.

The feature sets are (1) prior points, shots on target and rest differences, (2) those features plus goals scored/conceded differences, and (3) full history plus normalized Bet365 pre-closing home/draw/away probabilities. Differences mean home minus away. Missing historical values use training medians and missingness indicators. Missing odds invalidate all three probabilities and are imputed inside each training fold. Scaling is also fitted only on training data.

Validation seasons are 2020-21, 2021-22, 2022-23 and 2023-24; each uses every earlier season for training. Hyperparameters maximize mean validation accuracy. Grid order breaks exact ties. All nine model/feature combinations are locked before the final test. The overall validation winner is reported separately from the configuration with the highest observed test accuracy. Every model is refitted on 2014-15 through 2023-24 and tested on the same 380 matches. Models stay fixed, while histories update after completed test dates. Predictions use probability >=0.5.

The search grids, random seed (240), and bootstrap repetitions (4,000) are in `src/project.py`. No class reweighting or threshold tuning is used. Random forests use 150 trees. Pipelines are saved under `outputs/models/` for reproduction; load only trusted joblib files.

Permutation importance uses the last validation season, never the final test. Because that season also contributed to hyperparameter selection, importance is exploratory, not an independent confirmation. Its error bars show shuffle variability, not confidence intervals. Logistic coefficients are for standardized, imputed inputs and include available missingness indicators.

Bootstrap intervals resample Monday-Sunday calendar weeks jointly across predictions. They describe sampling variation conditional on fitted models and this test season; they do not account for refitting uncertainty, long-range team dependence, or multiple comparisons. Hypothesis comparisons are exploratory and should not be described as definitive significance tests. H3 compares models on the richest common feature set. Seasonal pandemic comparisons use all matches in 2019-20 and 2020-21, including matches with spectators, and do not identify a causal crowd effect.

## Sources

- Football-Data historical EPL files: https://www.football-data.co.uk/englandm.php
- Field definitions: https://www.football-data.co.uk/notes.txt
- Pollard (2008): https://doi.org/10.2174/1875399X00801010012
- Wunderlich et al. (2021): https://doi.org/10.1371/journal.pone.0248590

Raw source snapshots are retained for reproducibility. These sources provide match data and research context; the computed results come from the local analysis.
