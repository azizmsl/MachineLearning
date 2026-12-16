# Full 16-Dataset Ensemble Learning Project

This workspace contains the original four-dataset exploratory notebook and an expanded workflow for the 16 datasets used by Mahajan et al. (2024).

## Contents

- `machine.ipynb`: data understanding, visualisations, four-heart-dataset comparison, and the full-study runner. A Markdown purpose cell precedes each code cell.
- `data/raw/D1.csv`–`D16.csv`: canonical dataset files from the companion project. These are kept separate from `datasets/`, which contains the four files used by the original notebook and has a different D1–D4 ordering.
- `src/`: data profiling, preprocessing, model definitions, training, evaluation, and analysis scripts.
- `reports/`: dataset understanding, project notes, and paper Tables 15–16 aggregate reference values.
- `results/`: generated figures, metric CSVs, predictions, and paper comparison tables, including a 240-row six-metric comparison.

## Run the full workflow

Open `machine.ipynb` in the project root and run Section 21. It profiles the 16 datasets, creates the dataset comparison, evaluates 15 model variants on each dataset with seed 42 and five-fold tuning, then computes aggregate metrics, rankings, RPI, and best-model counts. Sections 22 and 24 compare the aggregate and all 240 model/dataset rows with the paper's Tables 3, 5, 7, 9, 11, 13, 15, and 16.

The experiment runner saves each completed model result and can resume if interrupted. It uses exhaustive `GridSearchCV` for every declared parameter grid and selects hyperparameters by accuracy, matching the article's stated selection metric. Accuracy is also the default for both binary and multiclass datasets. The full run can take a substantial amount of time, especially on D15 (10,015 rows).

Section 26 is a separate duplicate-retention sensitivity run. It writes to `results/article_style/` and does not replace the primary results. It is complete at 240 rows and uses the updated exhaustive search code. It still uses seed 42, the project's 80/20 split and preprocessing, and lesion grouping on D15 because the paper does not specify these details. Its comparison files are `results/article_style/paper_all_metrics_comparison.csv` and `results/article_style/paper_all_metrics_summary.csv`.

The runner also has optional `--include-id-features`, `--ignore-groups`, and `--categorical-encoding ordinal` switches for separate reproduction probes. They do not change the default or existing results. A D15 Decision Tree probe using these assumptions is saved in `results/article_closer_probe/`; it still does not match the article's reported D15 score.

## Reproduction limits

The paper reports 16 datasets, 15 model variants, six metrics, five-fold tuning, and accuracy-based model selection. It does not fully specify the split ratio, random seed, parameter grids, preprocessing, or exact stacking designs. So the project can reproduce the stated workflow, but it cannot guarantee identical scores from the paper. In particular, the article reports 100% accuracy for nearly all D15 models; the available HAM10000 tabular experiments do not reproduce that, even when the identifier fields are included. The published score should not be forced into the result files. The comparison report records the observed gaps and assumptions.

## Reference

Mahajan, P., Uddin, S., Hajati, F., Moni, M. A., & Gide, E. (2024). *A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets*. Health and Technology, 14, 597–613. https://doi.org/10.1007/s12553-024-00835-w

