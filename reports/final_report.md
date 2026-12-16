# Full 16-Dataset Ensemble Learning Study

## Executive summary

This project compares the 15 model variants used by Mahajan et al. across the 16 canonical datasets identified in the paper. The run currently contains **240 model evaluations** across **16 datasets**, with **15 available model variants** and random seed(s) **42**. Model selection used accuracy, matching the paper's stated selection criterion. The experiment used a stratified 80/20 train/test split and five-fold cross-validation on the training data.

This is a documented reproduction attempt, not an exact replication. The paper does not disclose a random seed, split ratio, full hyperparameter grids, or complete definitions for all model variants. Our implementation records those choices, uses leakage-aware preprocessing pipelines, and removes exact duplicate rows before splitting (except where duplicate retention is configured). The article itself reports scores from its own undisclosed setup; differences should be interpreted as protocol and data effects, not as a direct correction of the published results.

## Research question and paper scope

The reference paper studies bagging, boosting, and stacking variants over heart, liver, diabetes, kidney, and skin disease datasets, using accuracy, precision, recall, F1, ROC-AUC, and AUPRC. It reports aggregate RPI and counts of best-performing models in Tables 15–16. The full paper is [available from Springer](https://link.springer.com/article/10.1007/s12553-024-00835-w).

## Data understanding and quality audit

| ID | Disease | Rows | Features | Classes | Duplicate rows | Missing cells | Main data concern |
|---|---|---|---|---|---|---|---|
| D1 | Heart | 1190 | 11 | 2 | 22.9% | 0.00% | 22.9% duplicates; possible split leakage |
| D2 | Heart | 303 | 13 | 2 | 0.3% | 0.00% | Small sample |
| D3 | Heart | 1025 | 13 | 2 | 70.5% | 0.00% | 70.5% duplicates; high leakage risk |
| D4 | Heart failure | 299 | 12 | 2 | 0.0% | 0.00% | Follow-up time may encode the outcome |
| D5 | Liver | 345 | 6 | 2 | 1.2% | 0.00% | Target label meaning is uncertain |
| D6 | Liver | 583 | 10 | 2 | 2.2% | 0.07% | Class imbalance and a few missing values |
| D7 | Liver cancer | 450 | 26 | 2 | 0.0% | 33.28% | High missingness; possible target leakage |
| D8 | Diabetes | 520 | 16 | 2 | 51.7% | 0.00% | 51.7% duplicate rows |
| D9 | Diabetes | 768 | 8 | 2 | 0.0% | 0.00% | Physiologically implausible zeros treated as missing |
| D10 | Diabetes | 951 | 17 | 2 | 65.5% | 0.38% | 65.5% duplicates; one target value missing |
| D11 | Diabetes (retinal) | 1151 | 19 | 2 | 0.4% | 0.00% | No major issue flagged in the source audit |
| D12 | Kidney | 400 | 24 | 2 | 0.0% | 10.54% | 1,012 missing cells |
| D13 | Kidney | 400 | 13 | 2 | 0.0% | 0.00% | Related cleaned version of D12 |
| D14 | Kidney stones | 90 | 6 | 2 | 0.0% | 0.00% | Small sample (90 rows) |
| D15 | Skin | 10015 | 4 | 7 | 0.0% | 0.14% | Seven imbalanced classes; multiple images per lesion |
| D16 | Skin | 366 | 34 | 6 | 0.0% | 0.06% | Six classes; smallest class has 20 cases |

The audit identifies concerns that affect interpretation. Canonical D3 has 723 duplicate rows among 1,025 records; D8 and D10 also contain many duplicates. D7 has substantial missingness and variables whose availability or timing may reveal the outcome. D9 uses physiologically implausible zeros that the preprocessing configuration treats as missing. D4 includes follow-up time, which may encode information related to the outcome. D15 contains repeated lesion-level observations and severe class imbalance. D5's target meaning should be confirmed before assigning a clinical interpretation to its positive class.

## Best test-set model by dataset and metric

These are the highest observed single-seed test scores from the saved experiment. Ties are not expanded in this compact table; full per-model measurements are in results/metrics/all_results.csv.

| Dataset | Accuracy | Precision | Recall | F1 | AUC | AUPRC |
|---|---|---|---|---|---|---|
| D1 | Extra Trees (0.891) | CatBoost (0.908) | Extra Trees (0.931) | Extra Trees (0.905) | Two-Level Stacking (0.934) | LogitBoost (alt.) (0.940) |
| D10 | Multi-Level Stacking (0.879) | AdaBoost (0.846) | Classical Bagging (0.737) | Multi-Level Stacking (0.778) | Classical Bagging (0.916) | Multi-Level Stacking (0.792) |
| D11 | CatBoost (0.717) | Classical Stacking (0.813) | CatBoost (0.648) | CatBoost (0.709) | Classical Stacking (0.826) | Classical Stacking (0.849) |
| D12 | Extra Trees (1.000) | Extra Trees (1.000) | Classical Bagging (1.000) | Extra Trees (1.000) | Extra Trees (1.000) | Extra Trees (1.000) |
| D13 | Random Forest (1.000) | Random Forest (1.000) | Dagging (1.000) | Random Forest (1.000) | Random Forest (1.000) | Random Forest (1.000) |
| D14 | Dagging (0.722) | Random Subspace (0.750) | Random Forest (0.889) | Random Forest (0.762) | XGBoost (0.840) | AdaBoost (0.878) |
| D15 | XGBoost (0.715) | XGBoost (0.435) | Multi-Level Stacking (0.321) | Multi-Level Stacking (0.330) | Classical Boosting (0.880) | LogitBoost (alt.) (0.369) |
| D16 | Random Forest (0.986) | Random Forest (0.987) | Extra Trees (0.986) | Extra Trees (0.985) | Extra Trees (0.999) | Extra Trees (0.993) |
| D2 | LogitBoost (alt.) (0.852) | LogitBoost (alt.) (0.816) | CatBoost (0.970) | LogitBoost (alt.) (0.873) | CatBoost (0.907) | CatBoost (0.921) |
| D3 | CatBoost (0.820) | AdaBoost (0.812) | Decision Tree (0.879) | CatBoost (0.841) | Random Subspace (0.893) | LogitBoost (alt.) (0.912) |
| D4 | Multi-Level Stacking (0.867) | Multi-Level Stacking (0.923) | Classical Bagging (0.632) | Multi-Level Stacking (0.750) | Random Forest (0.902) | Random Forest (0.821) |
| D5 | Extra Trees (0.768) | Classical Boosting (0.800) | Extra Trees (0.900) | Extra Trees (0.818) | Extra Trees (0.829) | Extra Trees (0.860) |
| D6 | AdaBoost (0.754) | AdaBoost (0.785) | Extra Trees (1.000) | AdaBoost (0.839) | Extra Trees (0.780) | Extra Trees (0.913) |
| D7 | Decision Tree (1.000) | Classical Bagging (1.000) | Decision Tree (1.000) | Decision Tree (1.000) | Classical Bagging (1.000) | Classical Bagging (1.000) |
| D8 | Extra Trees (0.941) | Extra Trees (1.000) | Multi-Level Stacking (0.943) | Multi-Level Stacking (0.957) | Extra Trees (0.973) | Extra Trees (0.989) |
| D9 | XGBoost (0.779) | XGBoost (0.708) | LightGBM (0.648) | XGBoost (0.667) | XGBoost (0.832) | Two-Level Stacking (0.703) |

## Detailed comparison with the paper

The next table compares our mean across all 240 runs with the paper-table mean, then reports the mean absolute error and signed difference in percentage points across the 16 datasets and 15 model variants. The paper publishes whole-percent values, so small differences reflect rounding as well as experiment-protocol differences.

| Metric | Our mean | Paper mean | Mean absolute difference (pp) | Mean signed difference (pp) |
|---|---|---|---|---|
| Accuracy | 81.94% | 88.24% | 8.15 | -6.30 |
| Precision | 79.53% | 87.10% | 12.16 | -7.57 |
| Recall | 77.47% | 86.15% | 16.32 | -8.68 |
| F1 | 77.68% | 86.27% | 13.34 | -8.59 |
| AUC | 87.74% | 84.46% | 7.05 | +3.28 |
| AUPRC | 83.66% | 76.49% | 17.02 | +7.16 |

Mean absolute difference across all six metrics by dataset:

| Dataset | Mean absolute difference across metrics (pp) |
|---|---|
| D1 | 4.94 |
| D10 | 9.42 |
| D11 | 6.19 |
| D12 | 1.58 |
| D13 | 1.69 |
| D14 | 24.77 |
| D15 | 54.26 |
| D16 | 8.83 |
| D2 | 6.08 |
| D3 | 15.62 |
| D4 | 13.77 |
| D5 | 7.01 |
| D6 | 23.86 |
| D7 | 1.85 |
| D8 | 8.32 |
| D9 | 9.26 |

The complete 240-row, six-metric comparison is in results/paper_all_metrics_comparison.csv.

## Duplicate-retention sensitivity run

This separate run uses the updated exhaustive GridSearchCV code, retains duplicate rows, and evaluates all models with seed 42, accuracy selection, and five-fold CV. Coverage: 240 model runs across 16 datasets. It remains a sensitivity analysis rather than an exact reproduction: the paper's split seed, ratios, parameter grids, and full model definitions are unknown, and D15 retains the project's lesion-grouped split.

| Metric | Sensitivity mean | Paper mean | Mean absolute difference (pp) | Mean signed difference (pp) |
|---|---|---|---|---|
| Accuracy | 84.83% | 88.24% | 7.35 | -3.42 |
| Precision | 82.58% | 87.10% | 11.56 | -4.52 |
| Recall | 80.75% | 86.15% | 13.51 | -5.41 |
| F1 | 80.95% | 86.27% | 11.88 | -5.31 |
| AUC | 89.29% | 84.46% | 7.19 | +4.83 |
| AUPRC | 85.81% | 76.49% | 17.87 | +9.32 |

Its detailed rows are in results/article_style/paper_all_metrics_comparison.csv. The original baseline results remain in results/metrics/all_results.csv.

## D15 feature and split probe

To investigate the largest mismatch, one separate Decision Tree experiment retained all six D15 predictors, including lesion_id and image_id, used a row-level stratified 80/20 split, and applied ordinal categorical encoding. This is a documented assumption because the paper does not specify these details. It did not reproduce the published score:

| Metric | Article D15 Decision Tree | D15 probe | Difference |
|---|---|---|---|
| Accuracy | 100.00% | 67.15% | -32.85 pp |
| Precision | 100.00% | 15.64% | -84.36 pp |
| Recall | 100.00% | 22.47% | -77.53 pp |
| F1 | 100.00% | 17.92% | -82.08 pp |
| AUC | 100.00% | 85.67% | -14.33 pp |
| AUPRC | 100.00% | 29.70% | -70.30 pp |

The probe is stored in results/article_closer_probe/metrics/all_results.csv. It does not replace the completed 240-row comparisons.

A second row-level probe used one-hot encoding for lesion_id and ordinal encoding for the other categorical fields. It reached 69.40% accuracy, 18.53% macro F1, 86.19% AUC, and 30.36% AUPRC. This also did not approach the article's reported 100% Decision Tree scores. Its settings and output are in results/article_closer_probe/d15_lesion_ohe_probe.csv.


The largest unresolved gap is D15. The article reports near-100% means across its six metrics for this dataset, while this sensitivity run averages 70.52% accuracy, 25.32% F1, 85.24% AUC, and 34.34% AUPRC. Our D15 preprocessing removes lesion_id and image_id, leaving four predictors; the article's Table 2 lists six attributes. Our grouped lesion split also prevents related lesions from crossing train and test. These differences are material and need the authors' exact feature and split protocol before this result can be matched.

## Comparison with published best-count totals

| Model | Paper total (Table 16) | Our total |
|---|---|---|
| Extra Trees | 36 | 38 |
| Multi-Level Stacking | 50 | 30 |
| CatBoost | 34 | 27 |
| AdaBoost | 32 | 22 |
| Two-Level Stacking | 41 | 21 |
| Random Forest | 36 | 21 |
| Classical Stacking | 48 | 20 |
| XGBoost | 33 | 20 |
| LogitBoost (alt.) | 20 | 19 |
| Classical Boosting | 22 | 18 |
| LightGBM | 31 | 12 |
| Random Subspace | 36 | 10 |
| Dagging | 36 | 9 |
| Decision Tree | 33 | 8 |
| Classical Bagging | 33 | 7 |

The project's per-metric RPI rankings are:

- **Accuracy:** our highest RPI is CatBoost (6.61); paper Table 15 reports Classical Stacking as highest.
- **Precision:** our highest RPI is Random Forest (9.83); paper Table 15 reports Classical Stacking as highest.
- **Recall:** our highest RPI is Multi-Level Stacking (14.25); paper Table 15 reports Classical Stacking as highest.
- **F1:** our highest RPI is Multi-Level Stacking (10.92); paper Table 15 reports Classical Boosting as highest.
- **AUC:** our highest RPI is CatBoost (7.92); paper Table 15 reports Multi-Level Stacking as highest.
- **AUPRC:** our highest RPI is CatBoost (11.76); paper Table 15 reports Multi-Level Stacking as highest.

RPI and best-count calculations are produced from our measured scores across datasets. The reference totals and RPI values are transcribed from the paper's aggregate Tables 15–16, rounded as published. Ties count for every model at the best score. See results/paper_full16_aggregate_comparison.csv for the joined numerical comparison.

## Run coverage

| Dataset | Models run | Expected | Status |
|---|---|---|---|
| D1 | 15 | 15 | Complete |
| D2 | 15 | 15 | Complete |
| D3 | 15 | 15 | Complete |
| D4 | 15 | 15 | Complete |
| D5 | 15 | 15 | Complete |
| D6 | 15 | 15 | Complete |
| D7 | 15 | 15 | Complete |
| D8 | 15 | 15 | Complete |
| D9 | 15 | 15 | Complete |
| D10 | 15 | 15 | Complete |
| D11 | 15 | 15 | Complete |
| D12 | 15 | 15 | Complete |
| D13 | 15 | 15 | Complete |
| D14 | 15 | 15 | Complete |
| D15 | 15 | 15 | Complete |
| D16 | 15 | 15 | Complete |

## Method and reproducibility

- Dataset files and target mappings are stored in data/raw and src/data_understanding.py.
- The test split is stratified and held out from hyperparameter tuning.
- Numeric and categorical columns are imputed and transformed inside a scikit-learn pipeline, so learned preprocessing is refit within cross-validation.
- Five-fold cross-validation is used on the training split. Accuracy is used for model selection to follow the paper's written description.
- Binary metrics use the configured disease-positive label. Multiclass metrics use macro averaging; class imbalance is documented in the dataset audit.
- The experiment runner appends each finished result and skips completed dataset/model/seed combinations when resumed.
- Full result rows, including parameters and timing, are in results/metrics/all_results.csv. Aggregate tables and figures are in results/metrics/analysis and results/figures.

## Limitations

1. The paper's exact train/validation/test partition, seed, preprocessing decisions, parameter grids, and stacking definitions are unavailable; our choices cannot recover its exact experiment.
2. We use one seed for the 16-dataset comparison. One split does not quantify sampling variability. A separate five-seed stability result is available for the 299-row heart-failure dataset, but it is not pooled into this one-seed comparison.
3. Removing duplicates changes the effective sample size for several datasets and may produce results different from the paper, whose duplicate policy is not reported.
4. D7 and D4 include potential temporal or target leakage concerns; high scores on those data should not be interpreted as clinical performance.
5. D15's lesion grouping is respected in the outer split, but the stacking estimator's internal cross-validation is not group-aware. Its predictions therefore need additional caution.
6. Dataset benchmarks are not external clinical validation and do not establish fitness for medical decisions.
7. Some model definitions are explicit approximations: classical boosting is represented by gradient boosting, LogitBoost by a logistic-loss boosting alternative, and stacking variants by documented team-defined estimators.

## Method and code comparison with the paper

| Aspect | Paper states | Our current implementation | What to change for closer matching |
|---|---|---|---|
| Scope | 16 datasets, 15 variants, six metrics | Same scope and metrics | Already aligned at the headline level. |
| Model selection and CV | Five-fold CV, GridSearchCV, choose the model with highest accuracy | Five-fold CV, exhaustive GridSearchCV for declared grids, and accuracy selection | The search method now matches the paper's description. Exact scores still require its undisclosed parameter grids. |
| Data split | Divide data into training, validation, and test sets | Stratified 80/20 train/test split; five-fold CV runs within training data | Match a separate validation split only if its ratios and role are recovered. The article does not give the ratios. |
| Preprocessing | Data cleaning, categorical-feature labelling, normalization | Median/mode imputation, one-hot encoding, StandardScaler inside CV; exact duplicates removed; configured zero values changed to missing | Obtain the paper's encoding, normalization, missing-value, and duplicate rules. Until then, these are documented assumptions. |
| Model definitions | Lists all 15 model names; descriptions are high-level | Classical Boosting and LogitBoost are alternatives; stacking compositions and search grids are team-defined | Get the original model code or full definitions and use the same libraries, parameters, and versions. Mark approximations when exact definitions are unavailable. |
| Targets and metric averaging | Defines six metrics, but does not specify the positive label or multiclass averaging | Configured positive labels for binary data; macro averaging and one-vs-rest AUC/AUPRC for multiclass | Confirm target labels and averaging rules from the authors or their code, especially for D15 and D16. |
| Randomness | No random seed reported | Seed 42 for the all-dataset run | Recover the paper's seed and split indices. Otherwise seed 42 is only a reproducible choice, not the paper's setting. |

The paper explicitly names five-fold tuning, GridSearchCV, accuracy-based model selection, and a training/validation/test split, but omits the split ratios, seed, full search grids, preprocessing details, and complete ensemble compositions. [See Sections 2.1 and 2.4 of the paper](https://link.springer.com/content/pdf/10.1007/s12553-024-00835-w.pdf).

The code now uses exhaustive GridSearchCV for every declared grid. The original 240-row baseline comparison was produced before this change. A separate 240-row sensitivity comparison using the updated search code and retaining duplicates is now complete; it keeps seed 42, the 80/20 outer split, the current preprocessing, and lesion grouping for D15 because the article does not disclose those choices. Recovering the authors' split, grids, encodings, target and metric rules, and model definitions is still necessary for an exact replication. Do not describe approximate LogitBoost or team-defined stacking as identical to the article's algorithms.

**Exact numerical matching cannot be promised from the article alone.** Its missing implementation details can change selected estimators and test predictions. Reproducing exact scores requires the authors' code or the omitted protocol details and identical dataset versions.

## Conclusion

The full workflow now supports comparison across all 16 datasets and produces the six requested metrics, cross-dataset RPI and best-count summaries, dataset-quality outputs, and diagnostic figures. The results can show whether broad patterns such as stacking's frequent wins appear under this documented protocol. They cannot prove that the published scores are reproduced exactly or that a model is clinically reliable. Interpret model rankings alongside duplicate, missingness, class-balance, and leakage findings.

## Reference

Mahajan, P., Uddin, S., Hajati, F., Moni, M. A., & Gide, E. (2024). A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets. *Health and Technology, 14*, 597–613. https://doi.org/10.1007/s12553-024-00835-w
