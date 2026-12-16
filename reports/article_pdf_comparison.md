# Project vs. Article Results

This comparison uses the completed **240-row** run in `results/article_style` (16 datasets by 15 models). Published values were matched from the article PDF at [`C:/Users/azizm/Downloads/s12553-024-00835-w (1).pdf`](<C:/Users/azizm/Downloads/s12553-024-00835-w (1).pdf>). Differences are project minus article, in percentage points (pp). Mean absolute difference averages the absolute model-by-dataset gaps for that metric.

## Overall comparison by metric

| Metric | Article mean | Project mean | Signed difference | Mean absolute difference |
|---|---:|---:|---:|---:|
| Accuracy | 88.24% | 84.83% | -3.42 pp | 7.35 pp |
| Precision | 87.10% | 82.58% | -4.52 pp | 11.56 pp |
| Recall | 86.15% | 80.75% | -5.41 pp | 13.51 pp |
| F1 | 86.27% | 80.95% | -5.31 pp | 11.88 pp |
| AUC | 84.46% | 89.29% | +4.83 pp | 7.19 pp |
| AUPRC | 76.49% | 85.81% | +9.32 pp | 17.87 pp |

## Comparison by dataset

Each value is that dataset's mean absolute difference across all six metrics and 15 models.

| Dataset | Mean absolute difference |
|---|---:|
| D1 | 4.17 pp |
| D2 | 6.01 pp |
| D3 | 4.01 pp |
| D4 | 13.77 pp |
| D5 | 7.01 pp |
| D6 | 21.39 pp |
| D7 | 1.85 pp |
| D8 | 6.96 pp |
| D9 | 9.22 pp |
| D10 | 13.39 pp |
| D11 | 5.87 pp |
| D12 | 1.58 pp |
| D13 | 1.69 pp |
| D14 | 24.77 pp |
| D15 | 54.42 pp |
| D16 | 8.83 pp |

## Complete model-by-dataset table

The CSV contains all **240 dataset/model rows**, with article and project values and signed/absolute differences for all six metrics:

[Open the full comparison CSV](../results/article_style/paper_all_metrics_comparison.csv)

For one row per individual metric result (16 datasets by 15 models by 6 metrics = 1,440 rows), use the [long-form comparison CSV](../results/article_style/paper_comparison_each_result_long.csv). Each row shows the article score, project score, signed difference, and absolute difference.

The run uses exhaustive GridSearchCV, five-fold CV, accuracy-based selection, and retains duplicate rows. It is still not an exact reproduction: the paper omits the exact split, seed, grids, and complete model definitions. D15 is the largest gap: the main run averages 70.52% accuracy and 25.32% F1 there, while the article reports near-100% values. Additional row-level D15 probes with all six predictors reached 67.15% accuracy using ordinal encoding and 69.40% using one-hot lesion_id; neither resolved the mismatch.

## D15 evaluation-protocol diagnostic

To check whether evaluation on training rows could explain the D15 scores, a separate unrestricted Decision Tree diagnostic used all six predictors, including `lesion_id` and `image_id`. Scoring the same rows used to fit the tree gives 100% on all six metrics; evaluating on held-out rows does not:

| Evaluation protocol | Accuracy | Macro precision | Macro recall | Macro F1 | Macro AUC | Macro AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| Training rows scored on themselves | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Stratified random-row 80/20 holdout | 63.26% | 35.61% | 45.78% | 38.46% | 69.41% | 24.48% |
| Stratified lesion-group 80/20 holdout | 51.35% | 23.56% | 26.15% | 23.22% | 58.25% | 17.72% |

This shows that training-set evaluation can produce the article's perfect D15 Decision Tree row, but it does **not** establish that the authors used that protocol. The article says the data are divided into training, validation, and test sets, without stating the exact split or giving code. So this diagnostic is evidence of how a perfect score can arise, not a valid held-out reproduction. It is saved separately at [`d15_evaluation_protocol_diagnostic.csv`](../results/article_closer_probe/d15_evaluation_protocol_diagnostic.csv), and does not alter either comparison table.

## D15 row-split reproduction probe

I also reran the first 12 non-stacking models with a stratified row-level 80/20 split, keeping the normal feature exclusions, duplicate setting, and accuracy-based five-fold tuning. This is closer to a conventional random split if multiple images from one lesion can land on both sides. It modestly raises the scores, but does not explain the paper's near-perfect D15 results. The three stacking models were not completed in this probe, so these means cover 12 models only.

| Metric | PDF mean (same 12 models) | Existing lesion-group split | Row-level split | Row split minus PDF |
|---|---:|---:|---:|---:|
| Accuracy | 99.83% | 70.68% | 71.96% | −27.87 pp |
| Precision | 99.50% | 32.55% | 43.96% | −55.54 pp |
| Recall | 99.50% | 24.78% | 32.91% | −66.59 pp |
| F1 | 99.50% | 25.63% | 35.64% | −63.86 pp |
| AUC | 99.75% | 85.24% | 88.70% | −11.05 pp |
| AUPRC | 99.92% | 34.16% | 41.32% | −58.60 pp |

Per-model values are in [`d15_row_split_comparison.csv`](../results/article_closer_probe/d15_row_split_comparison.csv); the summary is in [`d15_row_split_summary.csv`](../results/article_closer_probe/d15_row_split_summary.csv). Neither probe modifies the original 240-row comparison.
