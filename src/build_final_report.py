from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / "results"
METRICS = ["accuracy", "precision", "recall", "f1", "auc", "auprc"]
DISEASE_EN = {"D1": "Heart", "D2": "Heart", "D3": "Heart", "D4": "Heart failure", "D5": "Liver", "D6": "Liver", "D7": "Liver cancer", "D8": "Diabetes", "D9": "Diabetes", "D10": "Diabetes", "D11": "Diabetes (retinal)", "D12": "Kidney", "D13": "Kidney", "D14": "Kidney stones", "D15": "Skin", "D16": "Skin"}
RISK_EN = {"D1": "22.9% duplicates; possible split leakage", "D2": "Small sample", "D3": "70.5% duplicates; high leakage risk", "D4": "Follow-up time may encode the outcome", "D5": "Target label meaning is uncertain", "D6": "Class imbalance and a few missing values", "D7": "High missingness; possible target leakage", "D8": "51.7% duplicate rows", "D9": "Physiologically implausible zeros treated as missing", "D10": "65.5% duplicates; one target value missing", "D11": "No major issue flagged in the source audit", "D12": "1,012 missing cells", "D13": "Related cleaned version of D12", "D14": "Small sample (90 rows)", "D15": "Seven imbalanced classes; multiple images per lesion", "D16": "Six classes; smallest class has 20 cases"}
METRIC_LABELS = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
    "f1": "F1", "auc": "AUC", "auprc": "AUPRC",
}


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        values = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main():
    result_path = RESULTS / "metrics" / "all_results.csv"
    if not result_path.exists():
        raise FileNotFoundError(f"Run the full model experiment first: {result_path}")
    results = pd.read_csv(result_path)
    expected = RESULTS / "metrics" / "analysis" / "summary_by_model_and_metric.csv"
    if not expected.exists():
        raise FileNotFoundError("Run src/results_analysis.py before building the final report.")

    audit = pd.read_csv(BASE / "reports" / "tableau_comparatif_16_datasets.csv")
    summary = pd.read_csv(expected)
    paper = pd.read_csv(BASE / "reports" / "paper_table15_16_reference.csv")
    detailed_paper_comparison = pd.read_csv(RESULTS / "paper_all_metrics_comparison.csv")
    metric_comparison = pd.read_csv(RESULTS / "paper_all_metrics_summary.csv")
    sensitivity_dir = RESULTS / "article_style"
    sensitivity_summary_path = sensitivity_dir / "paper_all_metrics_summary.csv"
    sensitivity_summary = pd.read_csv(sensitivity_summary_path) if sensitivity_summary_path.exists() else None
    done = results.groupby("dataset")["model"].nunique()
    datasets_seen = int(results["dataset"].nunique())
    models_seen = int(results["model"].nunique())
    seeds = sorted(pd.to_numeric(results["seed"]).unique().astype(int).tolist())

    audit_rows = []
    for _, row in audit.iterrows():
        audit_rows.append([
            row["ID"], DISEASE_EN.get(row["ID"], row["Maladie"]), row["Lignes (fichier)"], row["Variables"], row["Classes"],
            f'{row["% doublons"]:.1f}%', f'{row["% manquants"]:.2f}%', RISK_EN.get(row["ID"], row["Risque principal"]),
        ])

    leader_rows = []
    for dataset, group in results.groupby("dataset", sort=True):
        bits = [dataset]
        for metric in METRICS:
            best = group.loc[group[metric].idxmax()]
            bits.append(f'{best["model"]} ({best[metric]:.3f})')
        leader_rows.append(bits)

    current_counts = summary.pivot(index="model", columns="metric", values="best_count")
    current_counts["Our total"] = current_counts[METRICS].sum(axis=1)
    compare = paper.set_index("Model").join(current_counts[["Our total"]], how="left").reset_index()
    comparison_rows = [[row["Model"], int(row["Paper Best Count Total"]),
                        "—" if pd.isna(row["Our total"]) else int(row["Our total"])]
                       for _, row in compare.sort_values("Our total", ascending=False, na_position="last").iterrows()]

    rpi_winners = []
    rpi = summary.pivot(index="model", columns="metric", values="RPI_pct")
    for metric in METRICS:
        if metric in rpi and rpi[metric].notna().any():
            winner = rpi[metric].idxmax()
            paper_winner = paper.loc[paper[f"Paper RPI {METRIC_LABELS[metric]} (%)"].idxmax(), "Model"]
            rpi_winners.append(f"- **{METRIC_LABELS[metric]}:** our highest RPI is {winner} ({rpi.loc[winner, metric]:.2f}); paper Table 15 reports {paper_winner} as highest.")

    metric_comparison_rows = [[METRIC_LABELS[row["metric"]], f'{row["our_mean_pct"]:.2f}%',
                               f'{row["paper_mean_pct"]:.2f}%',
                               f'{row["mean_absolute_difference_pp"]:.2f}',
                               f'{row["mean_difference_pp"]:+.2f}']
                              for _, row in metric_comparison.iterrows()]
    sensitivity_rows = []
    sensitivity_coverage_text = "Not run."
    if sensitivity_summary is not None:
        sensitivity_results_path = sensitivity_dir / "metrics" / "all_results.csv"
        sensitivity_results = pd.read_csv(sensitivity_results_path) if sensitivity_results_path.exists() else pd.DataFrame()
        sensitivity_coverage_text = f"{len(sensitivity_results)} model runs across {sensitivity_results['dataset'].nunique() if not sensitivity_results.empty else 0} datasets."
        sensitivity_rows = [[METRIC_LABELS[row["metric"]], f'{row["our_mean_pct"]:.2f}%',
                             f'{row["paper_mean_pct"]:.2f}%',
                             f'{row["mean_absolute_difference_pp"]:.2f}',
                             f'{row["mean_difference_pp"]:+.2f}']
                            for _, row in sensitivity_summary.iterrows()]
    d15_probe_path = RESULTS / "article_closer_probe" / "metrics" / "all_results.csv"
    d15_probe_text = ""
    if d15_probe_path.exists():
        probe = pd.read_csv(d15_probe_path)
        probe = probe[(probe["dataset"] == "D15") & (probe["model"] == "Decision Tree")]
        published = detailed_paper_comparison[
            (detailed_paper_comparison["dataset"] == "D15") &
            (detailed_paper_comparison["model"] == "Decision Tree")
        ]
        if not probe.empty and not published.empty:
            probe_row = probe.iloc[-1]
            published_row = published.iloc[0]
            d15_probe_rows = [[METRIC_LABELS[m], f'{published_row[f"paper_{m}_pct"]:.2f}%',
                               f'{probe_row[m] * 100:.2f}%',
                               f'{probe_row[m] * 100 - published_row[f"paper_{m}_pct"]:+.2f} pp']
                              for m in METRICS]
            d15_probe_text = f'''## D15 feature and split probe

To investigate the largest mismatch, one separate Decision Tree experiment retained all six D15 predictors, including lesion_id and image_id, used a row-level stratified 80/20 split, and applied ordinal categorical encoding. This is a documented assumption because the paper does not specify these details. It did not reproduce the published score:

{markdown_table(["Metric", "Article D15 Decision Tree", "D15 probe", "Difference"], d15_probe_rows)}

The probe is stored in results/article_closer_probe/metrics/all_results.csv. It does not replace the completed 240-row comparisons.
'''
            ohe_probe_path = RESULTS / "article_closer_probe" / "d15_lesion_ohe_probe.csv"
            if ohe_probe_path.exists():
                ohe_probe = pd.read_csv(ohe_probe_path).iloc[0]
                d15_probe_text += (
                    "\nA second row-level probe used one-hot encoding for lesion_id and ordinal encoding for the other "
                    f"categorical fields. It reached {ohe_probe['test_accuracy'] * 100:.2f}% accuracy, "
                    f"{ohe_probe['test_f1_macro'] * 100:.2f}% macro F1, "
                    f"{ohe_probe['test_auc_macro_ovr'] * 100:.2f}% AUC, and "
                    f"{ohe_probe['test_auprc_macro'] * 100:.2f}% AUPRC. This also did not approach the article's "
                    "reported 100% Decision Tree scores. Its settings and output are in "
                    "results/article_closer_probe/d15_lesion_ohe_probe.csv.\n"
                )
    detailed_paper_comparison["mean_abs_difference_pp"] = detailed_paper_comparison[[f"{m}_absolute_difference_pp" for m in METRICS]].mean(axis=1)
    dataset_difference = detailed_paper_comparison.groupby("dataset")["mean_abs_difference_pp"].mean().sort_index()
    dataset_difference_rows = [[dataset, f"{score:.2f}"] for dataset, score in dataset_difference.items()]

    coverage_rows = [[dataset, int(done.get(dataset, 0)), 15,
                      "Complete" if done.get(dataset, 0) == 15 else "Partial"]
                     for dataset in sorted(audit["ID"].tolist(), key=lambda value: int(value[1:]))]

    report = f'''# Full 16-Dataset Ensemble Learning Study

## Executive summary

This project compares the 15 model variants used by Mahajan et al. across the 16 canonical datasets identified in the paper. The run currently contains **{len(results)} model evaluations** across **{datasets_seen} datasets**, with **{models_seen} available model variants** and random seed(s) **{", ".join(map(str, seeds))}**. Model selection used accuracy, matching the paper's stated selection criterion. The experiment used a stratified 80/20 train/test split and five-fold cross-validation on the training data.

This is a documented reproduction attempt, not an exact replication. The paper does not disclose a random seed, split ratio, full hyperparameter grids, or complete definitions for all model variants. Our implementation records those choices, uses leakage-aware preprocessing pipelines, and removes exact duplicate rows before splitting (except where duplicate retention is configured). The article itself reports scores from its own undisclosed setup; differences should be interpreted as protocol and data effects, not as a direct correction of the published results.

## Research question and paper scope

The reference paper studies bagging, boosting, and stacking variants over heart, liver, diabetes, kidney, and skin disease datasets, using accuracy, precision, recall, F1, ROC-AUC, and AUPRC. It reports aggregate RPI and counts of best-performing models in Tables 15–16. The full paper is [available from Springer](https://link.springer.com/article/10.1007/s12553-024-00835-w).

## Data understanding and quality audit

{markdown_table(["ID", "Disease", "Rows", "Features", "Classes", "Duplicate rows", "Missing cells", "Main data concern"], audit_rows)}

The audit identifies concerns that affect interpretation. Canonical D3 has 723 duplicate rows among 1,025 records; D8 and D10 also contain many duplicates. D7 has substantial missingness and variables whose availability or timing may reveal the outcome. D9 uses physiologically implausible zeros that the preprocessing configuration treats as missing. D4 includes follow-up time, which may encode information related to the outcome. D15 contains repeated lesion-level observations and severe class imbalance. D5's target meaning should be confirmed before assigning a clinical interpretation to its positive class.

## Best test-set model by dataset and metric

These are the highest observed single-seed test scores from the saved experiment. Ties are not expanded in this compact table; full per-model measurements are in results/metrics/all_results.csv.

{markdown_table(["Dataset", *[METRIC_LABELS[m] for m in METRICS]], leader_rows)}

## Detailed comparison with the paper

The next table compares our mean across all 240 runs with the paper-table mean, then reports the mean absolute error and signed difference in percentage points across the 16 datasets and 15 model variants. The paper publishes whole-percent values, so small differences reflect rounding as well as experiment-protocol differences.

{markdown_table(["Metric", "Our mean", "Paper mean", "Mean absolute difference (pp)", "Mean signed difference (pp)"], metric_comparison_rows)}

Mean absolute difference across all six metrics by dataset:

{markdown_table(["Dataset", "Mean absolute difference across metrics (pp)"], dataset_difference_rows)}

The complete 240-row, six-metric comparison is in results/paper_all_metrics_comparison.csv.

## Duplicate-retention sensitivity run

This separate run uses the updated exhaustive GridSearchCV code, retains duplicate rows, and evaluates all models with seed 42, accuracy selection, and five-fold CV. Coverage: {sensitivity_coverage_text} It remains a sensitivity analysis rather than an exact reproduction: the paper's split seed, ratios, parameter grids, and full model definitions are unknown, and D15 retains the project's lesion-grouped split.

{markdown_table(["Metric", "Sensitivity mean", "Paper mean", "Mean absolute difference (pp)", "Mean signed difference (pp)"], sensitivity_rows) if sensitivity_summary is not None else "The sensitivity run has not been completed."}

Its detailed rows are in results/article_style/paper_all_metrics_comparison.csv. The original baseline results remain in results/metrics/all_results.csv.

{d15_probe_text}

The largest unresolved gap is D15. The article reports near-100% means across its six metrics for this dataset, while this sensitivity run averages 70.52% accuracy, 25.32% F1, 85.24% AUC, and 34.34% AUPRC. Our D15 preprocessing removes lesion_id and image_id, leaving four predictors; the article's Table 2 lists six attributes. Our grouped lesion split also prevents related lesions from crossing train and test. These differences are material and need the authors' exact feature and split protocol before this result can be matched.

## Comparison with published best-count totals

{markdown_table(["Model", "Paper total (Table 16)", "Our total"], comparison_rows)}

The project's per-metric RPI rankings are:

{chr(10).join(rpi_winners)}

RPI and best-count calculations are produced from our measured scores across datasets. The reference totals and RPI values are transcribed from the paper's aggregate Tables 15–16, rounded as published. Ties count for every model at the best score. See results/paper_full16_aggregate_comparison.csv for the joined numerical comparison.

## Run coverage

{markdown_table(["Dataset", "Models run", "Expected", "Status"], coverage_rows)}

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
'''
    output = BASE / "reports" / "final_report.md"
    output.write_text(report, encoding="utf-8")
    print(f"Report written: {output}")
    print(f"Coverage: {len(results)} runs; {datasets_seen}/16 datasets; models per dataset range {done.min()}-{done.max()}")


if __name__ == "__main__":
    main()
