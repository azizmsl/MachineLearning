from pathlib import Path
import os
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / os.environ.get("RESULTS_DIR", "results")
MODELS = [
    "Classical Bagging", "Decision Tree", "Dagging", "Random Forest", "Extra Trees",
    "Random Subspace", "Classical Boosting", "AdaBoost", "CatBoost", "XGBoost",
    "LightGBM", "LogitBoost (alt.)", "Classical Stacking", "Two-Level Stacking",
    "Multi-Level Stacking",
]
DATASETS = [f"D{i}" for i in range(1, 17)]
TABLES = {
"accuracy": """
92 92 92 92 92 92 79 88 94 95 96 92 94 95 95
87 87 87 87 87 87 77 85 84 85 85 86 89 74 84
98 98 98 98 98 99 66 91 99 99 99 94 99 100 99
68 68 70 70 70 77 70 75 73 73 77 70 99 91 75
70 70 68 68 68 75 65 70 81 78 77 71 82 66 81
70 70 72 72 72 76 70 80 74 72 70 77 76 71 72
100 100 100 100 100 100 100 100 100 100 100 100 100 100 100
96 96 96 96 96 94 87 93 99 97 98 97 98 97 99
73 73 76 76 76 73 74 77 75 72 72 78 71 80 72
85 85 85 85 85 85 80 85 85 85 85 85 97 85 85
69 69 72 72 72 71 66 68 69 72 69 70 72 67 72
100 100 100 100 100 100 100 100 100 100 100 100 100 100 100
100 100 100 100 100 100 98 99 99 99 99 99 100 98 100
100 100 100 100 100 100 72 100 100 95 100 100 96 100 100
100 100 100 100 100 100 100 100 100 100 100 98 100 100 100
96 96 96 96 96 96 96 96 96 96 96 96 96 96 97
""",
"precision": """
92 92 92 92 92 92 73 88 94 95 95 92 94 95 95
87 87 87 87 87 87 70 85 85 84 85 86 90 74 84
98 98 98 98 98 98 60 91 99 99 99 99 99 100 99
67 67 68 68 68 77 66 80 76 73 77 70 99 91 78
80 80 75 75 75 76 66 69 81 78 77 71 82 67 81
35 35 42 42 42 57 73 84 73 72 70 82 82 67 68
100 100 100 100 100 100 100 100 100 100 100 100 100 100 100
99 99 99 99 99 96 92 93 99 97 98 97 98 97 99
62 62 65 65 65 64 63 76 75 73 73 78 72 80 72
82 82 82 82 82 80 69 82 82 82 82 82 97 82 81
74 74 77 77 77 78 78 67 70 73 70 70 72 67 73
100 100 100 100 100 100 100 100 100 100 100 100 100 100 100
100 100 100 100 100 100 96 99 99 99 99 99 100 98 100
100 100 100 100 100 100 60 100 100 100 100 100 96 100 100
100 100 100 100 100 100 96 100 100 100 100 98 100 100 100
92 92 92 92 92 92 92 92 92 92 92 92 92 92 92
""",
"recall": """
93 93 95 95 95 94 97 88 94 95 95 92 94 95 95
87 87 87 87 87 87 97 86 89 90 85 85 89 74 84
97 97 97 97 97 100 98 91 99 99 99 99 99 100 99
48 48 52 52 52 44 86 75 73 73 77 70 99 90 75
67 67 71 71 71 86 56 70 81 78 77 71 82 66 81
20 20 27 27 27 27 64 79 74 72 70 77 76 71 72
100 100 100 100 100 100 87 100 100 100 100 100 100 100 100
96 96 96 96 96 96 67 93 99 97 98 97 98 97 99
67 67 69 69 69 56 79 77 75 72 72 78 71 80 72
85 85 85 85 85 83 52 85 85 85 85 85 97 85 84
67 67 69 69 69 64 62 68 69 72 69 70 72 67 72
100 100 100 100 100 100 100 100 100 100 100 100 100 100 100
100 100 100 100 100 100 50 99 99 99 99 99 100 98 100
100 100 100 100 100 100 54 100 100 100 100 100 96 100 100
100 100 100 100 100 100 96 100 100 100 100 98 100 100 100
96 96 96 96 96 96 96 96 96 96 96 96 96 96 97
""",
"f1": """
92 92 93 93 93 93 83 88 94 95 95 92 94 95 95
87 87 87 87 87 87 82 86 89 90 85 85 89 89 84
98 98 98 98 98 99 74 91 99 99 99 99 99 100 99
56 56 51 51 51 62 75 73 71 73 76 70 99 94 73
73 73 73 73 73 81 61 68 81 78 77 71 81 65 81
25 25 33 33 33 36 69 74 73 72 70 69 67 65 69
100 100 100 100 100 100 100 100 100 100 100 100 100 100 100
97 97 97 97 97 96 90 93 99 97 98 97 98 97 99
64 64 67 67 67 60 65 77 75 72 72 77 72 80 72
82 79 79 79 79 76 74 82 82 82 82 82 97 82 82
70 70 73 73 73 71 63 67 69 72 69 70 72 67 72
100 100 100 100 100 100 100 100 100 100 100 100 100 100 100
100 100 100 100 100 100 98 99 99 99 99 99 100 98 100
100 100 100 100 100 100 54 100 100 100 100 100 96 100 100
100 100 100 100 100 100 96 100 100 100 100 98 100 100 100
94 94 94 94 94 94 94 94 94 94 94 94 94 94 94
""",
"auc": """
91 91 92 92 92 92 76 87 94 94 95 91 85 95 95
88 85 88 88 88 88 84 85 85 84 85 85 88 83 88
98 97 99 99 99 99 78 91 98 98 98 94 82 98 100
77 68 65 65 65 70 68 70 69 71 79 67 88 84 81
68 73 69 69 69 72 65 66 80 82 76 70 73 69 80
62 64 60 60 60 63 56 68 65 63 58 60 56 55 66
96 96 99 99 99 99 99 99 99 99 99 99 94 99 99
83 84 85 85 85 85 80 89 95 90 92 92 94 94 95
72 72 74 74 74 69 72 74 73 71 80 73 74 81 75
83 84 85 85 85 85 80 85 87 85 86 85 94 84 86
72 72 72 72 72 77 77 67 70 69 72 77 75 74 73
98 98 98 98 98 94 98 98 98 98 98 97 98 98 98
100 100 100 100 100 100 96 99 99 99 99 99 100 97 100
62 70 67 67 67 67 71 75 79 62 62 71 62 79 78
100 100 100 100 100 100 100 100 100 100 100 97 100 100 100
89 89 89 89 89 89 89 89 89 89 89 89 89 89 89
""",
"auprc": """
89 89 90 90 90 89 73 84 91 93 93 88 82 93 93
84 82 85 85 85 85 81 82 82 80 82 83 85 82 82
98 97 98 98 98 98 76 89 98 98 98 91 79 99 98
66 58 54 54 54 65 62 64 60 59 64 55 61 64 76
71 76 72 72 72 74 67 70 80 81 77 73 72 70 82
35 35 33 33 33 36 35 50 38 43 43 43 31 34 50
94 94 94 94 94 94 87 94 94 94 94 94 94 94 92
86 86 86 86 86 71 65 86 86 69 86 86 78 73 86
55 53 56 56 56 51 54 57 54 52 53 58 65 59 62
75 66 63 63 63 68 66 68 67 69 77 65 86 82 79
71 70 70 70 70 72 72 66 69 72 68 68 69 71 70
98 98 98 98 98 98 98 98 98 98 98 98 98 98 98
100 100 100 100 100 100 94 99 100 99 99 99 100 98 100
40 49 43 43 43 43 49 52 58 42 42 49 41 56 68
100 100 100 100 100 100 100 100 100 100 100 99 100 100 100
68 73 69 69 69 72 65 66 69 66 65 65 73 73 76
""",
}


def build_reference():
    rows = []
    for metric, raw in TABLES.items():
        matrix = [[int(value) for value in line.split()] for line in raw.strip().splitlines()]
        if len(matrix) != 16 or any(len(line) != 15 for line in matrix):
            raise ValueError(f"Bad {metric} paper table dimensions: {[len(x) for x in matrix]}")
        for dataset, values in zip(DATASETS, matrix):
            for model, value in zip(MODELS, values):
                row = next((x for x in rows if x["dataset"] == dataset and x["model"] == model), None)
                if row is None:
                    row = {"dataset": dataset, "model": model}
                    rows.append(row)
                row[f"paper_{metric}_pct"] = value
    return pd.DataFrame(rows).sort_values(["dataset", "model"])


def main():
    results_path = RESULTS / "metrics" / "all_results.csv"
    if not results_path.exists():
        raise FileNotFoundError(results_path)
    ours = pd.read_csv(results_path)
    if ours["dataset"].nunique() != 16 or ours["model"].nunique() != 15:
        raise ValueError("Expected run results for all 16 datasets and all 15 models.")
    reference = build_reference()
    metric_names = list(TABLES)
    output = ours.merge(reference, on=["dataset", "model"], how="left", validate="one_to_one")
    output["comparison_note"] = "Same named model family; paper protocol details are incomplete."
    output.loc[output["model"] == "Classical Boosting", "comparison_note"] = "Approximation: implemented with GradientBoostingClassifier; paper implementation is not specified."
    output.loc[output["model"] == "LogitBoost (alt.)", "comparison_note"] = "Approximation: logistic-loss gradient boosting; not the original LogitBoost algorithm."
    output.loc[output["model"].isin(["Classical Stacking", "Two-Level Stacking", "Multi-Level Stacking"]), "comparison_note"] = "Team-defined stacking composition because the paper does not give complete estimator definitions."
    for metric in metric_names:
        output[f"our_{metric}_pct"] = output[metric] * 100
        output[f"{metric}_difference_pp"] = output[f"our_{metric}_pct"] - output[f"paper_{metric}_pct"]
        output[f"{metric}_absolute_difference_pp"] = output[f"{metric}_difference_pp"].abs()
    detail_path = RESULTS / "paper_all_metrics_comparison.csv"
    output.to_csv(detail_path, index=False)

    long_rows = []
    for _, row in output.iterrows():
        for metric in metric_names:
            long_rows.append({
                "dataset": row["dataset"],
                "model": row["model"],
                "metric": metric,
                "article_pct": row[f"paper_{metric}_pct"],
                "project_pct": row[f"our_{metric}_pct"],
                "difference_pp": row[f"{metric}_difference_pp"],
                "absolute_difference_pp": row[f"{metric}_absolute_difference_pp"],
            })
    long_detail_path = RESULTS / "paper_comparison_each_result_long.csv"
    pd.DataFrame(long_rows).to_csv(long_detail_path, index=False, float_format="%.4f")

    summary_rows = []
    for metric in metric_names:
        delta = output[f"{metric}_difference_pp"]
        summary_rows.append({
            "metric": metric,
            "our_mean_pct": output[f"our_{metric}_pct"].mean(),
            "paper_mean_pct": output[f"paper_{metric}_pct"].mean(),
            "mean_difference_pp": delta.mean(),
            "mean_absolute_difference_pp": output[f"{metric}_absolute_difference_pp"].mean(),
            "median_absolute_difference_pp": output[f"{metric}_absolute_difference_pp"].median(),
        })
    pd.DataFrame(summary_rows).to_csv(RESULTS / "paper_all_metrics_summary.csv", index=False)

    dataset_rows = []
    for dataset, group in output.groupby("dataset", sort=True):
        row = {"dataset": dataset}
        for metric in metric_names:
            row[f"{metric}_mean_absolute_difference_pp"] = group[f"{metric}_absolute_difference_pp"].mean()
        dataset_rows.append(row)
    pd.DataFrame(dataset_rows).to_csv(RESULTS / "paper_all_metrics_by_dataset.csv", index=False)
    reference.to_csv(BASE / "reports" / "paper_all_metrics_reference.csv", index=False)
    print(f"Wrote 240 matched comparisons: {detail_path}")
    print(f"Wrote {len(long_rows)} metric-level comparisons: {long_detail_path}")
    print(pd.DataFrame(summary_rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()


