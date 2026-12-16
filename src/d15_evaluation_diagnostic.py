"""D15 evaluation-protocol diagnostic; never merges into the main score tables.

Compares a decision tree evaluated on its training rows with held-out row and
lesion-group splits. The resubstitution row is intentionally included to show
how evaluating on training data can create a perfect score from image IDs.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, label_binarize
from sklearn.tree import DecisionTreeClassifier


BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE / "data" / "raw" / "D15.csv"
OUTPUT = BASE / "results" / "article_closer_probe" / "d15_evaluation_protocol_diagnostic.csv"


def evaluate(name, X_train, y_train, X_eval, y_eval, categories, numeric):
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), categories),
    ])
    model = Pipeline([("prep", prep), ("tree", DecisionTreeClassifier(random_state=42))])
    model.fit(X_train, y_train)
    pred = model.predict(X_eval)
    proba = model.predict_proba(X_eval)
    y_bin = label_binarize(y_eval, classes=np.arange(proba.shape[1]))
    return {
        "protocol": name,
        "n_train": len(y_train),
        "n_evaluated": len(y_eval),
        "accuracy": accuracy_score(y_eval, pred),
        "precision_macro": precision_score(y_eval, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_eval, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_eval, pred, average="macro", zero_division=0),
        "auc_macro_ovr": roc_auc_score(y_eval, proba, multi_class="ovr", average="macro"),
        "auprc_macro": average_precision_score(y_bin, proba, average="macro"),
        "features": "all six predictors, including lesion_id and image_id",
        "encoding": "ordinal categories; median imputation for age",
        "selection": "untuned, unrestricted DecisionTree; diagnostic only",
    }


def main():
    df = pd.read_csv(SOURCE)
    X = df.drop(columns="dx")
    y = LabelEncoder().fit_transform(df["dx"])
    groups = df["lesion_id"].to_numpy()
    categories = X.select_dtypes(exclude="number").columns.tolist()
    numeric = X.select_dtypes(include="number").columns.tolist()

    Xr, Xh, yr, yh = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    group_split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(group_split.split(X, y, groups))
    rows = [
        evaluate("training rows scored on themselves (resubstitution)", X, y, X, y, categories, numeric),
        evaluate("stratified random-row 80/20 holdout", Xr, yr, Xh, yh, categories, numeric),
        evaluate("stratified lesion-group 80/20 holdout", X.iloc[train_idx], y[train_idx],
                 X.iloc[test_idx], y[test_idx], categories, numeric),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT, index=False, float_format="%.6f")
    print(pd.DataFrame(rows)[["protocol", "n_train", "n_evaluated", "accuracy", "f1_macro",
                              "auc_macro_ovr", "auprc_macro"]].to_string(index=False))
    print(f"Saved separate diagnostic: {OUTPUT}")


if __name__ == "__main__":
    main()
