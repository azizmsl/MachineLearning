"""
data_understanding.py
---------------------
Profilage reproductible des 16 datasets du projet Ensemble Learning.

Utilisation :
    1) Télécharger chaque dataset dans data/raw/ (nom de fichier = cfg["file"]).
    2) Ouvrir le fichier réel, vérifier le nom EXACT de la colonne cible,
       puis renseigner cfg["target"] (ne jamais deviner).
    3) python src/data_understanding.py D4        # un dataset
       python src/data_understanding.py all       # tous les datasets prêts

Sorties :
    results/figures/<ID>_*.png   -> graphiques
    results/metrics/<ID>_*.csv   -> tableaux (manquants, stats, classes)
    results/metrics/summary_all_datasets.csv -> tableau comparatif des 16 datasets
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Batch profiling saves figures; it does not require a desktop GUI.
import matplotlib.pyplot as plt
import seaborn as sns

RAW = Path("data/raw")
FIG = Path("results/figures")
MET = Path("results/metrics")
FIG.mkdir(parents=True, exist_ok=True)
MET.mkdir(parents=True, exist_ok=True)

# Marqueurs de valeurs manquantes fréquents (ex. CKD utilise '?' et '\t?')
NA_TOKENS = ["?", "\t?", "NA", "N/A", "na", "", " ", "nan", "None"]

# ----------------------------------------------------------------------
# REGISTRE : chiffres = ceux de l'article (Table 2) à CONFRONTER aux fichiers.
# "file" et "target" sont à compléter par l'équipe après inspection.
# ----------------------------------------------------------------------
DATASETS = {
    # target / positive / id_cols : vérifiés sur les fichiers réels de l'équipe.
    # positive = valeur de la classe MALADE pour les problèmes binaires (utilisée pour Precision/Recall/F1).
    "D1":  dict(name="Heart Disease Dataset (Comprehensive)", file="D1.csv", target="target", positive=1, zero_as_nan=["cholesterol", "resting bp s"], paper_n=1190, paper_attr=11),
    "D2":  dict(name="Health care: Heart attack possibility", file="D2.csv", target="target", positive=1, paper_n=303,  paper_attr=13),
    "D3":  dict(name="Heart Disease Dataset",                 file="D3.csv", target="target", positive=1, paper_n=1025, paper_attr=13),
    "D4":  dict(name="Heart Failure Prediction",              file="D4.csv", target="DEATH_EVENT", positive=1, paper_n=299,  paper_attr=12),
    "D5":  dict(name="Liver Disorders",                       file="D5.csv", target="selector", paper_n=345,  paper_attr=7),   # classe malade à confirmer
    "D6":  dict(name="Indian liver patient dataset",          file="D6.csv", target="Selector", positive=1, paper_n=583,  paper_attr=10),  # 1 = patient du foie (416)
    "D7":  dict(name="COVID-19 Effect on Liver Cancer",       file="D7.csv", target="Cancer", positive="Y", paper_n=450,  paper_attr=25),
    "D8":  dict(name="Early-stage diabetes risk prediction",  file="D8.csv", target="class", positive="Positive", paper_n=520,  paper_attr=16),
    "D9":  dict(name="Diabetes prediction with KNN",          file="D9.csv", target="Outcome", positive=1, zero_as_nan=["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"], paper_n=768,  paper_attr=7),
    "D10": dict(name="Diabetes Dataset 2019",                 file="D10.csv", target="Diabetic", positive="yes", paper_n=952, paper_attr=17),
    "D11": dict(name="Diabetic Retinopathy Debrecen",         file="D11.csv", target="Class", positive=1, paper_n=1151, paper_attr=18),
    "D12": dict(name="Chronic Kidney Dataset",                file="D12.csv", target="classification", positive="ckd", id_cols=["id"], paper_n=400, paper_attr=25),
    "D13": dict(name="Chronic Kidney Disease",                file="D13.csv", target="Class", positive=1, paper_n=400, paper_attr=13),
    "D14": dict(name="Kidney Stone Dataset",                  file="D14.csv", target="target", positive=1, id_cols=["Unnamed: 0"], paper_n=90,  paper_attr=7),
    "D15": dict(name="Skin Cancer MNIST: HAM10000",           file="D15.csv", target="dx", id_cols=["lesion_id", "image_id"], group="lesion_id", keep_duplicates=True, paper_n=10015, paper_attr=6),
    "D16": dict(name="Skin Cancer (Dermatology, UCI)",        file="D16.csv", target="class", paper_n=366, paper_attr=35),
}


# ----------------------------------------------------------------------
# 1. Chargement
# ----------------------------------------------------------------------
def load_dataset(cfg: dict) -> pd.DataFrame:
    path = RAW / cfg["file"]
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : télécharger le dataset d'abord.")
    if path.suffix in (".xls", ".xlsx"):
        return pd.read_excel(path, na_values=NA_TOKENS)
    df = None
    for enc in ("utf-8-sig", "cp1252"):          # utf-8-sig retire le BOM ; cp1252 = encodage Windows
        try:
            # sep=None + engine python : détecte ; , ou tabulation automatiquement
            df = pd.read_csv(path, sep=None, engine="python", na_values=NA_TOKENS,
                             skipinitialspace=True, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise ValueError(f"{path} : encodage illisible.")
    df.columns = [str(c).strip() for c in df.columns]
    # espaces/tabulations parasites dans le texte (ex. 'ckd\t', ' no')
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    return df


def split_columns(df: pd.DataFrame, target: str, max_cat_unique: int = 10):
    """Sépare variables numériques continues / catégorielles-binaires (hors cible)."""
    feats = [c for c in df.columns if c != target]
    num, cat = [], []
    for c in feats:
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique(dropna=True) > max_cat_unique:
            num.append(c)
        else:
            cat.append(c)
    return num, cat


# ----------------------------------------------------------------------
# 2. Vue d'ensemble
# ----------------------------------------------------------------------
def overview(df: pd.DataFrame, ds_id: str) -> dict:
    print(f"\n===== {ds_id} : dimensions {df.shape} =====")
    print(df.head())
    print("\nTypes :\n", df.dtypes)

    miss = pd.DataFrame({"n_missing": df.isna().sum(),
                         "pct_missing": (df.isna().mean() * 100).round(2)})
    miss.to_csv(MET / f"{ds_id}_missing.csv")

    uniques = df.nunique(dropna=True).rename("n_unique").to_frame()
    uniques["dtype"] = df.dtypes.astype(str)
    uniques.to_csv(MET / f"{ds_id}_unique_values.csv")

    desc = df.describe(include="all").T
    desc.to_csv(MET / f"{ds_id}_describe.csv")

    n_dup = int(df.duplicated().sum())
    print(f"\nDoublons : {n_dup} | Valeurs manquantes totales : {int(df.isna().sum().sum())}")
    return {"n_rows": df.shape[0], "n_cols": df.shape[1],
            "n_missing_cells": int(df.isna().sum().sum()),
            "cols_with_missing": int((df.isna().sum() > 0).sum()),
            "n_duplicates": n_dup}


# ----------------------------------------------------------------------
# 3. Variable cible
# ----------------------------------------------------------------------
def target_analysis(df: pd.DataFrame, target: str, ds_id: str) -> dict:
    n_missing_target = int(df[target].isna().sum())
    if n_missing_target:
        print(f"ATTENTION : {n_missing_target} ligne(s) sans valeur de cible (exclues du comptage des classes).")
    counts = df[target].value_counts(dropna=True)
    props = (counts / counts.sum() * 100).round(2)
    table = pd.DataFrame({"count": counts, "pct": props})
    table.to_csv(MET / f"{ds_id}_target_distribution.csv")
    print("\nCible :\n", table)

    ratio = counts.max() / counts.min()
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax)
    ax.set_title(f"{ds_id} - répartition de '{target}' (ratio majo/mino = {ratio:.2f})")
    ax.set_xlabel("classe"); ax.set_ylabel("effectif")
    fig.tight_layout(); fig.savefig(FIG / f"{ds_id}_target.png", dpi=150); plt.close(fig)
    return {"n_missing_target": n_missing_target, "n_classes": int(counts.shape[0]),
            "imbalance_ratio": round(float(ratio), 2),
            "minority_pct": float(props.min())}


# ----------------------------------------------------------------------
# 4. Graphiques
# ----------------------------------------------------------------------
def plot_numeric(df, num, target, ds_id, max_vars=12):
    num = num[:max_vars]
    if not num:
        return
    n = len(num); ncols = 3; nrows = int(np.ceil(n / ncols))
    # Histogrammes
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
    for ax, c in zip(np.atleast_1d(axes).ravel(), num):
        sns.histplot(df[c].dropna(), kde=True, ax=ax); ax.set_title(c)
    for ax in np.atleast_1d(axes).ravel()[n:]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(FIG / f"{ds_id}_hist.png", dpi=130); plt.close(fig)
    # Boxplots par classe (compare les distributions selon la cible)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
    for ax, c in zip(np.atleast_1d(axes).ravel(), num):
        sns.boxplot(data=df, x=target, y=c, ax=ax); ax.set_title(c)
    for ax in np.atleast_1d(axes).ravel()[n:]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(FIG / f"{ds_id}_box_by_class.png", dpi=130); plt.close(fig)


def plot_categorical(df, cat, target, ds_id, max_vars=12):
    cat = cat[:max_vars]
    if not cat:
        return
    n = len(cat); ncols = 3; nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
    for ax, c in zip(np.atleast_1d(axes).ravel(), cat):
        sns.countplot(data=df, x=c, hue=target, ax=ax); ax.set_title(c)
        ax.tick_params(axis="x", rotation=45)
    for ax in np.atleast_1d(axes).ravel()[n:]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(FIG / f"{ds_id}_cat_by_class.png", dpi=130); plt.close(fig)


def plot_correlation(df, target, ds_id):
    d = df.copy()
    # cible encodée seulement pour la corrélation (ne modifie pas df original)
    d[target] = pd.factorize(d[target])[0]
    corr = d.select_dtypes(include="number").corr()
    if corr.shape[0] < 2:
        return
    size = max(6, 0.5 * corr.shape[0])
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(corr, annot=corr.shape[0] <= 15, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title(f"{ds_id} - matrice de corrélation (Pearson)")
    fig.tight_layout(); fig.savefig(FIG / f"{ds_id}_corr.png", dpi=130); plt.close(fig)


# ----------------------------------------------------------------------
# 5. Pipeline complet pour un dataset
# ----------------------------------------------------------------------
def profile_dataset(ds_id: str) -> dict:
    cfg = DATASETS[ds_id]
    if cfg["target"] is None:
        raise ValueError(f"{ds_id}: renseigner cfg['target'] après inspection du fichier réel.")
    df = load_dataset(cfg)
    if cfg["target"] not in df.columns:
        raise KeyError(f"{ds_id}: colonne cible '{cfg['target']}' absente. Colonnes : {list(df.columns)}")

    row = {"id": ds_id, "name": cfg["name"], "target": cfg["target"],
           "paper_n": cfg["paper_n"], "paper_attr": cfg["paper_attr"]}
    row.update(overview(df, ds_id))
    row["match_paper_n"] = (row["n_rows"] == cfg["paper_n"])
    row["n_features_real"] = df.shape[1] - 1          # hors cible
    row.update(target_analysis(df, cfg["target"], ds_id))

    num, cat = split_columns(df, cfg["target"])
    ids = set(cfg.get("id_cols", []))
    num = [c for c in num if c not in ids]
    cat = [c for c in cat if c not in ids and df[c].nunique() <= 30]   # évite des graphiques illisibles
    row["n_numeric"], row["n_categorical"] = len(num), len(cat)
    plot_numeric(df, num, cfg["target"], ds_id)
    plot_categorical(df, cat, cfg["target"], ds_id)
    plot_correlation(df, cfg["target"], ds_id)
    return row


if __name__ == "__main__":
    sns.set_theme(style="whitegrid")
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    ids = list(DATASETS) if arg == "all" else [arg]
    rows = []
    for i in ids:
        try:
            rows.append(profile_dataset(i))
        except (FileNotFoundError, ValueError, KeyError) as e:
            print(f"[SKIP] {e}")
    if rows:
        out = MET / "summary_all_datasets.csv"
        new_df = pd.DataFrame(rows)
        if out.exists():   # fusionne avec les datasets déjà traités (remplace la ligne si même id)
            old_df = pd.read_csv(out)
            old_df = old_df[~old_df["id"].isin(new_df["id"])]
            new_df = pd.concat([old_df, new_df], ignore_index=True)
        new_df["_n"] = new_df["id"].str[1:].astype(int)
        new_df.sort_values("_n").drop(columns="_n").to_csv(out, index=False)
        print("\nTableau comparatif enregistré :", out)
