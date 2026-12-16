"""
make_comparison_table.py : tableau comparatif final des 16 datasets (fin de la phase Data Understanding).
Sorties : reports/tableau_comparatif_16_datasets.csv et .md  (chiffres calculés sur data/raw)
Usage (racine du projet) :  python src/make_comparison_table.py
"""
from pathlib import Path
import sys

import pandas as pd

import data_understanding as du
from preprocessing import prepare_xy

META = {  # maladie, source (selon l'article)
    "D1": ("Cœur", "Kaggle/IEEE"), "D2": ("Cœur", "Kaggle"), "D3": ("Cœur", "Kaggle"), "D4": ("Cœur", "UCI/Kaggle"),
    "D5": ("Foie", "UCI"), "D6": ("Foie", "UCI"), "D7": ("Foie (cancer)", "Kaggle"),
    "D8": ("Diabète", "UCI"), "D9": ("Diabète", "Kaggle"), "D10": ("Diabète", "Kaggle"), "D11": ("Diabète (rétine)", "UCI"),
    "D12": ("Rein", "Kaggle"), "D13": ("Rein", "Kaggle"), "D14": ("Rein (calculs)", "Kaggle"),
    "D15": ("Peau", "Kaggle"), "D16": ("Peau", "UCI"),
}
RISK = {  # risque principal observé (vérifié sur les fichiers)
    "D1": "doublons (23 %)", "D2": "petit échantillon", "D3": "doublons (70 %) : fuite train/test",
    "D4": "variable `time` liée au décès", "D5": "cible `selector` peu fiable", "D6": "déséquilibre 71/29",
    "D7": "valeurs manquantes révélant la cible (fuite)", "D8": "doublons (52 %)", "D9": "zéros = manquants déguisés",
    "D10": "doublons (66 %)", "D11": "aucun majeur", "D12": "beaucoup de manquants (1012)",
    "D13": "version nettoyée de D12", "D14": "90 lignes seulement", "D15": "7 classes très déséquilibrées ; plusieurs images/lésion",
    "D16": "6 classes, classe minoritaire n=20",
}

rows = []
errors = []
for i, cfg in du.DATASETS.items():
    try:
        raw = du.load_dataset(cfg)
        X, y, le, pos, info = prepare_xy(raw, {**cfg, "zero_as_nan": []}, drop_duplicates=False)
        counts = pd.Series(y).value_counts()
        n_dup = int(raw.duplicated().sum())
        num = X.select_dtypes(include="number").shape[1]
        rows.append({
            "ID": i, "Dataset": cfg["name"], "Maladie": META[i][0], "Source": META[i][1],
            "Lignes (fichier)": len(X), "Lignes (article)": cfg["paper_n"],
            "Variables": X.shape[1], "Numériques": num, "Catégorielles": X.shape[1] - num,
            "Cible": cfg["target"], "Classes": len(le.classes_),
            "Ratio maj/min": round(counts.max() / counts.min(), 2), "% classe minoritaire": round(counts.min() / counts.sum() * 100, 1),
            "Doublons": n_dup, "% doublons": round(n_dup / len(raw) * 100, 1),
            "Cellules manquantes": int(X.isna().sum().sum()), "% manquants": round(X.isna().mean().mean() * 100, 2),
            "Risque principal": RISK[i],
        })
    except Exception as e:
        errors.append(f"{i}: {e!r}")

if errors:
    print("Échec(s) pendant la génération du tableau comparatif :")
    for error in errors:
        print(f"- {error}")
    sys.exit(1)

t = pd.DataFrame(rows)
out = Path("reports"); out.mkdir(exist_ok=True)
t.to_csv(out / "tableau_comparatif_16_datasets.csv", index=False, encoding="utf-8-sig")  # utf-8-sig : lisible dans Excel
def _markdown(df):
    """Tableau Markdown sans dépendance externe (évite l'erreur 'tabulate' manquant)."""
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False))
    return head + body

(out / "tableau_comparatif_16_datasets.md").write_text(_markdown(t), encoding="utf-8")
print(t.drop(columns=["Dataset", "Source"]).to_string(index=False))
