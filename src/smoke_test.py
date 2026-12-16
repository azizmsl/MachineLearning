"""
Test de FONCTIONNEMENT du code sur données SYNTHÉTIQUES (aléatoires).
Ces résultats n'ont aucune valeur scientifique et ne doivent JAMAIS figurer dans le rapport.
Usage (depuis la racine du projet) :  python tests/smoke_test.py
"""
import os, sys, tempfile
from pathlib import Path

tmp = Path(tempfile.mkdtemp())
os.environ["RESULTS_DIR"] = str(tmp / "results")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np, pandas as pd
from sklearn.datasets import make_classification
import data_understanding as du

raw = tmp / "raw"; raw.mkdir()
du.RAW = raw; du.FIG = tmp / "du_fig"; du.MET = tmp / "du_met"
du.FIG.mkdir(); du.MET.mkdir()

# Binaire déséquilibré avec NaN, '?' et variable catégorielle + doublons
X, y = make_classification(300, 8, n_informative=4, weights=[0.7, 0.3], random_state=0)
d = pd.DataFrame(X, columns=[f"x{i}" for i in range(8)]); d["sex"] = np.where(X[:, 0] > 0, "M", "F")
d.loc[::17, "x1"] = np.nan; d["x2"] = d["x2"].astype(object); d.loc[::23, "x2"] = "?"
d["label"] = np.where(y == 1, "sick", "healthy"); d = pd.concat([d, d.iloc[:5]])
d.to_csv(raw / "A.csv", index=False)
# Multiclasse
X, y = make_classification(360, 10, n_informative=6, n_classes=4, random_state=1)
m = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)]); m["cls"] = y; m.to_csv(raw / "B.csv", index=False)

du.DATASETS = {"D1": dict(name="synthetic binary", file="A.csv", target="label", positive="sick", paper_n=0, paper_attr=0),
               "D2": dict(name="synthetic multiclass", file="B.csv", target="cls", paper_n=0, paper_attr=0)}
du.profile_dataset("D1"); du.profile_dataset("D2")

import run_experiments as rx, results_analysis as ra
# test rapide : un sous-ensemble représentatif (Dagging, Random Subspace, AdaBoost, 2 stackings...), 1 graine
FAST = ["Decision Tree", "Dagging", "Random Subspace", "AdaBoost", "LogitBoost (alt.)", "Classical Stacking", "Multi-Level Stacking"]
rx.main(["D1", "D2"], [0], FAST)
ra.run_all()
res = pd.read_csv(rx.RESULTS_CSV)
print("\nlignes de résultats :", len(res), "| modèles :", res["model"].nunique(), "| datasets :", res["dataset"].nunique())
assert res[["accuracy", "precision", "recall", "f1", "auc", "auprc"]].notna().all().all()
print("SMOKE TEST OK")
