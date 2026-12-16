"""
make_fiches.py : génère reports/fiches_data_understanding.md
Tous les chiffres sont CALCULÉS sur vos fichiers (data/raw). Les textes d'interprétation
sont des règles simples à relire, corriger et compléter par l'équipe.

Usage (depuis la racine du projet) :  python src/make_fiches.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

import data_understanding as du
from preprocessing import prepare_xy

# Table 2 de l'article : (positifs, négatifs) ; None = multiclasse
PAPER_POSNEG = {"D1": (629, 561), "D2": (165, 138), "D3": (526, 499), "D4": (96, 203), "D5": (200, 145),
                "D6": (167, 416), "D7": (310, 140), "D8": (320, 200), "D9": (268, 500), "D10": (267, 685),
                "D11": (611, 540), "D12": (150, 250), "D13": (250, 150), "D14": (45, 45),
                "D15": None, "D16": None}
# Zéros physiologiquement impossibles = valeurs manquantes déguisées (à confirmer par l'équipe)
ZERO_SUSPECT = {"D1": ["cholesterol", "resting bp s"],
                "D9": ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]}
# Remarques d'analyste (chacune basée sur une vérification faite ou sur la documentation du dataset)
NOTES = {
    "D4": "La variable `time` (durée de suivi) est liée au décès : à discuter comme risque de simplification du problème.",
    "D5": "La colonne `selector` n'est pas un diagnostic fiable (champ de découpage d'origine) : limite du dataset.",
    "D6": "Classe 1 = patient du foie (416), classe 2 = non patient (167) ; l'article note 167/416 en « positif/négatif » : sens à vérifier.",
    "D7": "Plusieurs colonnes sont vides exactement quand Cancer = N (ex. `Bleed` vide pour les 140 cas N) : la valeur manquante révèle la cible (fuite). Colonnes post-diagnostic (ex. `Alive_Dead`).",
    "D12": "Version brute du jeu CKD (valeurs manquantes) ; D13 semble en être une version nettoyée et encodée.",
    "D13": "Même sujet que D12 (400 patients, 250/150) mais déjà nettoyé/encodé.",
    "D14": "Colonne d'index `Unnamed: 0` exclue. 90 lignes seulement : résultats très variables.",
    "D15": "Plusieurs images par lésion (lesion_id) : découpage par lésion nécessaire pour éviter la fuite. `dx_type` (mode de confirmation) est lié au diagnostic.",
}


def _encode(X: pd.DataFrame):
    cols, disc = [], []
    out = pd.DataFrame(index=X.index)
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            out[c] = X[c].fillna(X[c].median())
            disc.append(False)
        else:
            out[c] = pd.factorize(X[c])[0]
            disc.append(True)
        cols.append(c)
    return out, np.array(disc)


def fiche(ds_id: str, cfg: dict) -> str:
    raw = du.load_dataset(cfg)
    X, y, le, pos_idx, info = prepare_xy(raw, {**cfg, "zero_as_nan": []}, drop_duplicates=False)
    t = cfg["target"]
    n, p = X.shape
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    counts = pd.Series(y).value_counts().sort_index()
    labels = [str(c) for c in le.classes_]
    ratio = counts.max() / counts.min()
    n_dup = int(raw.duplicated().sum())
    miss = X.isna().mean().mul(100).round(1)
    miss = miss[miss > 0].sort_values(ascending=False)

    L = [f"## {ds_id} – {cfg['name']}\n"]
    L.append("### A. Présentation")
    L.append(f"- Fichier : `{cfg['file']}` ; **{n} lignes**, **{p} variables explicatives** (+ cible `{t}`) ; "
             f"identifiants exclus : {cfg.get('id_cols', []) or 'aucun'}.")
    L.append(f"- Article : {cfg['paper_n']} instances → "
             + ("**cohérent**." if n == cfg["paper_n"] else f"**écart** (fichier : {n})."))
    L.append(f"- Types : {len(num)} numériques, {len(cat)} catégorielles.\n")

    L.append("### D. Variable cible")
    L.append("| Classe | Effectif | % |\n|---|---|---|")
    for k, lab in enumerate(labels):
        L.append(f"| {lab} | {counts[k]} | {counts[k] / n * 100:.1f} |")
    L.append(f"\n- Ratio classe majoritaire / minoritaire : **{ratio:.2f}**.")
    pn = PAPER_POSNEG.get(ds_id)
    if pn:
        same = sorted(pn) == sorted(counts.tolist())
        L.append(f"- Article (positif/négatif) : {pn[0]}/{pn[1]} → "
                 + ("mêmes effectifs." if same else f"effectifs différents (fichier : {counts.tolist()})."))
    n_mt = int(raw[t].isna().sum())
    if n_mt:
        L.append(f"- ⚠ {n_mt} ligne(s) sans valeur de cible (exclue(s)).")

    L.append("\n### C. Qualité des données")
    L.append(f"- Doublons exacts : **{n_dup}** ({n_dup / len(raw) * 100:.1f} %).")
    if len(miss):
        L.append("- Valeurs manquantes par variable (%) : " + ", ".join(f"`{c}` {v}" for c, v in miss.head(8).items())
                 + (" …" if len(miss) > 8 else "") + f" ; total {int(X.isna().sum().sum())} cellules.")
    else:
        L.append("- Aucune valeur manquante.")
    for c in ZERO_SUSPECT.get(ds_id, []):
        if c in X.columns:
            z = int((X[c] == 0).sum())
            L.append(f"- Zéros suspects dans `{c}` : {z} ({z / n * 100:.1f} %) (valeur manquante déguisée ?).")

    nb = [c for c in num if X[c].nunique() > 2]
    out_cols = {}
    for c in nb:
        q1, q3 = X[c].quantile([.25, .75]); i = q3 - q1
        if i > 0:
            pct = ((X[c] < q1 - 1.5 * i) | (X[c] > q3 + 1.5 * i)).mean() * 100
            if pct >= 5:
                out_cols[c] = round(pct, 1)
    if out_cols:
        top = sorted(out_cols.items(), key=lambda kv: -kv[1])[:6]
        L.append("- Variables avec ≥5 % de valeurs hors 1,5×IQR : " + ", ".join(f"`{c}` {v} %" for c, v in top)
                 + " (à examiner : possibles valeurs cliniques, ne pas supprimer sans justification).")
    if len(nb) >= 2:
        cm = X[nb].corr().abs()
        pairs = [(a, b, cm.loc[a, b]) for i, a in enumerate(nb) for b in nb[i + 1:] if cm.loc[a, b] >= 0.8]
        if pairs:
            L.append("- Paires très corrélées (|r|≥0,8) : " + ", ".join(f"`{a}`–`{b}` ({v:.2f})" for a, b, v in
                                                                       sorted(pairs, key=lambda x: -x[2])[:5]) + ".")

    Xe, disc = _encode(X)
    mi = pd.Series(mutual_info_classif(Xe, y, discrete_features=disc, random_state=42), index=X.columns)
    L.append("\n### F. Variables les plus liées à la cible (information mutuelle, exploratoire)")
    L.append(", ".join(f"`{c}` ({v:.2f})" for c, v in mi.sort_values(ascending=False).head(3).items()) + ".")

    L.append("\n### Conséquences pour le preprocessing et la modélisation")
    cons = []
    if n_dup:
        cons.append(f"Supprimer les {n_dup} doublons avant le split (risque de fuite train/test) ; comparer avec/sans pour discuter l'écart avec l'article.")
    if len(miss):
        cons.append("Imputation (médiane / mode) **dans le Pipeline**, apprise sur le train uniquement.")
    if ratio >= 3:
        cons.append("Fort déséquilibre : privilégier F1/Recall/AUPRC, stratifier, envisager pondération ou rééchantillonnage **dans** la validation croisée.")
    elif ratio >= 1.5:
        cons.append("Déséquilibre modéré : stratification obligatoire, suivre le Recall de la classe malade.")
    if len(cat):
        cons.append("Encodage One-Hot des variables catégorielles dans le Pipeline.")
    if n < 500:
        cons.append("Petit échantillon : plusieurs graines / validation croisée répétée, intervalle de variabilité à rapporter.")
    if len(counts) > 2:
        cons.append("Multiclasse : moyennes macro (et weighted), AUC one-vs-rest.")
    cons.append("Standardisation des variables numériques dans le Pipeline.")
    L += [f"- {c}" for c in cons]
    if ds_id in NOTES:
        L.append(f"\n> **Remarque d'analyste :** {NOTES[ds_id]}")
    L.append("\n> *À compléter par l'équipe : interprétation des graphiques (`results/figures/" + ds_id + "_*.png`), signification clinique des variables.*\n")
    return "\n".join(L)


if __name__ == "__main__":
    parts = ["# Fiches de Data Understanding (chiffres calculés automatiquement)\n",
             "Les chiffres viennent de `data/raw/`. Relire les interprétations, les corriger et les compléter avant de les mettre dans le rapport.\n"]
    errors = []
    for i, cfg in du.DATASETS.items():
        try:
            parts.append(fiche(i, cfg))
        except Exception as e:                       # un dataset défaillant n'arrête pas les autres
            errors.append(f"{i}: {e!r}")
            parts.append(f"## {i}\n\nERREUR : {e!r}\n")
    out = Path("reports"); out.mkdir(exist_ok=True)
    (out / "fiches_data_understanding.md").write_text("\n".join(parts), encoding="utf-8")
    print("Écrit :", out / "fiches_data_understanding.md")
    if errors:
        print("Échec(s) pendant la génération des fiches :")
        for error in errors:
            print(f"- {error}")
        sys.exit(1)
