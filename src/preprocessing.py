"""
preprocessing.py
Principe anti-fuite (data leakage) : TOUTE transformation apprise (médiane, moyenne,
écart-type, catégories) vit dans un Pipeline scikit-learn, donc elle est ré-apprise
sur le train de chaque pli de validation croisée, jamais sur le test.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler

from config import TEST_SIZE


def _coerce_numeric_like(df: pd.DataFrame, target: str, thr: float = 0.9) -> pd.DataFrame:
    """Colonnes lues en texte mais en réalité numériques (ex. CKD avec '?') -> numériques."""
    df = df.copy()
    for c in df.columns:
        if c == target:
            continue
        if pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].astype(int)
        elif not pd.api.types.is_numeric_dtype(df[c]):
            s = df[c].astype("string").str.strip()
            num = pd.to_numeric(s, errors="coerce")
            if s.notna().sum() > 0 and num.notna().sum() >= thr * s.notna().sum():
                df[c] = num
            else:
                df[c] = s.astype(object).where(s.notna(), np.nan)
    return df


def prepare_xy(df: pd.DataFrame, cfg: dict, drop_duplicates: bool = True,
               include_id_features: bool = False, use_groups: bool = True):
    """
    Nettoyage minimal et neutre (pas d'imputation ici : elle est dans le Pipeline).
    - retire les colonnes identifiant (cfg['id_cols']) et colonnes à exclure (cfg['drop_cols'])
    - supprime les doublons EXACTS (ils créent une fuite train/test s'ils sont dispersés)
    - supprime les lignes sans cible
    - NE supprime PAS les valeurs aberrantes (justification médicale requise)
    Retourne X, y (entiers 0..k-1), LabelEncoder, indice de la classe positive, infos.
    """
    target = cfg["target"]
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    gser = df[cfg["group"]] if use_groups and cfg.get("group") in df.columns else None
    excluded = list(cfg.get("drop_cols", []))
    if not include_id_features:
        excluded = list(cfg.get("id_cols", [])) + excluded
    drop = [c for c in excluded if c in df.columns]
    df = df.drop(columns=drop)
    n0 = len(df)
    if drop_duplicates and not cfg.get("keep_duplicates", False):
        df = df.drop_duplicates()
    n_dup = n0 - len(df)
    df = df.dropna(subset=[target])
    df = _coerce_numeric_like(df, target)
    # zéros physiologiquement impossibles = valeurs manquantes déguisées (D9, D1) -> NaN (imputées dans le Pipeline)
    for c in cfg.get("zero_as_nan", []):
        if c in df.columns:
            df.loc[df[c] == 0, c] = np.nan
    groups = gser.loc[df.index].to_numpy() if gser is not None else None

    y_raw = df[target]
    if not pd.api.types.is_numeric_dtype(y_raw):
        y_raw = y_raw.astype("string").str.strip()
    le = LabelEncoder()
    y = le.fit_transform(y_raw.astype(object))
    X = df.drop(columns=[target]).reset_index(drop=True)

    counts = np.bincount(y)
    if counts.min() < 2:
        raise ValueError(f"Classe avec <2 observations {dict(zip(le.classes_, counts))} : "
                         "impossible de stratifier ; décider (fusion/retrait justifié).")
    pos_idx = 1
    if len(le.classes_) == 2 and cfg.get("positive") is not None:
        labels = [str(c) for c in le.classes_]
        pos_idx = labels.index(str(cfg["positive"]))
    info = {"groups": groups, "n_before": n0, "n_duplicates_removed": n_dup, "n_after": len(X),
            "classes": [str(c) for c in le.classes_], "class_counts": counts.tolist()}
    return X, y, le, pos_idx, info


def split_train_test(X, y, seed: int, groups=None):
    """Split stratifié reproductible (le test n'est utilisé qu'UNE fois).
    Si `groups` est fourni (ex. lesion_id de D15), toutes les lignes d'un même groupe restent du même côté."""
    if groups is None:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)
        return X_tr, X_te, y_tr, y_te, None
    k = int(round(1 / TEST_SIZE))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    tr, te = next(sgkf.split(X, y, groups))
    return X.iloc[tr], X.iloc[te], y[tr], y[te], groups[tr]


def build_preprocessor(X: pd.DataFrame, categorical_encoding: str = "onehot") -> ColumnTransformer:
    """Numériques : médiane + standardisation. Catégorielles : mode + One-Hot."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    if categorical_encoding == "ordinal":
        cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                        ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                        ("sc", StandardScaler())])
    elif categorical_encoding == "onehot":
        cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    else:
        raise ValueError(f"Unknown categorical encoding: {categorical_encoding}")
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)], remainder="drop")
