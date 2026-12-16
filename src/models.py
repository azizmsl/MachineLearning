"""
models.py : les 15 variantes de l'article.
Chaque entrée : nom -> (famille, estimateur, grille d'hyperparamètres).
Les grilles sont SANS préfixe ; training.py ajoute "clf__".

Hypothèses d'équipe (l'article ne les précise pas) sont marquées [HYPOTHÈSE].
"""
import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# SVC(probability=True) est annoncé "déprécié" dans scikit-learn >= 1.9 mais reste fonctionnel (message bruyant)
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")

# Bibliothèques optionnelles : si absentes, la variante est ignorée (et signalée)
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None
try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None

# Ordre et familles des 15 variantes (identique à l'article)
MODEL_FAMILY = {
    "Classical Bagging": "Bagging", "Decision Tree": "Bagging", "Dagging": "Bagging",
    "Random Forest": "Bagging", "Extra Trees": "Bagging", "Random Subspace": "Bagging",
    "Classical Boosting": "Boosting", "AdaBoost": "Boosting", "CatBoost": "Boosting",
    "XGBoost": "Boosting", "LightGBM": "Boosting", "LogitBoost (alt.)": "Boosting",
    "Classical Stacking": "Stacking", "Two-Level Stacking": "Stacking",
    "Multi-Level Stacking": "Stacking",
}


class DaggingClassifier(ClassifierMixin, BaseEstimator):
    """
    Dagging (Ting & Witten, 1997) : les données d'entraînement sont découpées en
    n_folds sous-ensembles DISJOINTS ; un modèle de base par sous-ensemble ; vote
    (moyenne des probabilités). Différence avec le Bagging : pas de ré-échantillonnage
    avec remise, pas de chevauchement. Absent de scikit-learn (vient de Weka).
    """
    def __init__(self, estimator=None, n_folds=3, random_state=42):
        self.estimator = estimator
        self.n_folds = n_folds
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        base = self.estimator if self.estimator is not None else DecisionTreeClassifier(random_state=self.random_state)
        skf = StratifiedKFold(self.n_folds, shuffle=True, random_state=self.random_state)
        self.estimators_ = [clone(base).fit(X[idx], y[idx]) for _, idx in skf.split(X, y)]
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        P = np.zeros((X.shape[0], len(self.classes_)))
        for m in self.estimators_:
            p = m.predict_proba(X)
            for j, c in enumerate(m.classes_):
                P[:, np.searchsorted(self.classes_, c)] += p[:, j]
        return P / len(self.estimators_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _lr(seed):
    return LogisticRegression(max_iter=2000, random_state=seed)


def get_models(seed: int = 42) -> dict:
    s = seed
    m = {}
    # ------------------------- BAGGING -------------------------
    m["Classical Bagging"] = ("Bagging", BaggingClassifier(estimator=DecisionTreeClassifier(random_state=s), random_state=s),
                              {"n_estimators": [50, 100], "max_samples": [0.7, 1.0]})
    m["Decision Tree"] = ("Bagging", DecisionTreeClassifier(random_state=s),   # modèle seul (référence)
                          {"max_depth": [3, 5, 10, None], "min_samples_leaf": [1, 3, 5], "criterion": ["gini", "entropy"]})
    m["Dagging"] = ("Bagging", DaggingClassifier(estimator=DecisionTreeClassifier(random_state=s), random_state=s),
                    {"n_folds": [3, 5], "estimator__max_depth": [None, 5]})
    m["Random Forest"] = ("Bagging", RandomForestClassifier(random_state=s, n_jobs=1),
                          {"n_estimators": [100, 300], "max_depth": [None, 5, 10], "max_features": ["sqrt", "log2"]})
    m["Extra Trees"] = ("Bagging", ExtraTreesClassifier(random_state=s, n_jobs=1),
                        {"n_estimators": [100, 300], "max_depth": [None, 5, 10], "max_features": ["sqrt", "log2"]})
    m["Random Subspace"] = ("Bagging", BaggingClassifier(estimator=DecisionTreeClassifier(random_state=s),
                                                         bootstrap=False, max_samples=1.0, random_state=s),
                            {"max_features": [0.3, 0.5, 0.7], "n_estimators": [50, 100]})
    # ------------------------- BOOSTING ------------------------
    # [HYPOTHÈSE] "Classical Boosting" non défini dans l'article -> Gradient Boosting scikit-learn
    m["Classical Boosting"] = ("Boosting", GradientBoostingClassifier(random_state=s),
                               {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]})
    m["AdaBoost"] = ("Boosting", AdaBoostClassifier(random_state=s),
                     {"n_estimators": [50, 100, 200], "learning_rate": [0.1, 0.5, 1.0]})
    if CatBoostClassifier is not None:
        m["CatBoost"] = ("Boosting", CatBoostClassifier(verbose=0, random_seed=s, allow_writing_files=False, thread_count=1),
                         {"iterations": [100, 300], "depth": [4, 6], "learning_rate": [0.05, 0.1]})
    if XGBClassifier is not None:
        m["XGBoost"] = ("Boosting", XGBClassifier(random_state=s, eval_metric="logloss", verbosity=0, n_jobs=1),
                        {"n_estimators": [100, 300], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]})
    if LGBMClassifier is not None:
        m["LightGBM"] = ("Boosting", LGBMClassifier(random_state=s, verbose=-1, n_jobs=1),
                         {"n_estimators": [100, 300], "num_leaves": [15, 31], "learning_rate": [0.05, 0.1]})
    # [HYPOTHÈSE] LogitBoost (Weka) absent de scikit-learn : alternative = boosting de souches
    # (max_depth=1) avec perte logistique, proche dans l'esprit. À signaler dans le rapport.
    m["LogitBoost (alt.)"] = ("Boosting", GradientBoostingClassifier(max_depth=1, random_state=s),
                              {"n_estimators": [100, 200, 400], "learning_rate": [0.05, 0.1, 0.3]})
    # ------------------------- STACKING ------------------------
    # [HYPOTHÈSE] l'article ne précise ni les modèles de base ni la différence entre les 3 variantes.
    # Choix d'équipe : (voir README, section "Choix à défendre")
    base_simple = [("lr", _lr(s)), ("knn", KNeighborsClassifier()), ("dt", DecisionTreeClassifier(random_state=s, max_depth=5)),
                   ("svc", SVC(probability=True, random_state=s))]
    m["Classical Stacking"] = ("Stacking", StackingClassifier(estimators=base_simple, final_estimator=_lr(s),
                                                              stack_method="predict_proba", cv=5),
                               {"final_estimator__C": [0.1, 1, 10]})
    base_ens = [("rf", RandomForestClassifier(n_estimators=100, random_state=s)),
                ("et", ExtraTreesClassifier(n_estimators=100, random_state=s)),
                ("gb", GradientBoostingClassifier(random_state=s)),
                ("ada", AdaBoostClassifier(random_state=s))]
    m["Two-Level Stacking"] = ("Stacking", StackingClassifier(estimators=base_ens, final_estimator=_lr(s),
                                                              stack_method="predict_proba", cv=5),
                               {"final_estimator__C": [0.1, 1, 10]})
    level2 = StackingClassifier(estimators=[("rf2", RandomForestClassifier(n_estimators=100, random_state=s)),
                                            ("et2", ExtraTreesClassifier(n_estimators=100, random_state=s)),
                                            ("gb2", GradientBoostingClassifier(random_state=s))],
                                final_estimator=_lr(s), stack_method="predict_proba", cv=5)
    m["Multi-Level Stacking"] = ("Stacking",
                                 StackingClassifier(estimators=base_simple + [("rf", RandomForestClassifier(n_estimators=100, random_state=s))],
                                                    final_estimator=level2, stack_method="predict_proba", cv=5),
                                 {"final_estimator__final_estimator__C": [0.1, 1, 10]})  # assumption: tune the inner logistic meta-learner
    return m
