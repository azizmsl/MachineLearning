"""training.py : tuning (CV sur le TRAIN uniquement) puis évaluation unique sur le TEST."""
import json
import time
from math import prod

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from config import CV_FOLDS, N_JOBS
from evaluation import compute_metrics
from preprocessing import build_preprocessor


def make_cv(y_train, seed, groups=None):
    # jamais plus de plis que d'exemples de la classe la plus rare
    n = int(max(2, min(CV_FOLDS, np.bincount(y_train).min())))
    if groups is not None:
        return StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed), n
    return StratifiedKFold(n_splits=n, shuffle=True, random_state=seed), n


def tune_and_fit(estimator, grid, X_train, y_train, seed, scoring, groups=None,
                 categorical_encoding="onehot"):
    pipe = Pipeline([("prep", build_preprocessor(X_train, categorical_encoding)), ("clf", estimator)])
    cv, n_folds = make_cv(y_train, seed, groups)
    if not grid:
        pipe.fit(X_train, y_train)
        return pipe, {}, np.nan, n_folds
    pgrid = {f"clf__{k}": v for k, v in grid.items()}
    search = GridSearchCV(pipe, pgrid, scoring=scoring, cv=cv, n_jobs=N_JOBS, refit=True)
    search.fit(X_train, y_train, groups=groups) if groups is not None else search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_, float(search.best_score_), n_folds


def run_model(name, family, estimator, grid, X_tr, y_tr, X_te, y_te, pos_idx, seed, scoring,
              groups_tr=None, categorical_encoding="onehot"):
    t0 = time.perf_counter()
    best, params, cv_score, n_folds = tune_and_fit(estimator, grid, X_tr, y_tr, seed, scoring,
                                                   groups=groups_tr, categorical_encoding=categorical_encoding)
    fit_time = time.perf_counter() - t0
    t1 = time.perf_counter()
    proba = best.predict_proba(X_te)
    pred = best.predict(X_te)
    pred_time = time.perf_counter() - t1
    met = compute_metrics(y_te, proba, pred, pos_idx)
    cm = met.pop("confusion_matrix")
    row = {"model": name, "family": family, "seed": seed, "scoring": scoring, "cv_folds": n_folds,
           "best_cv_score": cv_score, "best_params": json.dumps({k.replace("clf__", ""): v for k, v in params.items()},
                                                               default=str),
           "fit_time_s": round(fit_time, 3), "pred_time_s": round(pred_time, 4), **met}
    return row, proba, cm
