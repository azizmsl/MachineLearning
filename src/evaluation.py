"""evaluation.py : métriques binaires et multiclasses."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import label_binarize


def compute_metrics(y_true, proba, y_pred, pos_idx: int = 1) -> dict:
    """
    Binaire : métriques de la classe POSITIVE (maladie) ; AUC/AUPRC via proba[:, pos_idx].
    Multiclasse : moyenne MACRO (chaque classe pèse pareil -> sensible aux classes rares)
                  + variantes 'weighted' (pondérée par l'effectif) pour comparaison.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    k = proba.shape[1]
    out = {"accuracy": accuracy_score(y_true, y_pred)}
    if k == 2:
        kw = dict(pos_label=pos_idx, average="binary", zero_division=0)
        out["precision"] = precision_score(y_true, y_pred, **kw)
        out["recall"] = recall_score(y_true, y_pred, **kw)
        out["f1"] = f1_score(y_true, y_pred, **kw)
        yb = (y_true == pos_idx).astype(int)
        out["auc"] = roc_auc_score(yb, proba[:, pos_idx])
        out["auprc"] = average_precision_score(yb, proba[:, pos_idx])
        out["f1_weighted"] = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        out["recall_weighted"] = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    else:
        out["precision"] = precision_score(y_true, y_pred, average="macro", zero_division=0)
        out["recall"] = recall_score(y_true, y_pred, average="macro", zero_division=0)
        out["f1"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
        out["auc"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=list(range(k)))
        Yb = label_binarize(y_true, classes=list(range(k)))
        out["auprc"] = average_precision_score(Yb, proba, average="macro")
        out["f1_weighted"] = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        out["recall_weighted"] = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=list(range(k))).tolist()
    return out
