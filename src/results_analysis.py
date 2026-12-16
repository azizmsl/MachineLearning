"""
results_analysis.py : tableaux et graphiques à partir des VRAIS résultats (all_results.csv).
Reproduit les outils de l'article (best count, RPI) et ajoute ce qui lui manque
(rangs moyens, test de Friedman, variabilité sur plusieurs graines, temps de calcul).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import friedmanchisquare

from config import FIG_DIR, METRICS_DIR, PRED_DIR
from models import MODEL_FAMILY

METRICS = ["accuracy", "precision", "recall", "f1", "auc", "auprc"]
OUT = METRICS_DIR / "analysis"
OUT.mkdir(parents=True, exist_ok=True)


def mean_table(df, metric):
    """dataset x modèle (moyenne sur les graines)."""
    t = df.groupby(["dataset", "model"])[metric].mean().unstack("model")
    return t[[m for m in MODEL_FAMILY if m in t.columns]]


def best_count(tab, tol=1e-9):
    """Nb de fois où le modèle atteint le meilleur score du dataset (égalités comptées pour tous, comme l'article)."""
    return (tab.sub(tab.max(axis=1), axis=0).abs() <= tol).sum().astype(int)


def rpi(tab):
    """RPI de l'article : somme_i (a_i - min_i)/d, avec min_i = pire score du dataset i. En points de %."""
    return tab.sub(tab.min(axis=1), axis=0).mean(axis=0) * 100


def mean_rank(tab):
    return tab.rank(axis=1, ascending=False).mean()


def friedman(tab):
    c = tab.dropna(axis=1).dropna(axis=0)
    if c.shape[0] < 2 or c.shape[1] < 3:
        return None
    try:
        stat, p = friedmanchisquare(*[c[m] for m in c.columns])
        return {"n_datasets": c.shape[0], "n_models": c.shape[1], "chi2": stat, "p_value": p}
    except ValueError:
        return None


def family_table(tab):
    """Par dataset : meilleur score atteint par chaque famille (méthode des Tables 4/6/8/10 de l'article)."""
    fam = {f: [m for m in tab.columns if MODEL_FAMILY[m] == f] for f in ("Bagging", "Boosting", "Stacking")}
    ft = pd.DataFrame({f: tab[cols].max(axis=1) for f, cols in fam.items() if cols})
    return ft, best_count(ft)


def run_all():
    df = pd.read_csv(METRICS_DIR / "all_results.csv")
    summary, tests = [], []
    for met in METRICS:
        tab = mean_table(df, met)
        tab.round(4).to_csv(OUT / f"table_{met}.csv")
        ft, fam_bc = family_table(tab)
        ft.round(4).to_csv(OUT / f"family_best_{met}.csv")
        s = pd.DataFrame({"best_count": best_count(tab), "RPI_pct": rpi(tab).round(2),
                          "mean_rank": mean_rank(tab).round(2), "mean_score": tab.mean().round(4)})
        s["metric"] = met
        summary.append(s.reset_index().rename(columns={"index": "model"}))
        f = friedman(tab)
        if f:
            tests.append({"metric": met, **f})
        pd.DataFrame({"family_best_count": fam_bc}).to_csv(OUT / f"family_bestcount_{met}.csv")
    summary = pd.concat(summary)
    summary.to_csv(OUT / "summary_by_model_and_metric.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "friedman_tests.csv", index=False)

    # Total des best counts sur les 6 métriques (Table 16 de l'article)
    tot = summary.pivot(index="model", columns="metric", values="best_count")[METRICS]
    tot["TOTAL"] = tot.sum(axis=1)
    tot.sort_values("TOTAL", ascending=False).to_csv(OUT / "best_count_total.csv")

    # Temps de calcul (réponse à : modèles les plus rapides / complexes ?)
    tm = df.groupby("model")[["fit_time_s", "pred_time_s"]].mean().round(3).sort_values("fit_time_s")
    tm.to_csv(OUT / "timing_by_model.csv")

    # Variabilité entre graines (stabilité : Bagging vs Boosting ?) si >1 graine
    if df["seed"].nunique() > 1:
        sd = df.groupby(["family", "model", "dataset"])["f1"].std().groupby(["family", "model"]).mean()
        sd.round(4).to_csv(OUT / "stability_f1_std_across_seeds.csv")

    # ---------------- graphiques ----------------
    f1 = mean_table(df, "f1")
    plt.figure(figsize=(12, 0.5 * len(f1) + 3))
    sns.heatmap(f1, annot=True, fmt=".2f", cmap="viridis")
    plt.title("F1 moyen (dataset x modèle)")
    plt.tight_layout(); plt.savefig(FIG_DIR / "heatmap_f1.png", dpi=150); plt.close()

    long = df.groupby(["dataset", "model", "family"], as_index=False)[["f1", "recall"]].mean()
    for met in ("f1", "recall"):
        plt.figure(figsize=(6, 4))
        sns.boxplot(data=long, x="family", y=met, order=["Bagging", "Boosting", "Stacking"])
        plt.title(f"{met} par famille (1 point = 1 modèle x 1 dataset)")
        plt.tight_layout(); plt.savefig(FIG_DIR / f"box_family_{met}.png", dpi=150); plt.close()

    rk = pd.DataFrame({m: mean_rank(mean_table(df, m)) for m in METRICS}).mean(axis=1).sort_values()
    plt.figure(figsize=(7, 5))
    sns.barplot(x=rk.values, y=rk.index, color="steelblue")
    plt.xlabel("rang moyen sur 6 métriques (1 = meilleur)")
    plt.tight_layout(); plt.savefig(FIG_DIR / "mean_rank.png", dpi=150); plt.close()
    return summary


def plot_diagnostics(ds_id, model, seed):
    """Matrice de confusion + courbes ROC depuis les prédictions sauvegardées."""
    from sklearn.metrics import roc_curve
    from sklearn.preprocessing import label_binarize
    p = np.load(PRED_DIR / f"{ds_id}__{model.replace(' ', '_')}__s{seed}.npz", allow_pickle=True)
    y, proba, cls, cm = p["y_true"], p["proba"], p["classes"], p["cm"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=cls, yticklabels=cls, ax=ax[0])
    ax[0].set_xlabel("prédit"); ax[0].set_ylabel("réel"); ax[0].set_title(f"{ds_id} - {model}")
    k = proba.shape[1]
    if k == 2:
        pos = int(p["pos_idx"])
        fpr, tpr, _ = roc_curve((y == pos).astype(int), proba[:, pos]); ax[1].plot(fpr, tpr)
    else:
        Yb = label_binarize(y, classes=list(range(k)))
        for j in range(k):
            fpr, tpr, _ = roc_curve(Yb[:, j], proba[:, j]); ax[1].plot(fpr, tpr, label=str(cls[j]))
        ax[1].legend(fontsize=7)
    ax[1].plot([0, 1], [0, 1], "k--"); ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR (recall)"); ax[1].set_title("ROC")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"diag_{ds_id}_{model.replace(' ', '_')}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    s = run_all()
    df = pd.read_csv(METRICS_DIR / "all_results.csv")
    seed = int(df["seed"].min())
    best = df[df["seed"] == seed].sort_values("f1", ascending=False).groupby("dataset").head(1)
    for _, r in best.iterrows():
        plot_diagnostics(r["dataset"], r["model"], seed)
    print("Analyse terminée ->", OUT)
