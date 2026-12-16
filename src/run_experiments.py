"""
run_experiments.py : lance les 15 variantes sur les datasets choisis.

Exemples :
  python src/run_experiments.py --datasets D4 D5 --seeds 42
  python src/run_experiments.py --datasets all --seeds 0 1 2 3 4 --models "Random Forest" XGBoost
Reprise automatique : les (dataset, modèle, seed) déjà dans all_results.csv sont sautés.
"""
import argparse
import traceback

import numpy as np
import pandas as pd

import data_understanding as du
from config import METRICS_DIR, PRED_DIR, SEEDS_DEFAULT
from models import MODEL_FAMILY, get_models
from preprocessing import prepare_xy, split_train_test
from training import run_model

RESULTS_CSV = METRICS_DIR / "all_results.csv"


def main(datasets, seeds, model_names, scoring_override=None, drop_duplicates=True,
         include_id_features=False, use_groups=True, categorical_encoding="onehot"):
    done = set()
    if RESULTS_CSV.exists():
        old = pd.read_csv(RESULTS_CSV)
        done = set(zip(old["dataset"], old["model"], old["seed"]))
    failures = []
    ids = list(du.DATASETS) if datasets == ["all"] else datasets
    for ds_id in ids:
        cfg = du.DATASETS[ds_id]
        if cfg.get("target") is None:
            print(f"[SKIP] {ds_id}: cible non renseignée (Data Understanding à finir d'abord).")
            continue
        df = du.load_dataset(cfg)
        X, y, le, pos_idx, info = prepare_xy(df, cfg, drop_duplicates,
                                             include_id_features=include_id_features,
                                             use_groups=use_groups)
        n_classes = len(le.classes_)
        # The paper selects tuned models by accuracy (Section 2.4). Keep the
        # same selection metric for binary and multiclass datasets.
        scoring = scoring_override or "accuracy"
        groups = info.pop("groups")
        print(f"\n=== {ds_id} {cfg['name']} | {info}" + (f" | découpage par groupe '{cfg['group']}'" if groups is not None else ""))
        if n_classes == 2:
            print(f"    classe positive = '{le.classes_[pos_idx]}' (à vérifier : doit être la MALADIE)")
        for seed in seeds:
            X_tr, X_te, y_tr, y_te, g_tr = split_train_test(X, y, seed, groups)
            catalog = get_models(seed)
            for name in MODEL_FAMILY:
                if model_names != ["all"] and name not in model_names:
                    continue
                if name not in catalog:
                    print(f"  [absent] {name} (bibliothèque non installée)")
                    continue
                if (ds_id, name, seed) in done:
                    continue
                fam, est, grid = catalog[name]
                try:
                    row, proba, cm = run_model(name, fam, est, grid, X_tr, y_tr, X_te, y_te,
                                               pos_idx, seed, scoring, g_tr,
                                               categorical_encoding=categorical_encoding)
                except Exception as e:
                    failures.append({"dataset": ds_id, "model": name, "seed": seed, "error": repr(e)})
                    print(f"  [ÉCHEC] {name}: {e}")
                    traceback.print_exc()
                    continue
                row.update({"dataset": ds_id, "n_train": len(y_tr), "n_test": len(y_te), "n_classes": n_classes,
                            "n_duplicates_removed": info["n_duplicates_removed"]})
                np.savez_compressed(PRED_DIR / f"{ds_id}__{name.replace(' ', '_')}__s{seed}.npz",
                                    y_true=y_te, proba=proba, classes=np.array(info["classes"]),
                                    cm=np.array(cm), pos_idx=pos_idx)
                pd.DataFrame([row]).to_csv(RESULTS_CSV, mode="a", header=not RESULTS_CSV.exists(), index=False)
                print(f"  {name:22s} F1={row['f1']:.3f} Rec={row['recall']:.3f} AUC={row['auc']:.3f} ({row['fit_time_s']}s)")
    if failures:
        pd.DataFrame(failures).to_csv(METRICS_DIR / "failed_runs.csv", index=False)
        print(f"\n{len(failures)} échec(s) -> results/metrics/failed_runs.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["all"])
    ap.add_argument("--models", nargs="+", default=["all"])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS_DEFAULT)
    ap.add_argument("--scoring", default=None, help="ex. recall, f1, accuracy (défaut: f1 / f1_macro)")
    ap.add_argument("--keep-duplicates", action="store_true")
    ap.add_argument("--include-id-features", action="store_true",
                    help="keep configured identifier columns as predictors (reproduction sensitivity only)")
    ap.add_argument("--ignore-groups", action="store_true",
                    help="use a row-level split even when the dataset defines groups")
    ap.add_argument("--categorical-encoding", choices=["onehot", "ordinal"], default="onehot")
    a = ap.parse_args()
    main(a.datasets, a.seeds, a.models, a.scoring, drop_duplicates=not a.keep_duplicates,
         include_id_features=a.include_id_features, use_groups=not a.ignore_groups,
         categorical_encoding=a.categorical_encoding)
