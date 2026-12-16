"""config.py : paramÃ¨tres globaux (un seul endroit Ã  modifier -> reproductibilitÃ©)."""
import os
from pathlib import Path

SEEDS_DEFAULT = [42]       # pour les tests statistiques : [0, 1, 2, 3, 4]
TEST_SIZE = 0.20           # l'article ne donne pas le ratio : choix d'Ã©quipe, Ã  justifier
CV_FOLDS = 5               # validation croisÃ©e 5 plis (comme l'article)
N_ITER = 20                # budget RandomizedSearchCV si la grille est plus grande
N_JOBS = 4  # Limit parallel CV workers to keep memory use reasonable on a desktop.

RESULTS = Path(os.environ.get("RESULTS_DIR", "results"))
METRICS_DIR = RESULTS / "metrics"
PRED_DIR = RESULTS / "predictions"
FIG_DIR = RESULTS / "figures"
for _d in (METRICS_DIR, PRED_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

