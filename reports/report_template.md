# Titre : Comparaison de méthodes d'Ensemble Learning pour la prédiction de maladies sur 16 jeux de données

*Règle : chaque tableau et figure du rapport provient de `results/` (exécutions réelles). Aucun chiffre inventé ; les valeurs de l'article sont toujours citées comme telles.*

## 1. Introduction
Contexte (diagnostic assisté par ML), problématique (quelle famille d'ensemble est la meilleure et pourquoi), objectifs, plan. *(ex. 1 page)*

## 2. État de l'art
Bagging (Breiman), Boosting (Freund & Schapire, XGBoost, LightGBM, CatBoost), Stacking (Wolpert). Synthèse de Mahajan et al. (2024) : 15 variantes, 16 datasets, 6 métriques, conclusion « stacking meilleur ». Limites de l'article (incohérences accuracy/AUC sur D14, colonnes identiques, protocole peu détaillé).

## 3. Description des 16 datasets
Tableau (source `results/metrics/summary_all_datasets.csv` + fiche par dataset) : source, lignes, colonnes, cible, classes, écarts avec l'article.

## 4. Data Understanding
Par dataset : synthèse A–F (caractéristiques, problèmes détectés, variables intéressantes, difficultés, conséquences). Figures : cibles, distributions, boxplots, corrélations. Tableau comparatif final.

## 5. Data Preprocessing
Valeurs manquantes (médiane/mode dans pipeline), doublons, outliers (conservés + justification), encodage, standardisation, déséquilibre, split. Justification de l'absence de fuite.

## 6. Méthodologie
Schéma global, métriques et choix de la métrique de sélection (F1 / Recall), priorité aux faux négatifs, définitions Micro/Macro/Weighted.

## 7. Implémentation
Description des 15 variantes, hyperparamètres, hypothèses signalées (Classical Boosting, LogitBoost, 3 stackings, Dagging).

## 8. Protocole expérimental
Graines, split, validation croisée, grilles (tableau issu de `models.py`), environnement (`requirements-lock.txt`), temps de calcul.

## 9. Résultats
Tableaux par métrique (`results/metrics/analysis/table_*.csv`), best count, RPI, rangs moyens, test de Friedman (`friedman_tests.csv`), matrices de confusion et courbes ROC (`results/figures/diag_*.png`), comparaison par famille, stabilité (écart-type entre graines), temps.

## 10. Discussion
Quelle famille est la meilleure ? Le stacking est-il significativement meilleur (Friedman/post-hoc) ? Rôle de la taille du dataset et de la maladie. Comparaison **honnête** avec les valeurs de l'article. Interprétation, pas seulement « accuracy plus élevée ».

## 11. Limites
Datasets petits/équilibrés, pas de validation clinique externe, hypothèses d'implémentation, risque de fuite, coût de calcul, métadonnées vs images (D15). Pour D15, la validation croisée interne du `StackingClassifier` (production des prédictions du méta-modèle) n'est pas groupée par lésion ; le jeu de test, lui, est séparé par lésion et reste non contaminé.

## 12. Conclusion
Réponse à la question de recherche, recommandations, perspectives.

## 13. Références
Mahajan et al. 2024 (DOI 10.1007/s12553-024-00835-w) ; références des 16 datasets (liste [26]–[41] de l'article, à vérifier) ; Breiman 1996/2001 ; Freund & Schapire 1997 ; Chen & Guestrin 2016 ; Ke et al. 2017 ; Prokhorenkova et al. 2018 ; Wolpert 1992 ; Ting & Witten 1997 ; Demšar 2006 (tests statistiques).
