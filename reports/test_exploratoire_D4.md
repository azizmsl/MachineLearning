# D4 (Heart Failure) : résultats sur cinq graines

**Statut : exécution réelle sur D4, 15 modèles, graines 0 à 4.** Les mesures ci-dessous proviennent de `results/metrics/all_results.csv`, après archivage des anciens résultats dont la provenance était inconnue. Chaque valeur est la moyenne ± l'écart-type d'échantillon (`ddof=1`) des cinq scores mesurés sur les jeux de test.

Protocole : doublons retirés (aucun sur D4), split stratifié 80/20, imputation et standardisation dans un `Pipeline`, réglage par validation croisée à 5 plis sur le train uniquement, sélection F1, évaluation sur le test. Classe positive = décès (1). Les 15 variantes sont présentes, dont CatBoost, XGBoost et LightGBM.

| Modèle | Accuracy | Precision | Recall | F1 | AUC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|
| CatBoost | 0.860 ± 0.038 | 0.795 ± 0.072 | 0.758 ± 0.088 | 0.773 ± 0.062 | 0.910 ± 0.024 | 0.827 ± 0.063 |
| LightGBM | 0.857 ± 0.025 | 0.781 ± 0.059 | 0.768 ± 0.047 | 0.773 ± 0.033 | 0.911 ± 0.022 | 0.842 ± 0.036 |
| Random Forest | 0.857 ± 0.035 | 0.783 ± 0.046 | 0.758 ± 0.103 | 0.768 ± 0.065 | 0.925 ± 0.026 | 0.863 ± 0.053 |
| Classical Boosting* | 0.850 ± 0.026 | 0.762 ± 0.048 | 0.768 ± 0.060 | 0.764 ± 0.043 | 0.908 ± 0.029 | 0.839 ± 0.051 |
| XGBoost | 0.853 ± 0.018 | 0.781 ± 0.032 | 0.747 ± 0.044 | 0.763 ± 0.031 | 0.900 ± 0.022 | 0.817 ± 0.041 |
| Multi-Level Stacking | 0.847 ± 0.014 | 0.771 ± 0.054 | 0.747 ± 0.101 | 0.753 ± 0.035 | 0.903 ± 0.026 | 0.821 ± 0.088 |
| Two-Level Stacking | 0.843 ± 0.056 | 0.748 ± 0.076 | 0.758 ± 0.121 | 0.752 ± 0.093 | 0.920 ± 0.028 | 0.847 ± 0.062 |
| Classical Bagging | 0.827 ± 0.049 | 0.715 ± 0.082 | 0.768 ± 0.109 | 0.736 ± 0.074 | 0.907 ± 0.028 | 0.807 ± 0.078 |
| LogitBoost (alt.)* | 0.833 ± 0.049 | 0.742 ± 0.078 | 0.737 ± 0.098 | 0.736 ± 0.072 | 0.901 ± 0.033 | 0.800 ± 0.079 |
| Classical Stacking | 0.830 ± 0.052 | 0.776 ± 0.124 | 0.674 ± 0.108 | 0.715 ± 0.082 | 0.902 ± 0.046 | 0.837 ± 0.075 |
| AdaBoost | 0.833 ± 0.046 | 0.782 ± 0.062 | 0.653 ± 0.142 | 0.707 ± 0.100 | 0.906 ± 0.024 | 0.820 ± 0.047 |
| Dagging | 0.827 ± 0.049 | 0.754 ± 0.074 | 0.674 ± 0.136 | 0.706 ± 0.099 | 0.884 ± 0.017 | 0.762 ± 0.030 |
| Extra Trees | 0.833 ± 0.017 | 0.816 ± 0.069 | 0.621 ± 0.058 | 0.702 ± 0.032 | 0.903 ± 0.026 | 0.809 ± 0.064 |
| Random Subspace | 0.810 ± 0.053 | 0.700 ± 0.074 | 0.695 ± 0.114 | 0.696 ± 0.092 | 0.875 ± 0.023 | 0.755 ± 0.061 |
| Decision Tree | 0.810 ± 0.084 | 0.720 ± 0.140 | 0.663 ± 0.132 | 0.689 ± 0.130 | 0.812 ± 0.115 | 0.701 ± 0.184 |

\* Variantes de remplacement signalées comme hypothèses dans le README.

## Interprétation et comparaison

- Chaque graine a produit un test de **60 patients, dont 19 décès**. Un seul décès change donc le Recall de 1/19 (environ 0.053) sur un split. Les cinq jeux de test sont différents ; la moyenne et l'écart-type décrivent la variabilité de ces splits, pas une validation clinique externe.
- Les meilleures moyennes F1 sont CatBoost et LightGBM (0.773 chacune) ; le meilleur AUC moyen est Random Forest (0.925). Les écarts-types et le petit nombre de patients test ne permettent pas de conclure qu'un modèle est généralement supérieur.
- Comparaison avec l'ancienne version de ce fichier (un split, graine 42, 12 modèles) : parmi les 12 modèles communs, la différence absolue moyenne entre cette valeur unique et la moyenne sur cinq graines est de 0.031 pour l'Accuracy et 0.041 pour l'AUC. Les différences sont plus variables pour Recall (0.161 en moyenne) et F1 (0.087 en moyenne) ; par exemple, le Recall moyen de LogitBoost (alt.) est 0.737 contre 0.474 dans l'ancien split, et le F1 moyen d'Extra Trees est 0.702 contre 0.483. La comparaison confirme des ordres de grandeur similaires pour certaines métriques, mais pas des scores identiques.
- **Valeurs rapportées par l'article, Table 3, D4 (Accuracy)** : 99 % pour Classical Stacking, 91 % pour Two-Level Stacking, 75 % pour Multi-Level Stacking et 68–77 % pour la plupart des autres. Ces nombres sont ceux de l'article, pas nos mesures. Notre protocole ne retrouve pas les 99 % du Classical Stacking ; une explication par une fuite dans l'article reste une hypothèse non démontrée.
- Le Recall moyen des décès varie de 0.621 (Extra Trees) à 0.768 (LightGBM, Classical Boosting et Classical Bagging), avec une variabilité notable entre graines. Les faux négatifs restent un point de discussion important.

## Temps de calcul mesurés

La somme des temps `fit_time_s` et `pred_time_s` enregistrés pour les 75 exécutions D4 est **484.681 secondes** (environ 8 min 05 s de temps modèle, hors démarrage et autres surcoûts du processus). Two-Level Stacking est le plus coûteux ici : fit moyen 30.107 s et prédiction moyenne 0.0807 s par graine. Les temps moyens de chaque modèle sont dans `results/metrics/analysis/timing_by_model.csv`.

Une extrapolation linéaire de D4 à 16 datasets, avec cinq graines chacun, donne **7 754.9 secondes (environ 2 h 09 min)** de temps modèle. C'est uniquement un repère basé sur les temps réellement mesurés sur D4, pas une prévision fiable : les tailles et caractéristiques des datasets diffèrent fortement, et D15 (10 015 lignes) pourrait augmenter substantiellement le temps, en particulier pour les stackings. Il faudra mesurer avant de décider d'un ajustement de protocole.
