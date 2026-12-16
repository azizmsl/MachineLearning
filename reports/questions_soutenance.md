# Questions probables du professeur (réponses à adapter à VOS résultats réels)

1. **Pourquoi Bagging, Boosting et Stacking, quelle différence ?** Bagging : modèles indépendants sur des échantillons différents, réduit la variance. Boosting : séquentiel, corrige les erreurs précédentes, réduit le biais. Stacking : un méta-modèle apprend à combiner des modèles hétérogènes.
2. **Pourquoi ne pas utiliser l'accuracy seule ?** Avec des classes déséquilibrées (ex. D6 : 167/416 selon l'article), un modèle trivial a une accuracy élevée. On regarde Recall (faux négatifs graves en médecine), F1, AUC, AUPRC.
3. **Différence entre AUC et AUPRC ?** L'AUC peut être optimiste sur classes rares ; l'AUPRC se concentre sur la classe positive (précision/rappel).
4. **Comment avez-vous évité la fuite de données ?** Transformations dans un `Pipeline` ajusté sur le train de chaque pli ; test touché une seule fois ; doublons exacts traités.
5. **Pourquoi supprimer les doublons ?** Un même patient présent en train et en test gonfle artificiellement les scores (cas probable sur D3).
6. **Pourquoi ne pas supprimer les outliers ?** En médecine, une valeur extrême peut être cliniquement pertinente ; on ne retire que ce qui est justifié (erreur de saisie).
7. **Comment avez-vous réglé les hyperparamètres ?** Grilles/recherche aléatoire avec validation croisée stratifiée 5 plis sur le train uniquement ; métrique de sélection F1 (choix d'équipe ≠ accuracy de l'article).
8. **Le stacking est-il vraiment meilleur ?** Répondre avec *vos* tableaux : rangs moyens, Friedman, variabilité entre graines. Si l'écart n'est pas significatif, le dire.
9. **Vos résultats confirment-ils l'article ?** Comparer honnêtement. Points d'attention de l'article : accuracy 100 % mais AUC 62–79 % sur D14 (incohérent), colonnes identiques entre variantes, stacking à 99 % sur D4 (fuite possible), protocole peu détaillé.
10. **Quelles variantes ne sont pas dans scikit-learn ?** Dagging et LogitBoost (Weka). Dagging réimplémenté ; LogitBoost remplacé par une alternative signalée ; « Classical Boosting » interprété comme Gradient Boosting.
11. **Comment avez-vous défini les 3 stackings ?** L'article ne le précise pas ; nos définitions sont dans `models.py` et signalées comme hypothèses.
12. **Comment traitez-vous le multiclasse (D15, D16) ?** Moyenne macro ; AUC one-vs-rest ; AUPRC macro. Limite : classes rares très instables.
13. **Pourquoi plusieurs graines ?** Mesurer la stabilité et rendre les tests statistiques possibles ; un seul split peut favoriser un modèle par hasard.
14. **Quels modèles sont les plus rapides/complexes ?** Voir `timing_by_model.csv` (stackings multi-niveaux les plus coûteux).
15. **Limites et suite ?** Datasets petits et peu cliniques, pas de validation externe, déséquilibre non traité (SMOTE/pondération à tester), interprétabilité (SHAP).
