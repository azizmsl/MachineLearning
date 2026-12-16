# Synthèse de la Data Understanding (brouillon pour le rapport, à relire par l'équipe)

*Tous les chiffres proviennent de `data/raw/` via `src/make_comparison_table.py` et `src/make_fiches.py`. Les lectures de graphiques ci-dessous (D4, D9) ont été faites sur les figures générées ; les autres datasets restent à interpréter par les membres responsables.*

## 1. Vue d'ensemble
- 16 datasets, 5 groupes de maladies, de **90 lignes (D14)** à **10 015 lignes (D15)**. Les tailles du fichier correspondent à l'article pour les 16 (D10 : 951 lignes exploitables, 1 ligne sans cible).
- 14 problèmes binaires, 2 multiclasses (D15 : 7 classes ; D16 : 6 classes).
- Le nombre d'« attributs » de l'article n'est pas défini de façon uniforme (par exemple D5 : 6 variables + cible = 7 dans l'article, mais D1 : 11 variables sans la cible). À mentionner comme imprécision de l'article.

## 2. Six constats majeurs

1. **Doublons massifs (D1, D3, D8, D10).** D3 : 723 doublons sur 1 025 lignes (70,5 %) ; D10 : 65,5 % ; D8 : 51,7 % ; D1 : 22,9 %. Des lignes identiques réparties entre apprentissage et test gonflent artificiellement les performances. L'article ne dit pas les avoir traités. *Hypothèse à tester* : une partie de ses scores très élevés (ex. 98–100 % sur D3) vient de là.
2. **Fuite par valeurs manquantes (D7).** Plusieurs variables sont vides exactement quand `Cancer` = N (ex. `Bleed` : vide pour les 140 cas N, rempli pour les 310 cas Y). La *présence* d'une valeur révèle la cible. Des variables décrivent aussi des événements postérieurs au diagnostic (ex. `Alive_Dead`). Les 100 % d'accuracy de l'article sur D7 doivent être lus avec prudence.
3. **Déséquilibre.** Modéré (D4, D6, D7, D9, D10 : 28–35 % de classe minoritaire), très fort sur D15 (1,1 % pour `df`, ratio 58) et D16 (classe 6 : 20 patients). L'article affirme que la plupart des datasets sont équilibrés : c'est vrai pour D1–D3, D5, D11, D14 mais pas pour tous.
4. **Valeurs manquantes déguisées.** D9 : 374 `Insulin` à 0 (48,7 %), 227 `SkinThickness` à 0 (29,6 %), 35 `BloodPressure` à 0. D1 : 172 `cholesterol` à 0 (14,5 %). D12 : 1 012 cellules vides (10,5 %).
5. **D12 et D13** : même sujet (maladie rénale chronique, 400 patients, 250/150), D12 brut avec manquants, D13 nettoyé et encodé. Ils ne sont donc pas deux études indépendantes.
6. **D15 : plusieurs images par lésion** (10 015 images pour 7 470 lésions) : un découpage par `lesion_id` sera nécessaire. La variable `dx_type` (mode de confirmation du diagnostic) est liée à la cible.

## 3. Lecture des graphiques (exemples vérifiés)

**D4 – Heart Failure (299 patients, 96 décès).** Les patients décédés ont en médiane un âge plus élevé (≈65 contre ≈60 ans), une fraction d'éjection plus basse (≈30 contre ≈38), une créatinine sérique plus élevée et un sodium sérique légèrement plus bas. `platelets` et `creatinine_phosphokinase` séparent mal les classes. `serum_creatinine` et `creatinine_phosphokinase` ont de nombreuses valeurs extrêmes : elles sont cliniquement plausibles et **ne doivent pas être supprimées automatiquement**. La variable `time` (durée de suivi) est très différente entre les classes (médiane ≈170 jours pour les survivants contre ≈45 pour les décès) : c'est la variable la plus discriminante mais elle dépend du décès lui-même, donc à discuter comme limite.

**D9 – Diabète (768 patientes, 268 positives).** `Glucose` est la variable qui sépare le mieux les classes (médiane ≈107 contre ≈140), suivie de `BMI`, `Age` et `Pregnancies`. Des points à 0 sont visibles pour `Glucose`, `BloodPressure`, `BMI`, `SkinThickness` et `Insulin` : ce sont des valeurs impossibles biologiquement, donc des manquants à traiter (imputation) et non des mesures. `Insulin` et `Pedigree` sont fortement asymétriques à droite.

**Comment lire :** boxplot par classe → des médianes éloignées indiquent une variable discriminante ; des chevauchements importants indiquent une variable faible seule mais possiblement utile en combinaison.

## 4. Conséquences pour la suite (preprocessing / modélisation)
| Problème | Décision proposée |
|---|---|
| Doublons | Suppression avant le split ; comparer avec/sans pour quantifier l'effet |
| Manquants / zéros suspects | Imputation médiane / mode dans le `Pipeline` (apprise sur le train) ; zéros impossibles de D9/D1 à recoder en manquants |
| Valeurs extrêmes | Conservées (justification clinique) ; les modèles à base d'arbres y sont peu sensibles |
| Déséquilibre | Split stratifié ; métriques F1, Recall, AUPRC ; macro-moyenne en multiclasse |
| D7 | Documenter la fuite ; comparer avec et sans les variables post-diagnostic |
| D15 | Découpage par `lesion_id` ; décision métadonnées/images avec le professeur |
| Petits datasets (D14, D2, D4, D5, D16) | Plusieurs graines, validation croisée répétée, variabilité rapportée |

## 5. Points à valider avec le professeur
1. D15 : métadonnées tabulaires, pixels (`hmnist`) ou images complètes ?
2. Suppression des doublons : accord de principe.
3. D7 : conserver le dataset tel quel (comme l'article) ou en retirer les variables fuyantes ?
4. Classe « malade » de D5 (1 ou 2) à confirmer.
