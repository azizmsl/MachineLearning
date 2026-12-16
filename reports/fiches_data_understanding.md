# Fiches de Data Understanding (chiffres calculés automatiquement)

Les chiffres viennent de `data/raw/`. Relire les interprétations, les corriger et les compléter avant de les mettre dans le rapport.

## D1 – Heart Disease Dataset (Comprehensive)

### A. Présentation
- Fichier : `D1.csv` ; **1190 lignes**, **11 variables explicatives** (+ cible `target`) ; identifiants exclus : aucun.
- Article : 1190 instances → **cohérent**.
- Types : 11 numériques, 0 catégorielles.

### D. Variable cible
| Classe | Effectif | % |
|---|---|---|
| 0 | 561 | 47.1 |
| 1 | 629 | 52.9 |

- Ratio classe majoritaire / minoritaire : **1.12**.
- Article (positif/négatif) : 629/561 → mêmes effectifs.

### C. Qualité des données
- Doublons exacts : **272** (22.9 %).
- Aucune valeur manquante.
- Zéros suspects dans `cholesterol` : 172 (14.5 %) (valeur manquante déguisée ?).
- Zéros suspects dans `resting bp s` : 1 (0.1 %) (valeur manquante déguisée ?).
- Variables avec ≥5 % de valeurs hors 1,5×IQR : `cholesterol` 16.2 %, `chest pain type` 5.5 % (à examiner : possibles valeurs cliniques, ne pas supprimer sans justification).

### F. Variables les plus liées à la cible (information mutuelle, exploratoire)
`ST slope` (0.18), `chest pain type` (0.15), `max heart rate` (0.13).

### Conséquences pour le preprocessing et la modélisation
- Supprimer les 272 doublons avant le split (risque de fuite train/test) ; comparer avec/sans pour discuter l'écart avec l'article.
- Standardisation des variables numériques dans le Pipeline.

> *À compléter par l'équipe : interprétation des graphiques (`results/figures/D1_*.png`), signification clinique des variables.*

## D2 – Health care: Heart attack possibility

### A. Présentation
- Fichier : `D2.csv` ; **303 lignes**, **13 variables explicatives** (+ cible `target`) ; identifiants exclus : aucun.
- Article : 303 instances → **cohérent**.
- Types : 13 numériques, 0 catégorielles.

### D. Variable cible
| Classe | Effectif | % |
|---|---|---|
| 0 | 138 | 45.5 |
| 1 | 165 | 54.5 |

- Ratio classe majoritaire / minoritaire : **1.20**.
- Article (positif/négatif) : 165/138 → mêmes effectifs.

### C. Qualité des données
- Doublons exacts : **1** (0.3 %).
- Aucune valeur manquante.
- Variables avec ≥5 % de valeurs hors 1,5×IQR : `ca` 8.3 % (à examiner : possibles valeurs cliniques, ne pas supprimer sans justification).

### F. Variables les plus liées à la cible (information mutuelle, exploratoire)
`thal` (0.14), `ca` (0.14), `cp` (0.13).

### Conséquences pour le preprocessing et la modélisation
- Supprimer les 1 doublons avant le split (risque de fuite train/test) ; comparer avec/sans pour discuter l'écart avec l'article.
- Petit échantillon : plusieurs graines / validation croisée répétée, intervalle de variabilité à rapporter.
- Standardisation des variables numériques dans le Pipeline.

> *À compléter par l'équipe : interprétation des graphiques (`results/figures/D2_*.png`), signification clinique des variables.*

## D3 – Heart Disease Dataset

### A. Présentation
- Fichier : `D3.csv` ; **1025 lignes**, **13 variables explicatives** (+ cible `target`) ; identifiants exclus : aucun.
- Article : 1025 instances → **cohérent**.
- Types : 13 numériques, 0 catégorielles.

### D. Variable cible
| Classe | Effectif | % |
|---|---|---|
| 0 | 499 | 48.7 |
| 1 | 526 | 51.3 |

- Ratio classe majoritaire / minoritaire : **1.05**.
- Article (positif/négatif) : 526/499 → mêmes effectifs.

### C. Qualité des données
- Doublons exacts : **723** (70.5 %).
- Aucune valeur manquante.
- Variables avec ≥5 % de valeurs hors 1,5×IQR : `ca` 8.5 % (à examiner : possibles valeurs cliniques, ne pas supprimer sans justification).

### F. Variables les plus liées à la cible (information mutuelle, exploratoire)
`chol` (0.28), `thalach` (0.15), `thal` (0.14).

### Conséquences pour le preprocessing et la modélisation
- Supprimer les 723 doublons avant le split (risque de fuite train/test) ; comparer avec/sans pour discuter l'écart avec l'article.
- Standardisation des variables numériques dans le Pipeline.

> *À compléter par l'équipe : interprétation des graphiques (`results/figures/D3_*.png`), signification clinique des variables.*

## D4 – Heart Failure Prediction

### A. Présentation
- Fichier : `D4.csv` ; **299 lignes**, **12 variables explicatives** (+ cible `DEATH_EVENT`) ; identifiants exclus : aucun.
- Article : 299 instances → **cohérent**.
- Types : 12 numériques, 0 catégorielles.

### D. Variable cible
| Classe | Effectif | % |
|---|---|---|
| 0 | 203 | 67.9 |
| 1 | 96 | 32.1 |

- Ratio classe majoritaire / minoritaire : **2.11**.
- Article (positif/négatif) : 96/203 → mêmes effectifs.

### C. Qualité des données
- Doublons exacts : **0** (0.0 %).
- Aucune valeur manquante.
- Variables avec ≥5 % de valeurs hors 1,5×IQR : `creatinine_phosphokinase` 9.7 %, `serum_creatinine` 9.7 %, `platelets` 7.0 % (à examiner : possibles valeurs cliniques, ne pas supprimer sans justification).

### F. Variables les plus liées à la cible (information mutuelle, exploratoire)
`time` (0.24), `serum_creatinine` (0.08), `ejection_fraction` (0.06).

### Conséquences pour le preprocessing et la modélisation
- Déséquilibre modéré : stratification obligatoire, suivre le Recall de la classe malade.
- Petit échantillon : plusieurs graines / validation croisée répétée, intervalle de variabilité à rapporter.
- Standardisation des variables numériques dans le Pipeline.

> **Remarque d'analyste :** La variable `time` (durée de suivi) est liée au décès : à discuter comme risque de simplification du problème.

> *À compléter par l'équipe : interprétation des graphiques (`results/figures/D4_*.png`), signification clinique des variables.*

## D5 – Liver Disorders

### A. Présentation
- Fichier : `D5.csv` ; **345 lignes**, **6 variables explicatives** (+ cible `selector`) ; identifiants exclus : aucun.
- Article : 345 instances → **cohérent**.
- Types : 6 numériques, 0 catégorielles.

### D. Variable cible
| Classe | Effectif | % |
|---|---|---|
| 1 | 145 | 42.0 |
| 2 | 200 | 58.0 |

- Ratio classe majoritaire / minoritaire : **1.38**.
- Article (positif/négatif) : 200/145 → mêmes effectifs.

### C. Qualité des données
- Doublons exacts : **4** (1.2 %).
- Aucune valeur manquante.
- Variables avec ≥5 % de valeurs hors 1,5×IQR : `sgpt` 8.1 %, `gammagt` 7.8 %, `sgot` 7.0 % (à examiner : possibles valeurs cliniques, ne pas supprimer sans justification).

### F. Variables les plus liées à la cible (information mutuelle, exploratoire)
`gammagt` (0.06), `alkphos` (0.04), `sgpt` (0.04).

### Conséquences pour le preprocessing et la modélisation
- Supprimer les 4 doublons avant le split (risque de fuite train/test) ; comparer avec/sans pour discuter l'écart avec l'article.
- Petit échantillon : plusieurs graines / validation croisée répétée, intervalle de variabilité à rapporter.
- Standardisation des variables numériques dans le Pipeline.

> **Remarque d'analyste :** La colonne `selector` n'est pas un diagnostic fiable (champ de découpage d'origine) : limite du dataset.

> *À compléter par l'équipe : interprétation des graphiques (`results/figures/D5_*.png`), signification clinique des variables.*

## D6 – Indian liver patient dataset

### A. Présentation
- Fichier : `D6.csv` ; **583 lignes**, **10 variables explicatives** (+ cible `Selector`) ; identifiants exclus : aucun.
- Article : 583 instances → **cohérent**.
- Types : 9 numériques, 1 catégorielles.

### D. Variable cible
| Classe | Effectif | % |
|---|---|---|
| 1 | 416 | 71.4 |
| 2 | 167 | 28.6 |

- Ratio classe majoritaire / minoritaire : **2.49**.
- Article (positif/négatif) : 167/416 → mêmes effectifs.

### C. Qualité des données
- Doublons exacts : **13** (2.2 %).
- Valeurs manquantes par variable (%) : `AG_ratio` 0.7 ; total 4 cellules.
- Variables avec ≥5 % de valeurs hors 1,5×IQR : `TB` 14.4 %, `DB` 13.9 %, `Sgpt` 12.5 %, `Alkphos` 11.8 %, `Sgot` 11.3 % (à examiner : possibles valeurs cliniques, ne pas supprimer sans justification).
- Paires très corrélées (|r|≥0,8) : `TB`–`DB` (0.87).

### F. Variables les plus liées à la cible (information mutuelle, exploratoire)
`Age` (0.06), `Sgot` (0.06), `TB` (0.06).

### Conséquences pour le preprocessing et la modélisation
- Supprimer les 13 doublons avant le split (risque de fuite train/test) ; comparer avec/sans pour discuter l'écart avec l'article.
- Imputation (médiane / mode) **dans le Pipeline**, apprise sur le train uniquement.
- Déséquilibre modéré : stratification obligatoire, suivre le Recall de la classe malade.
- Encodage One-Hot des variables catégorielles dans le Pipeline.
- Standardisation des variables numériques dans le Pipeline.

> **Remarque d'analyste :** Classe 1 = patient du foie (416), classe 2 = non patient (167) ; l'article note 167/416 en « positif/négatif » : sens à vérifier.

> *À compléter par l'équipe : interprétation des graphiques (`results/figures/D6_*.png`), signification clinique des variables.*

## D7 – COVID-19 Effect on Liver Cancer

### A. Présentation
- Fichier : `D7.csv` ; **450 lignes**, **26 variables explicatives** (+ cible `Cancer`) ; identifiants exclus : aucun.
- Article : 450 instances → **cohérent**.
- Types : 9 numériques, 17 catégorielles.

### D. Variable cible
| Classe | Effectif | % |
|---|---|---|
| N | 140 | 31.1 |
| Y | 310 | 68.9 |

- Ratio classe majoritaire / minoritaire : **2.21**.
- Article (positif/négatif) : 310/140 → mêmes effectifs.

### C. Qualité des données
- Doublons exacts : **0** (0.0 %).
- Valeurs manquantes par variable (%) : `Date_incident_surveillance_scan` 92.7, `Mode_of_surveillance_detection` 78.2, `Time_decisiontotreat_1st_treatment` 76.2, `Months_from_last_surveillance` 75.1, `Surveillance_effectiveness` 74.0, `Type_of_incidental_finding` 72.4, `ICC_TNM_Stage` 69.1, `Time_diagnosis_1st_Tx` 64.9 … ; total 3894 cellules.

### F. Variables les plus liées à la cible (information mutuelle, exploratoire)
`Bleed` (0.62), `Etiology` (0.61), `Surveillance_programme` (0.61).

### Conséquences pour le preprocessing et la modélisation
- Imputation (médiane / mode) **dans le Pipeline**, apprise sur le train uniquement.
- Déséquilibre modéré : stratification obligatoire, suivre le Recall de la classe malade.
- Encodage One-Hot des variables catégorielles dans le Pipeline.
- Petit échantillon : plusieurs graines / validation croisée répétée, intervalle de variabilité à rapporter.
- Standardisation des variables numériques dans le Pipeline.

> **Remarque d'analyste :** Plusieurs colonnes sont vides exactement quand Cancer = N (ex. `Bleed` vide pour les 140 cas N) : la valeur manquante révèle la cible (fuite). Colonnes post-diagnostic (ex. `Alive_Dead`).

> *À compléter par l'équipe : interprétation des graphiques (`results/figures/D7_*.png`), signification clinique des variables.*

## D8 – Early-stage diabetes risk prediction

### A. Présentation
- Fichier : `D8.csv` ; **520 lignes**, **16 variables explicatives** (+ cible `class`) ; identifiants exclus : aucun.
- Article : 520 instances → **cohérent**.
- Types : 1 numériques, 15 catégorielles.

### D. Variable cible
| Classe | Effectif | % |
|---|---|---|
| Negative | 200 | 38.5 |
| Positive | 320 | 61.5 |

- Ratio classe majoritaire / minoritaire : **1.60**.
- Article (positif/négatif) : 320/200 → mêmes effectifs.

### C. Qualité des données
- Doublons exacts : **269** (51.7 %).
- Aucune valeur manquante.

### F. Variables les plus liées à la cible (information mutuelle, exploratoire)
`Polyuria` (0.25), `Polydipsia` (0.25), `Age` (0.12).

### Conséquences pour le preprocessing et la modélisation
- Supprimer les 269 doublons avant le split (risque de fuite train/test) ; comparer avec/sans pour discuter l'écart avec l'article.
- Déséquilibre modéré : stratification obligatoire, suivre le Recall de la classe malade.
- Encodage One-Hot des variables catégorielles dans le Pipeline.
- Standardisation des variables numériques dans le Pipeline.

> *À compléter par l'équipe : interprétation des graphiques (`results/figures/D8_*.png`), signification clinique des variables.*

## D9 – Diabetes prediction with KNN

### A. Présentation
- Fichier : `D9.csv` ; **768 lignes**, **8 variables explicatives** (+ cible `Outcome`) ; identifiants exclus : aucun.
- Article : 768 instances → **cohérent**.
- Types : 8 numériques, 0 catégorielles.

### D. Variable cible
| Classe | Effectif | % |
|---|---|---|
| 0 | 500 | 65.1 |
| 1 | 268 | 34.9 |

- Ratio classe majoritaire / minoritaire : **1.87**.
- Article (positif/négatif) : 268/500 → mêmes effectifs.

### C. Qualité des données
- Doublons exacts : **0** (0.0 %).
- Aucune valeur manquante.
- Zéros suspects dans `Glucose` : 5 (0.7 %) (valeur manquante déguisée ?).
- Zéros suspects dans `BloodPressure` : 35 (4.6 %) (valeur manquante déguisée ?).
- Zéros suspects dans `SkinThickness` : 227 (29.6 %) (valeur manquante déguisée ?).
- Zéros suspects dans `Insulin` : 374 (48.7 %) (valeur manquante déguisée ?).
- Zéros suspects dans `BMI` : 11 (1.4 %) (valeur manquante déguisée ?).
- Variables avec ≥5 % de valeurs hors 1,5×IQR : `BloodPressure` 5.9 % (à examiner : possibles valeurs cliniques, ne pas supprimer sans justification).

### F. Variables les plus liées à la cible (information mutuelle, exploratoire)
`Glucose` (0.11), `BMI` (0.08), `Pregnancies` (0.06).

### Conséquences pour le preprocessing et la modélisation
- Déséquilibre modéré : stratification obligatoire, suivre le Recall de la classe malade.
- Standardisation des variables numériques dans le Pipeline.

> *À compléter par l'équipe : interprétation des graphiques (`results/figures/D9_*.png`), signification clinique des variables.*

## D10 – Diabetes Dataset 2019

### A. Présentation
- Fichier : `D10.csv` ; **951 lignes**, **17 variables explicatives** (+ cible `Diabetic`) ; identifiants exclus : aucun.
- Article : 952 instances → **écart** (fichier : 951).
- Types : 5 numériques, 12 catégorielles.

### D. Variable cible
| Classe | Effectif | % |
|---|---|---|
| no | 685 | 72.0 |
| yes | 266 | 28.0 |

- Ratio classe majoritaire / minoritaire : **2.58**.
- Article (positif/négatif) : 267/685 → effectifs différents (fichier : [685, 266]).
- ⚠ 1 ligne(s) sans valeur de cible (exclue(s)).

### C. Qualité des données
- Doublons exacts : **624** (65.5 %).
- Valeurs manquantes par variable (%) : `Pregancies` 4.4, `Pdiabetes` 1.7, `BMI` 0.3 ; total 61 cellules.

### F. Variables les plus liées à la cible (information mutuelle, exploratoire)
`RegularMedicine` (0.18), `Age` (0.17), `BPLevel` (0.09).

### Conséquences pour le preprocessing et la modélisation
- Supprimer les 624 doublons avant le split (risque de fuite train/test) ; comparer avec/sans pour discuter l'écart avec l'article.
- Imputation (médiane / mode) **dans le Pipeline**, apprise sur le train uniquement.
- Déséquilibre modéré : stratification obligatoire, suivre le Recall de la classe malade.
- Encodage One-Hot des variables catégorielles dans le Pipeline.
- Standardisation des variables numériques dans le Pipeline.

> *À compléter par l'équipe : interprétation des graphiques (`results/figures/D10_*.png`), signification clinique des variables.*

## D11 – Diabetic Retinopathy Debrecen

### A. Présentation
- Fichier : `D11.csv` ; **1151 lignes**, **19 variables explicatives** (+ cible `Class`) ; identifiants exclus : aucun.
- Article : 1151 instances → **cohérent**.
- Types : 19 numériques, 0 catégorielles.

### D. Variable cible
| Classe | Effectif | % |
|---|---|---|
| 0 | 540 | 46.9 |
| 1 | 611 | 53.1 |

- Ratio classe majoritaire / minoritaire : **1.13**.
- Article (positif/négatif) : 611/540 → mêmes effectifs.

### C. Qualité des données
- Doublons exacts : **5** (0.4 %).
- Aucune valeur manquante.
- Variables avec ≥5 % de valeurs hors 1,5×IQR : `exudate7` 19.6 %, `exudate6` 17.7 %, `exudate5` 15.9 %, `exudate8` 15.6 %, `exudate4` 11.0 %, `exudate3` 6.6 % (à examiner : possibles valeurs cliniques, ne pas supprimer sans justification).
- Paires très corrélées (|r|≥0,8) : `ma1`–`ma2` (1.00), `ma2`–`ma3` (0.99), `ma3`–`ma4` (0.99), `ma4`–`ma5` (0.99), `ma1`–`ma3` (0.99).

### F. Variables les plus liées à la cible (information mutuelle, exploratoire)
`exudate8` (0.07), `ma1` (0.06), `exudate7` (0.06).

### Conséquences pour le preprocessing et la modélisation
- Supprimer les 5 doublons avant le split (risque de fuite train/test) ; comparer avec/sans pour discuter l'écart avec l'article.
- Standardisation des variables numériques dans le Pipeline.

> *À compléter par l'équipe : interprétation des graphiques (`results/figures/D11_*.png`), signification clinique des variables.*

## D12 – Chronic Kidney Dataset

### A. Présentation
- Fichier : `D12.csv` ; **400 lignes**, **24 variables explicatives** (+ cible `classification`) ; identifiants exclus : ['id'].
- Article : 400 instances → **cohérent**.
- Types : 14 numériques, 10 catégorielles.

### D. Variable cible
| Classe | Effectif | % |
|---|---|---|
| ckd | 250 | 62.5 |
| notckd | 150 | 37.5 |

- Ratio classe majoritaire / minoritaire : **1.67**.
- Article (positif/négatif) : 150/250 → mêmes effectifs.

### C. Qualité des données
- Doublons exacts : **0** (0.0 %).
- Valeurs manquantes par variable (%) : `rbc` 38.0, `rc` 32.8, `wc` 26.5, `pot` 22.0, `sod` 21.8, `pcv` 17.8, `pc` 16.2, `hemo` 13.0 … ; total 1012 cellules.
- Variables avec ≥5 % de valeurs hors 1,5×IQR : `sc` 12.8 %, `bu` 9.5 %, `bp` 9.0 %, `bgr` 8.5 % (à examiner : possibles valeurs cliniques, ne pas supprimer sans justification).
- Paires très corrélées (|r|≥0,8) : `hemo`–`pcv` (0.90).

### F. Variables les plus liées à la cible (information mutuelle, exploratoire)
`hemo` (0.44), `pcv` (0.40), `sc` (0.39).

### Conséquences pour le preprocessing et la modélisation
- Imputation (médiane / mode) **dans le Pipeline**, apprise sur le train uniquement.
- Déséquilibre modéré : stratification obligatoire, suivre le Recall de la classe malade.
- Encodage One-Hot des variables catégorielles dans le Pipeline.
- Petit échantillon : plusieurs graines / validation croisée répétée, intervalle de variabilité à rapporter.
- Standardisation des variables numériques dans le Pipeline.

> **Remarque d'analyste :** Version brute du jeu CKD (valeurs manquantes) ; D13 semble en être une version nettoyée et encodée.

> *À compléter par l'équipe : interprétation des graphiques (`results/figures/D12_*.png`), signification clinique des variables.*

## D13 – Chronic Kidney Disease

### A. Présentation
- Fichier : `D13.csv` ; **400 lignes**, **13 variables explicatives** (+ cible `Class`) ; identifiants exclus : aucun.
- Article : 400 instances → **cohérent**.
- Types : 13 numériques, 0 catégorielles.

### D. Variable cible
| Classe | Effectif | % |
|---|---|---|
| 0 | 150 | 37.5 |
| 1 | 250 | 62.5 |

- Ratio classe majoritaire / minoritaire : **1.67**.
- Article (positif/négatif) : 250/150 → mêmes effectifs.

### C. Qualité des données
- Doublons exacts : **0** (0.0 %).
- Aucune valeur manquante.
- Variables avec ≥5 % de valeurs hors 1,5×IQR : `Rbcc` 18.8 %, `Sc` 11.0 %, `Bu` 10.2 %, `Bp` 9.0 % (à examiner : possibles valeurs cliniques, ne pas supprimer sans justification).

### F. Variables les plus liées à la cible (information mutuelle, exploratoire)
`Hemo` (0.44), `Rbcc` (0.41), `Sc` (0.37).

### Conséquences pour le preprocessing et la modélisation
- Déséquilibre modéré : stratification obligatoire, suivre le Recall de la classe malade.
- Petit échantillon : plusieurs graines / validation croisée répétée, intervalle de variabilité à rapporter.
- Standardisation des variables numériques dans le Pipeline.

> **Remarque d'analyste :** Même sujet que D12 (400 patients, 250/150) mais déjà nettoyé/encodé.

> *À compléter par l'équipe : interprétation des graphiques (`results/figures/D13_*.png`), signification clinique des variables.*

## D14 – Kidney Stone Dataset

### A. Présentation
- Fichier : `D14.csv` ; **90 lignes**, **6 variables explicatives** (+ cible `target`) ; identifiants exclus : ['Unnamed: 0'].
- Article : 90 instances → **cohérent**.
- Types : 6 numériques, 0 catégorielles.

### D. Variable cible
| Classe | Effectif | % |
|---|---|---|
| 0 | 45 | 50.0 |
| 1 | 45 | 50.0 |

- Ratio classe majoritaire / minoritaire : **1.00**.
- Article (positif/négatif) : 45/45 → mêmes effectifs.

### C. Qualité des données
- Doublons exacts : **0** (0.0 %).
- Aucune valeur manquante.
- Paires très corrélées (|r|≥0,8) : `osmo`–`urea` (0.89), `gravity`–`osmo` (0.85), `osmo`–`cond` (0.82).

### F. Variables les plus liées à la cible (information mutuelle, exploratoire)
`calc` (0.18), `gravity` (0.15), `cond` (0.10).

### Conséquences pour le preprocessing et la modélisation
- Petit échantillon : plusieurs graines / validation croisée répétée, intervalle de variabilité à rapporter.
- Standardisation des variables numériques dans le Pipeline.

> **Remarque d'analyste :** Colonne d'index `Unnamed: 0` exclue. 90 lignes seulement : résultats très variables.

> *À compléter par l'équipe : interprétation des graphiques (`results/figures/D14_*.png`), signification clinique des variables.*

## D15 – Skin Cancer MNIST: HAM10000

### A. Présentation
- Fichier : `D15.csv` ; **10015 lignes**, **4 variables explicatives** (+ cible `dx`) ; identifiants exclus : ['lesion_id', 'image_id'].
- Article : 10015 instances → **cohérent**.
- Types : 1 numériques, 3 catégorielles.

### D. Variable cible
| Classe | Effectif | % |
|---|---|---|
| akiec | 327 | 3.3 |
| bcc | 514 | 5.1 |
| bkl | 1099 | 11.0 |
| df | 115 | 1.1 |
| mel | 1113 | 11.1 |
| nv | 6705 | 66.9 |
| vasc | 142 | 1.4 |

- Ratio classe majoritaire / minoritaire : **58.30**.

### C. Qualité des données
- Doublons exacts : **0** (0.0 %).
- Valeurs manquantes par variable (%) : `age` 0.6 ; total 57 cellules.

### F. Variables les plus liées à la cible (information mutuelle, exploratoire)
`dx_type` (0.26), `age` (0.14), `localization` (0.13).

### Conséquences pour le preprocessing et la modélisation
- Imputation (médiane / mode) **dans le Pipeline**, apprise sur le train uniquement.
- Fort déséquilibre : privilégier F1/Recall/AUPRC, stratifier, envisager pondération ou rééchantillonnage **dans** la validation croisée.
- Encodage One-Hot des variables catégorielles dans le Pipeline.
- Multiclasse : moyennes macro (et weighted), AUC one-vs-rest.
- Standardisation des variables numériques dans le Pipeline.

> **Remarque d'analyste :** Plusieurs images par lésion (lesion_id) : découpage par lésion nécessaire pour éviter la fuite. `dx_type` (mode de confirmation) est lié au diagnostic.

> *À compléter par l'équipe : interprétation des graphiques (`results/figures/D15_*.png`), signification clinique des variables.*

## D16 – Skin Cancer (Dermatology, UCI)

### A. Présentation
- Fichier : `D16.csv` ; **366 lignes**, **34 variables explicatives** (+ cible `class`) ; identifiants exclus : aucun.
- Article : 366 instances → **cohérent**.
- Types : 34 numériques, 0 catégorielles.

### D. Variable cible
| Classe | Effectif | % |
|---|---|---|
| 1 | 112 | 30.6 |
| 2 | 61 | 16.7 |
| 3 | 72 | 19.7 |
| 4 | 49 | 13.4 |
| 5 | 52 | 14.2 |
| 6 | 20 | 5.5 |

- Ratio classe majoritaire / minoritaire : **5.60**.

### C. Qualité des données
- Doublons exacts : **0** (0.0 %).
- Valeurs manquantes par variable (%) : `age` 2.2 ; total 8 cellules.
- Variables avec ≥5 % de valeurs hors 1,5×IQR : `thinning_suprapapillary_epidermis` 8.5 %, `knee_elbow_involvement` 6.3 % (à examiner : possibles valeurs cliniques, ne pas supprimer sans justification).
- Paires très corrélées (|r|≥0,8) : `melanin_incontinence`–`vacuolisation_basal_layer` (0.94), `vacuolisation_basal_layer`–`saw_tooth_retes` (0.94), `vacuolisation_basal_layer`–`band_like_infiltrate` (0.94), `follicular_horn_plug`–`perifollicular_parakeratosis` (0.93), `saw_tooth_retes`–`band_like_infiltrate` (0.93).

### F. Variables les plus liées à la cible (information mutuelle, exploratoire)
`elongation_rete_ridges` (0.58), `clubbing_rete_ridges` (0.57), `thinning_suprapapillary_epidermis` (0.53).

### Conséquences pour le preprocessing et la modélisation
- Imputation (médiane / mode) **dans le Pipeline**, apprise sur le train uniquement.
- Fort déséquilibre : privilégier F1/Recall/AUPRC, stratifier, envisager pondération ou rééchantillonnage **dans** la validation croisée.
- Petit échantillon : plusieurs graines / validation croisée répétée, intervalle de variabilité à rapporter.
- Multiclasse : moyennes macro (et weighted), AUC one-vs-rest.
- Standardisation des variables numériques dans le Pipeline.

> *À compléter par l'équipe : interprétation des graphiques (`results/figures/D16_*.png`), signification clinique des variables.*
