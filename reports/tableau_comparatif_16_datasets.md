| ID | Dataset | Maladie | Source | Lignes (fichier) | Lignes (article) | Variables | Numériques | Catégorielles | Cible | Classes | Ratio maj/min | % classe minoritaire | Doublons | % doublons | Cellules manquantes | % manquants | Risque principal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 | Heart Disease Dataset (Comprehensive) | Cœur | Kaggle/IEEE | 1190 | 1190 | 11 | 11 | 0 | target | 2 | 1.12 | 47.1 | 272 | 22.9 | 0 | 0.0 | doublons (23 %) |
| D2 | Health care: Heart attack possibility | Cœur | Kaggle | 303 | 303 | 13 | 13 | 0 | target | 2 | 1.2 | 45.5 | 1 | 0.3 | 0 | 0.0 | petit échantillon |
| D3 | Heart Disease Dataset | Cœur | Kaggle | 1025 | 1025 | 13 | 13 | 0 | target | 2 | 1.05 | 48.7 | 723 | 70.5 | 0 | 0.0 | doublons (70 %) : fuite train/test |
| D4 | Heart Failure Prediction | Cœur | UCI/Kaggle | 299 | 299 | 12 | 12 | 0 | DEATH_EVENT | 2 | 2.11 | 32.1 | 0 | 0.0 | 0 | 0.0 | variable `time` liée au décès |
| D5 | Liver Disorders | Foie | UCI | 345 | 345 | 6 | 6 | 0 | selector | 2 | 1.38 | 42.0 | 4 | 1.2 | 0 | 0.0 | cible `selector` peu fiable |
| D6 | Indian liver patient dataset | Foie | UCI | 583 | 583 | 10 | 9 | 1 | Selector | 2 | 2.49 | 28.6 | 13 | 2.2 | 4 | 0.07 | déséquilibre 71/29 |
| D7 | COVID-19 Effect on Liver Cancer | Foie (cancer) | Kaggle | 450 | 450 | 26 | 9 | 17 | Cancer | 2 | 2.21 | 31.1 | 0 | 0.0 | 3894 | 33.28 | valeurs manquantes révélant la cible (fuite) |
| D8 | Early-stage diabetes risk prediction | Diabète | UCI | 520 | 520 | 16 | 1 | 15 | class | 2 | 1.6 | 38.5 | 269 | 51.7 | 0 | 0.0 | doublons (52 %) |
| D9 | Diabetes prediction with KNN | Diabète | Kaggle | 768 | 768 | 8 | 8 | 0 | Outcome | 2 | 1.87 | 34.9 | 0 | 0.0 | 0 | 0.0 | zéros = manquants déguisés |
| D10 | Diabetes Dataset 2019 | Diabète | Kaggle | 951 | 952 | 17 | 5 | 12 | Diabetic | 2 | 2.58 | 28.0 | 624 | 65.5 | 61 | 0.38 | doublons (66 %) |
| D11 | Diabetic Retinopathy Debrecen | Diabète (rétine) | UCI | 1151 | 1151 | 19 | 19 | 0 | Class | 2 | 1.13 | 46.9 | 5 | 0.4 | 0 | 0.0 | aucun majeur |
| D12 | Chronic Kidney Dataset | Rein | Kaggle | 400 | 400 | 24 | 14 | 10 | classification | 2 | 1.67 | 37.5 | 0 | 0.0 | 1012 | 10.54 | beaucoup de manquants (1012) |
| D13 | Chronic Kidney Disease | Rein | Kaggle | 400 | 400 | 13 | 13 | 0 | Class | 2 | 1.67 | 37.5 | 0 | 0.0 | 0 | 0.0 | version nettoyée de D12 |
| D14 | Kidney Stone Dataset | Rein (calculs) | Kaggle | 90 | 90 | 6 | 6 | 0 | target | 2 | 1.0 | 50.0 | 0 | 0.0 | 0 | 0.0 | 90 lignes seulement |
| D15 | Skin Cancer MNIST: HAM10000 | Peau | Kaggle | 10015 | 10015 | 4 | 1 | 3 | dx | 7 | 58.3 | 1.1 | 0 | 0.0 | 57 | 0.14 | 7 classes très déséquilibrées ; plusieurs images/lésion |
| D16 | Skin Cancer (Dermatology, UCI) | Peau | UCI | 366 | 366 | 34 | 34 | 0 | class | 6 | 5.6 | 5.5 | 0 | 0.0 | 8 | 0.06 | 6 classes, classe minoritaire n=20 |