# Analyse et prédiction des prix immobiliers

![Bannière du projet](static/kaggle_5407_media_housesbanner.png)

Application web interactive développée avec **Streamlit** et **Scikit-Learn** à partir du jeu de données **Ames Housing** (compétition Kaggle *House Prices: Advanced Regression Techniques*). Elle combine l'analyse exploratoire des données (EDA) et l'estimation du prix de vente (`SalePrice`) via un pipeline d'apprentissage automatique entraîné.

- **Application déployée (Streamlit) :** [https://house-prices-advanced-regression-techniques-ej5zn4hs7wqb3imsgn.streamlit.app/](https://house-prices-advanced-regression-techniques-ej5zn4hs7wqb3imsgn.streamlit.app/)
- **Source des données (Kaggle) :** [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

![Aperçu visuel immobilier](static/header.png)

---

## Fonctionnalités principales

- **Analyse exploratoire des données (EDA) :** inspection des variables, distributions et relations clés avec le prix de vente sur `train.csv`.
- **Estimation interactive du prix :** saisie des caractéristiques d'un bien immobilier avec valeurs par défaut issues du jeu d'entraînement et prédiction instantanée via `house_price_pipeline.pkl`.
- **Interface illustrée :** intégration des visuels du dossier `static/` dans l'interface Streamlit (incluant des images d'origine importées depuis la compétition **Kaggle**).

---

## Structure du projet

```text
house-prices-advanced-regression-techniques/
├── app.py                        # Application principale Streamlit
├── data_description.txt          # Description officielle des variables du jeu de données
├── house_price_pipeline.pkl      # Pipeline Scikit-Learn (prétraitement + modèle entraîné)
├── requirements.txt              # Dépendances Python du projet
├── submission.ipynb              # Notebook de préparation et génération de soumission
├── tutoriel_app.ipynb            # Notebook d'exploration et construction de l'application
├── tutoriel_submission.ipynb     # Notebook tutoriel pour la soumission Kaggle
├── static/
│   ├── header.png                # Visuel d'en-tête intégré dans l'application (origine Kaggle)
│   ├── ID.jpg                    # Visuel intégré dans l'application
│   ├── kaggle_5407_media_housesbanner.png  # Bannière d'illustration intégrée dans l'application (origine Kaggle)
│   └── linkedin.png              # Icône / visuel LinkedIn intégré dans l'application
└── README.md                     # Documentation du projet
