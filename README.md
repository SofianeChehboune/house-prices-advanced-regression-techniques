# Analyse et prédiction des prix immobiliers

Application Streamlit basée sur le jeu de données Ames Housing. Elle propose une analyse exploratoire des données et une estimation du prix de vente à partir d'un pipeline Scikit-Learn entraîné.

## Exécution locale

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Déploiement sur Streamlit Community Cloud

1. Créez un dépôt GitHub et poussez tous les fichiers nécessaires : `app.py`, `requirements.txt`, `train.csv`, `house_price_pipeline.pkl` et le dossier `static`.
2. Sur [share.streamlit.io](https://share.streamlit.io), cliquez sur **Create app**.
3. Sélectionnez le dépôt GitHub.
4. Configurez :
   - Branch : `main`
   - Main file path : `app.py`
   - Python version : 3.11 ou 3.12
5. Cliquez sur **Deploy**.

## Données et modèle

- `train.csv` : données utilisées pour l'analyse et les valeurs par défaut des caractéristiques.
- `house_price_pipeline.pkl` : pipeline de prédiction chargé par l'application.
- `static/` : images affichées dans l'interface.

## Dépendances

Les dépendances Python sont déclarées dans `requirements.txt`.
