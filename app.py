import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import base64
import os
from PIL import Image

st.set_page_config(layout="wide", page_title="Analyse et Prédiction des Prix Immobiliers")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def project_path(*parts):
    """Construit un chemin relatif à la racine du projet."""
    return os.path.join(BASE_DIR, *parts)

# --- Fonctions de chargement (mises en cache pour la performance) ---
@st.cache_data
def load_data(file_path):
    """Charge les données depuis un fichier CSV."""
    return pd.read_csv(file_path)

@st.cache_resource
def load_pipeline(file_path):
    """Charge le pipeline de prédiction pré-entraîné."""
    try:
        return joblib.load(file_path)
    except FileNotFoundError:
        return None

@st.cache_data
def get_image_as_base64(file_path):
    """Charge une image et la convertit en chaîne Base64."""
    try:
        with open(file_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except FileNotFoundError:
        st.warning(f"Le fichier image n'a pas été trouvé : {file_path}")
        return None

# --- Chargement des données et du modèle ---
train_df = load_data(project_path('train.csv'))
pipeline = load_pipeline(project_path('house_price_pipeline.pkl'))

# --- Interface Utilisateur ---



st.title("🏠 Analyse et Prédiction des Prix Immobiliers")
st.markdown("Cette application combine une analyse exploratoire des données du célèbre jeu de données *Ames Housing* avec un outil de prédiction de prix.")
st.markdown("---")

# --- Affichage des images d'en-tête ---
try:
    header_img = Image.open(project_path('static', 'header.png'))
    st.sidebar.image(header_img, width="stretch")
except FileNotFoundError:
    st.warning("L'image 'header.png' n'a pas été trouvée.")

try:
    kaggle_banner = Image.open(project_path('static', 'kaggle_5407_media_housesbanner.png'))
    st.image(kaggle_banner, width="stretch")
except FileNotFoundError:
    st.warning("L'image 'kaggle_5407_media_housesbanner.png' n'a pas été trouvée.")

st.caption("Images importées depuis la compétition Kaggle.")

tab1, tab2 = st.tabs(["📊 Analyse des Données", "⚙️ Prédiction de Prix"])

# --- Onglet 1: Analyse des Données ---
with tab1:
    st.header("Analyse Exploratoire des Données d'Entraînement")

    # --- Graphique 1: Distribution des Prix de Vente ---
    st.subheader("Distribution du Prix de Vente (SalePrice)")
    fig_hist = px.histogram(train_df, x='SalePrice', nbins=100, title="Distribution des Prix de Vente",
                            labels={'SalePrice': 'Prix de Vente ($)'})
    fig_hist.update_layout(bargap=0.1)
    st.plotly_chart(fig_hist, width="stretch")
    st.markdown("""
    On observe que la distribution des prix est asymétrique vers la droite. La plupart des maisons se situent dans une fourchette de prix plus basse, 
    avec une longue traîne de maisons plus chères. Une transformation logarithmique de cette variable est souvent bénéfique pour les modèles de régression.
    """)

    # --- Graphique 2: Corrélation des variables numériques ---
    st.subheader("Matrice de Corrélation des Variables Numériques")
    corr = train_df.select_dtypes(include=['float64', 'int64']).corr()
    fig_heatmap = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.columns,
        colorscale='RdBu',
        zmin=-1,
        zmax=1
    ))
    fig_heatmap.update_layout(title="Corrélation entre les caractéristiques numériques", height=700)
    st.plotly_chart(fig_heatmap, width="stretch")
    st.markdown("""
    Cette carte de chaleur montre la corrélation de Pearson entre les variables. 
    - Les couleurs **rouges** indiquent une corrélation positive (quand une variable augmente, l'autre aussi).
    - Les couleurs **bleues** indiquent une corrélation négative.
    - On peut voir une forte corrélation positive entre `SalePrice` et `OverallQual`, `GrLivArea`, `GarageCars`, et `GarageArea`.
    """)

    # --- Graphiques 3 & 4 en colonnes ---
    col1, col2 = st.columns(2)

    with col1:
        # --- Graphique 3: Surface vs Prix ---
        st.subheader("Surface Habitable vs. Prix de Vente")
        fig_scatter = px.scatter(train_df, x='GrLivArea', y='SalePrice', 
                                 title="Prix en fonction de la Surface Habitable",
                                 labels={'GrLivArea': 'Surface Habitable (sq. ft)', 'SalePrice': 'Prix de Vente ($)'},
                                 trendline="ols", trendline_color_override="red")
        st.plotly_chart(fig_scatter, width="stretch")
        st.markdown("Une tendance linéaire claire montre que le prix augmente avec la surface habitable.")

    with col2:
        # --- Graphique 4: Qualité vs Prix ---
        st.subheader("Qualité Générale vs. Prix de Vente")
        fig_box = px.box(train_df, x='OverallQual', y='SalePrice',
                         title="Distribution des Prix par Qualité Générale",
                         labels={'OverallQual': 'Qualité Générale (1-10)', 'SalePrice': 'Prix de Vente ($)'})
        st.plotly_chart(fig_box, width="stretch")
        st.markdown("La qualité générale est un excellent prédicteur. Le prix médian augmente de manière significative à chaque niveau de qualité.")

# --- Onglet 2: Prédiction de Prix ---
with tab2:
    st.header("Prédiction du Prix d'une Maison")

    if pipeline is None:
        st.error("Le fichier du modèle `house_price_pipeline.pkl` n'a pas été trouvé. Veuillez exécuter le notebook de training pour le générer.")
    else:
        st.sidebar.header("Caractéristiques de la maison")

        def user_input_features():
            # Nous utilisons un sous-ensemble de features pour la simplicité de l'interface
            overall_qual = st.sidebar.slider('Qualité Générale (OverallQual)', 1, 10, 7)
            gr_liv_area = st.sidebar.number_input('Surface habitable (GrLivArea)', min_value=500, max_value=5000, value=1700)
            year_built = st.sidebar.slider('Année de construction (YearBuilt)', 1870, 2024, 2005)
            total_bsmt_sf = st.sidebar.number_input('Surface totale du sous-sol (TotalBsmtSF)', min_value=0, max_value=6000, value=1000)
            garage_cars = st.sidebar.slider('Capacité du garage (en voitures)', 0, 5, 2)
            full_bath = st.sidebar.slider('Nombre de salles de bain complètes (FullBath)', 0, 4, 2)
            
            # Utiliser les options uniques du DataFrame d'entraînement pour être exhaustif
            neighborhood_options = sorted(train_df['Neighborhood'].unique())
            neighborhood = st.sidebar.selectbox('Quartier (Neighborhood)', neighborhood_options, index=neighborhood_options.index('CollgCr'))

            bldg_type_options = sorted(train_df['BldgType'].unique())
            bldg_type = st.sidebar.selectbox("Type d'habitation (BldgType)", bldg_type_options)

            # Dictionnaire avec les entrées de l'utilisateur
            user_data = {
                'OverallQual': overall_qual,
                'GrLivArea': gr_liv_area,
                'YearBuilt': year_built,
                'TotalBsmtSF': total_bsmt_sf,
                'GarageCars': garage_cars,
                'FullBath': full_bath,
                'Neighborhood': neighborhood,
                'BldgType': bldg_type
            }
            
            # Construire une seule ligne avec les valeurs par défaut plausibles.
            feature_columns = train_df.drop('SalePrice', axis=1).columns
            row = {}

            for col in feature_columns:
                if pd.api.types.is_numeric_dtype(train_df[col]):
                    median = train_df[col].median()
                    if pd.api.types.is_integer_dtype(train_df[col]):
                        median = int(round(float(median)))
                    row[col] = median
                else:
                    modes = train_df[col].mode()
                    row[col] = modes[0] if not modes.empty else ''

            # Remplacer les valeurs saisies par l'utilisateur.
            row.update(user_data)

            # Créer une DataFrame avec exactement la structure du pipeline.
            features_df = pd.DataFrame([row], columns=feature_columns)

            return features_df

        input_df = user_input_features()

        st.subheader("Caractéristiques saisies pour la prédiction :")
        # On affiche seulement les colonnes que l'utilisateur a remplies
        st.dataframe(input_df[['OverallQual', 'GrLivArea', 'YearBuilt', 'TotalBsmtSF', 'GarageCars', 'FullBath', 'Neighborhood', 'BldgType']].style.format(precision=0))

        # Prédiction et affichage du résultat
        if st.sidebar.button('Prédire le prix'):
            with st.spinner('Calcul en cours...'):
                prediction = pipeline.predict(input_df)
                
                st.subheader("Résultat de la Prédiction")
                st.success(f"Le prix de vente estimé de la maison est de : **${prediction[0]:,.2f}**")

st.sidebar.markdown("---")
st.sidebar.info("Application développée avec Streamlit et Plotly. Le modèle de prédiction des prix est un pipeline Scikit-Learn.")
st.sidebar.markdown("---")

# --- Section Auteur ---
id_photo_b64 = get_image_as_base64(project_path('static', 'ID.jpg'))
linkedin_icon_b64 = get_image_as_base64(project_path('static', 'linkedin.png'))

if id_photo_b64 and linkedin_icon_b64:
    st.sidebar.markdown("### 💻 Développé par")
    st.sidebar.markdown(f'''
    <style>
        .libutton {{
          display: flex;
          flex-direction: column;
          justify-content: center;
          align-items: center;
          padding: 7px;
          text-align: center;
          outline: none;
          text-decoration: none !important;
          color: #ffffff !important;
          width: 200px;
          height: 32px;
          border-radius: 16px;
          background-color: #0A66C2;
          font-family: "SF Pro Text", Helvetica, sans-serif;
        }}
    </style>
    <div style="display: flex; align-items: center; margin-bottom: 12px;">
        <img src="data:image/jpg;base64,{id_photo_b64}" alt="ID Photo" style="width: 70px; height: 70px; border-radius: 50%; margin-right: 15px; object-fit: cover;">
        <a href="https://www.linkedin.com/in/sofiane-chehboune-5b243766/" target="_blank" style="display: inline-block; text-decoration: none; background-color: #0077B5; color: white; padding: 8px 12px; border-radius: 4px; font-weight: bold;">
            <img src="data:image/png;base64,{linkedin_icon_b64}" alt="LinkedIn Logo" style="height: 20px; vertical-align: middle; margin-right: 8px;">
            Sofiane Chehboune
        </a>
    </div>
    <a class="libutton" href="https://www.linkedin.com/comm/mynetwork/discovery-see-all?usecase=PEOPLE_FOLLOWS&followMember=sofiane-chehboune-5b243766" target="_blank" style="margin-top: 10px;">Follow on LinkedIn</a>
    ''', unsafe_allow_html=True)
