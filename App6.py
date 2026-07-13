import streamlit as st
import pandas as pd 
import numpy as np 
import joblib  # Remplacement de pickle par joblib

# Utilisation du nouveau système de cache de Streamlit pour les données
@st.cache_data
def load_data():
    # Chargement du fichier Excel
    df = pd.read_excel(r"D:\FORMATIONS\PYTHON\Data Science\Dataset\titanicExcel.xlsx")
    
    # CORRECTION PYARROW : Conversion des colonnes mixtes en chaînes de caractères (String)
    if 'boat' in df.columns:
        df['boat'] = df['boat'].astype(str)
    if 'home.dest' in df.columns:
        df['home.dest'] = df['home.dest'].astype(str)
        
    return df

# Configuration de la barre latérale
app_mode = st.sidebar.selectbox("Sélectionner la page", ["Home", "Prediction"])

# ================= PAGE ACCUEIL =================
if app_mode == "Home":
    st.title("Chargement de la prédiction")
    st.write("L'App réalisée par : Kabuya Macky ")
    
    st.markdown("### Aperçu du Dataset Titanic")
    
    try:
        df = load_data()
        st.write(df.head())
        st.write(df.describe())

        st.markdown("### Graphique : Âge vs SibSp (20 premières lignes)")
        # Sélection des colonnes et affichage
        chart_data = df[["age", "sibsp"]].head(20)
        st.bar_chart(chart_data)
        
    except Exception as e:
        st.error(f"Erreur lors du chargement du fichier Excel : {e}")

# ================= PAGE PRÉDICTION =================
elif app_mode == "Prediction":
    st.title("Interface de Prédiction Titanic")
    st.markdown("Remplissez les informations ci-dessous pour prédire la survie du passager :")

    # Création du formulaire avec des colonnes réadaptées (4 caractéristiques au total)
    col1, col2 = st.columns(2)

    with col1:
        sex = st.selectbox("Sexe", ["Masculin", "Féminin"])
        age = st.slider("Âge", 0, 100, 25)

    with col2:
        pclass = st.selectbox("Classe du passager", [1, 2, 3], help="1 = Première, 2 = Deuxième, 3 = Troisième")
        fare = st.number_input("Prix du billet (Fare)", min_value=0.0, value=32.0)

    st.markdown("---")
    
    # Bouton pour lancer la prédiction
    if st.button("Lancer la prédiction"):
        # Transformation du Sexe en numérique (0 pour homme, 1 pour femme) comme dans le notebook
        gender = 0 if sex == "Masculin" else 1
        
        # Création du tableau numpy aligné sur X_train : ['pclass', 'sex', 'age', 'fare']
        input_data = np.array([[pclass, gender, age, fare]])
        
        st.info("Données envoyées au modèle :")
        st.write(input_data)
        
        try:
            # Chargement sécurisé avec joblib (plus besoin de "with open")
            model = joblib.load("titanic_predictor.joblib")
            
            # Calcul de la prédiction
            prediction = model.predict(input_data)
            
            # Affichage personnalisé du résultat
            st.markdown("### Résultat de la prédiction :")
            if prediction[0] == 1:
                st.success("Le passager aurait probablement SURVÉCU. ✅")
            else:
                st.error("Le passager n'aurait probablement PAS SURVÉCU. ❌")
                
        except FileNotFoundError:
            st.error("Erreur : Le fichier 'titanic_predictor.joblib' est introuvable. Placez le fichier généré par votre notebook dans le même dossier que ce script.")
        except Exception as e:
            st.error(f"Une erreur est survenue lors de la prédiction : {e}")