import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Configuration de la page
st.set_page_config(page_title="PREDICTION D'UN ABANDON SCOLAIRE POUR UN ETUDIANT", layout="centered")

# 1. Chargement du modèle et du scaler
@st.cache_resource
def load_assets():
    model = joblib.load('model_final.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_assets()

# Titre de l'application
st.title(" Système de Prédiction du Risque d'Abandon")
st.write("Saisissez les informations de l'étudiant pour évaluer le risque.")

# 2. Formulaire de saisie
with st.form("prediction_form"):
    st.subheader("Informations Académiques & Personnelles")
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input("Âge", min_value=10, max_value=30, value=18)
        gender = st.selectbox("Sexe", options=["Male", "Female"])
        average_grade = st.slider("Moyenne Générale (/20)", 0.0, 20.0, 12.0)
        study_time = st.number_input("Heures d'étude / jour", 0.0, 10.0, 2.0)

    with col2:
        absenteeism = st.slider("Taux d'absence (0 à 0.5)", 0.0, 0.5, 0.1)
        internet = st.selectbox("Accès Internet", options=["Yes", "No"])
        extra_act = st.selectbox("Activités Extrascolaires", options=["Yes", "No"])

    submit = st.form_submit_button("Analyser le risque")

# 3. Traitement des données et Prédiction
if submit:
    
    data = pd.DataFrame({
        'age': [age],
        'gender': [1 if gender == "Female" else 0],
        'average_grade': [average_grade],
        'absenteeism_rate': [absenteeism],
        'internet_access': [1 if internet == "Yes" else 0],
        'study_time_hours': [study_time],
        'extra_activities': [1 if extra_act == "Yes" else 0]
    })

    # Feature Engineering 
    data['presence_ratio'] = 1 - data['absenteeism_rate']
    data['global_score'] = (data['average_grade'] / 20) + (data['study_time_hours'] / 10)

    # Normalisation
    
    cols_to_scale = ['age', 'average_grade', 'absenteeism_rate', 'study_time_hours', 'presence_ratio', 'global_score']
    data[cols_to_scale] = scaler.transform(data[cols_to_scale])

    # Prédiction
    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    # Affichage du résultat
    st.divider()
    if prediction == 1:
        st.error(f" Risque d'abandon élevé (Probabilité : {probability:.2%})")
        st.write("Recommandation : Un suivi pédagogique est conseillé, ou une orientation vers un domaine qu'il aimes.")
    else:
        st.success(f"Risque d'abandon faible (Probabilité : {probability:.2%})")
        st.write("L'étudiant semble être sur la bonne voie.")