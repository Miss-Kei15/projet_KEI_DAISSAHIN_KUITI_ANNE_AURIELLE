import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Configuration de la page
st.set_page_config(
    page_title="Prédiction Abandon Scolaire",
    layout="wide"
)

# Chargement des modèles
@st.cache_resource
def load_assets():
    model = joblib.load('model_final.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_assets()


# Sidebar
st.sidebar.title("À propos")
st.sidebar.info(
    "Cette application permet de prédire le risque d'abandon scolaire "
    "avec un modèle de Machine Learning."
)
# Titre principal
st.title("Système de Prédiction du Risque d'Abandon")
st.write("Remplissez les informations pour analyser le profil de l'étudiant.")

st.markdown("""
<style>
.big-title {
    font-size:30px !important;
    font-weight:700;
    color:#2E86C1;
}
.card {
    padding:20px;
    border-radius:10px;
    background-color:#f5f5f5;
    box-shadow: 0px 2px 6px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

# ---------------- FORMULAIRE ----------------
with st.form("prediction_form"):
    st.subheader("Informations Académiques et Personnelles")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Âge", 10, 30, 18)
        gender = st.selectbox("Sexe", ["Male", "Female"])
        average_grade = st.slider("Moyenne Générale (/20)", 0.0, 20.0, 12.0)
        study_time = st.number_input("Heures d'étude par jour", 0.0, 10.0, 2.0)

    with col2:
        absenteeism = st.slider("Taux d'absence", 0.0, 0.5, 0.1)
        internet = st.selectbox("Accès Internet", ["Yes", "No"])
        extra_act = st.selectbox("Activités Extrascolaires", ["Yes", "No"])

    submit = st.form_submit_button("Analyser")

# ---------------- PRÉDICTION ----------------
if submit:

    # Barre de progression
    progress = st.progress(0)
    for i in range(100):
        progress.progress(i + 1)

    # DataFrame
    data = pd.DataFrame({
        'age': [age],
        'gender': [1 if gender == "Female" else 0],
        'average_grade': [average_grade],
        'absenteeism_rate': [absenteeism],
        'internet_access': [1 if internet == "Yes" else 0],
        'study_time_hours': [study_time],
        'extra_activities': [1 if extra_act == "Yes" else 0]
    })

    # Feature engineering
    data['presence_ratio'] = 1 - data['absenteeism_rate']
    data['global_score'] = (data['average_grade'] / 20) + (data['study_time_hours'] / 10)

    # Normalisation
    cols_to_scale = [
        'age', 'average_grade', 'absenteeism_rate',
        'study_time_hours', 'presence_ratio', 'global_score'
    ]
    data[cols_to_scale] = scaler.transform(data[cols_to_scale])

    # Prédiction
    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    st.divider()

 # ---------------- TABS ----------------
    tab1, tab2, tab3 = st.tabs([" Résultat", "Analyse visuelle", "Données"])

    with tab1:
        st.markdown('<div class="card">', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

    # -------- TEXTE RESULTAT --------
    with col1:
        if prediction == 1:
            st.error(f" Risque élevé : {probability:.2%}")
            st.write(" **Suivi pédagogique recommandé**")
        else:
            st.success(f" Risque faible : {probability:.2%}")
            st.write(" **L'étudiant est sur la bonne voie**")

        st.progress(probability)

    # -------- JAUGE --------
    with col2:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            title={'text': "Niveau de risque (%)"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "red" if probability > 0.5 else "green"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgreen"},
                    {'range': [50, 100], 'color': "salmon"}
                ],
            }
        ))

        st.plotly_chart(fig_gauge, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # -------- TAB 2 : ANALYSE --------
    with tab2:
        st.subheader(" Analyse visuelle du profil")

        col1, col2 = st.columns(2)

   

    # -------- Graphique 2 : Profil étudiant --------
    with col2:
        profile_data = pd.DataFrame({
            "Indicateur": [
                "Moyenne",
                "Temps d'étude",
                "Présence"
            ],
            "Valeur": [
                average_grade,
                study_time,
                (1 - absenteeism) * 20
            ]
        })

        fig_bar = px.bar(
            profile_data,
            x="Indicateur",
            y="Valeur",
            color="Indicateur",
            title="Profil académique"
        )

        st.plotly_chart(fig_bar, use_container_width=True)

    # -------- Graphique 3 : Radar --------
    st.subheader("Radar du profil")

    radar = go.Figure()

    radar.add_trace(go.Scatterpolar(
        r=[
            average_grade,
            study_time * 2,
            (1 - absenteeism) * 20,
            20 if internet == "Yes" else 5,
            20 if extra_act == "Yes" else 5
        ],
        theta=[
            "Moyenne",
            "Travail",
            "Présence",
            "Internet",
            "Activités"
        ],
        fill='toself'
    ))

    radar.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 20])
        ),
        showlegend=False
    )

    st.plotly_chart(radar, use_container_width=True)

    # -------- TAB 3 : DONNÉES --------
    with tab3:
        st.subheader("Données de l'étudiant")

    st.write("###  Données saisies")
    input_data = pd.DataFrame({
        "Âge": [age],
        "Sexe": [gender],
        "Moyenne": [average_grade],
        "Temps d'étude": [study_time],
        "Taux d'absence": [absenteeism],
        "Internet": [internet],
        "Activités": [extra_act]
    })
    st.dataframe(input_data, use_container_width=True)

    st.write("### Données transformées (modèle)")
    st.dataframe(data, use_container_width=True)
