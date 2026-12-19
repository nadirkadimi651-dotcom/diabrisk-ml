import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Trick pour compatibilité avec les fichiers joblib de Maroua qui cherchent 'src.explain'
import explain
sys.modules["src"] = type(sys)("src")
sys.modules["src.explain"] = explain

CDC_MODEL_PATH = BASE_DIR / "cdc_screening_pipeline.joblib"
CLINICAL_MODEL_PATH = BASE_DIR / "clinical_pipeline.joblib"
CDC_EXP_PATH = BASE_DIR / "cdc_shap_explainer.joblib"
CLINICAL_EXP_PATH = BASE_DIR / "clinical_shap_explainer.joblib"

@st.cache_resource
def load_artifact(path):
    if path.exists():
        return joblib.load(path)
    return None

def show_risk_gauge(risk_percentage, threshold_pct, mode_name):
    if risk_percentage < threshold_pct:
        color = "#2ecc71"
        level = f"Risque Faible (< seuil {threshold_pct}%)"
    elif risk_percentage < 50:
        color = "#f39c12"
        level = f"Risque Modéré (≥ seuil {threshold_pct}%)"
    else:
        color = "#e74c3c"
        level = f"Risque Élevé (≥ seuil {threshold_pct}%)"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_percentage,
        number={'suffix': "%", 'font': {'size': 40}},
        title={'text': f"Score de Risque ({mode_name})<br><span style='font-size:16px;color:{color}'><b>{level}</b></span>"},
        gauge={
            'axis': {'range': list((0, 100))},
            'bar': {'color': color},
            'threshold': {'line': {'color': "black", 'width': 3}, 'thickness': 0.8, 'value': threshold_pct},
            'steps': [
                {'range': list((0, threshold_pct)), 'color': "rgba(46, 204, 113, 0.2)"},
                {'range': list((threshold_pct, 50)), 'color': "rgba(243, 156, 18, 0.2)"},
                {'range': list((50, 100)), 'color': "rgba(231, 76, 60, 0.2)"}
            ]
        }
    ))
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=60, b=20))
    st.plotly_chart(fig, use_container_width=True)

    if risk_percentage >= threshold_pct:
        st.warning(f"⚠️ **Alerte Dépistage :** Le score ({risk_percentage}%) dépasse le seuil recommandé ({threshold_pct}%). Un contrôle médical est conseillé.")
    else:
        st.success(f"✅ **Profil Rassurant :** Le score ({risk_percentage}%) est inférieur au seuil d'alerte ({threshold_pct}%).")

def show_shap_explanation(contribs_df):
    st.markdown("#### 🔍 Facteurs explicatifs principaux (Analyse SHAP)")
    st.caption("Les barres rouges augmentent le risque calculé, tandis que les barres vertes le réduisent.")
    
    df_plot = contribs_df.iloc[::-1].copy()
    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in df_plot["shap"]]
    labels = [f"{row['label']} ({row['value']})" for _, row in df_plot.iterrows()]
    
    fig = go.Figure(go.Bar(
        x=df_plot["shap"] * 100,
        y=labels,
        orientation="h",
        marker_color=colors,
        text=[f"{v*100:+.1f}%" for v in df_plot["shap"]],
        textposition="outside"
    ))
    fig.update_layout(
        xaxis_title="Impact sur la probabilité de risque (en points %)",
        height=320,
        margin=dict(l=10, r=40, t=20, b=30)
    )
    st.plotly_chart(fig, use_container_width=True)

def render_public_form():
    st.markdown("Remplissez les informations sur votre mode de vie (Modèle CDC - Seuil d'alerte : **14.2%**) :")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        high_bp = st.selectbox("Hypertension artérielle ?", ["Non", "Oui"])
        high_chol = st.selectbox("Cholestérol élevé ?", ["Non", "Oui"])
        chol_check = st.selectbox("Contrôle cholestérol (5 ans) ?", ["Oui", "Non"])
        bmi = st.number_input("IMC / BMI", min_value=10.0, max_value=60.0, value=25.0)
        smoker = st.selectbox("Fumeur (100+ cigarettes) ?", ["Non", "Oui"])
        stroke = st.selectbox("Antécédent d'AVC ?", ["Non", "Oui"])
        heart = st.selectbox("Maladie cardiaque / Infarctus ?", ["Non", "Oui"])

    with col2:
        phys_act = st.selectbox("Activité physique régulière ?", ["Oui", "Non"])
        fruits = st.selectbox("Consommation de fruits (1+/jour) ?", ["Oui", "Non"])
        veggies = st.selectbox("Consommation de légumes (1+/jour) ?", ["Oui", "Non"])
        alcohol = st.selectbox("Consommation élevée d'alcool ?", ["Non", "Oui"])
        healthcare = st.selectbox("Couverture médicale ?", ["Oui", "Non"])
        no_doc = st.selectbox("Renoncement soins (coût) ?", ["Non", "Oui"])
        diff_walk = st.selectbox("Difficulté à marcher ?", ["Non", "Oui"])

    with col3:
        gen_hlth = st.slider("Santé générale (1=Excellent, 5=Mauvais)", 1, 5, 3)
        ment_hlth = st.slider("Jours mauvaise santé mentale (30j)", 0, 30, 0)
        phys_hlth = st.slider("Jours mauvaise santé physique (30j)", 0, 30, 0)
        sex = st.selectbox("Sexe", ["Femme", "Homme"])
        age_cat = st.slider("Tranche d'âge CDC (1=18-24 ans ... 13=80+ ans)", 1, 13, 5)
              edu_options = {
            "Je ne sais pas": 4,
            "1 - Jamais scolarisé / Maternelle": 1,
            "2 - Primaire (1 à 8 ans)": 2,
            "3 - Collège / Lycée non achevé": 3,
            "4 - Baccalauréat / Diplôme secondaire": 4,
            "5 - Études supérieures (1 à 3 ans)": 5,
            "6 - Diplôme universitaire (Bac+4 et plus)": 6
        }
        edu_label = st.selectbox("Niveau d'éducation", list(edu_options.keys()), index=0)
        education = edu_options[edu_label]

        inc_options = {
            "Je ne sais pas": 5,
            "1 - Moins de 10 000 $/an": 1,
            "2 - 10 000 $ à 15 000 $/an": 2,
            "3 - 15 000 $ à 20 000 $/an": 3,
            "4 - 20 000 $ à 25 000 $/an": 4,
            "5 - 25 000 $ à 35 000 $/an": 5,
            "6 - 35 000 $ à 50 000 $/an": 6,
            "7 - 50 000 $ à 75 000 $/an": 7,
            "8 - 75 000 $ et plus": 8
        }
        inc_label = st.selectbox("Niveau de revenu annuel", list(inc_options.keys()), index=0)
        income = inc_options[inc_label]

    if st.button("🔍 Évaluer mon risque (Modèle CDC)", type="primary"):
        model = load_artifact(CDC_MODEL_PATH)
        if model is None:
            st.error("❌ Modèle introuvable : 'cdc_screening_pipeline.joblib'.")
            return

        input_data = pd.DataFrame(dict(
            HighBP=list((1 if high_bp == "Oui" else 0,)),
            HighChol=list((1 if high_chol == "Oui" else 0,)),
            CholCheck=list((1 if chol_check == "Oui" else 0,)),
            BMI=list((bmi,)),
            Smoker=list((1 if smoker == "Oui" else 0,)),
            Stroke=list((1 if stroke == "Oui" else 0,)),
            HeartDiseaseorAttack=list((1 if heart == "Oui" else 0,)),
            PhysActivity=list((1 if phys_act == "Oui" else 0,)),
            Fruits=list((1 if fruits == "Oui" else 0,)),
            Veggies=list((1 if veggies == "Oui" else 0,)),
            HvyAlcoholConsump=list((1 if alcohol == "Oui" else 0,)),
            AnyHealthcare=list((1 if healthcare == "Oui" else 0,)),
            NoDocbcCost=list((1 if no_doc == "Oui" else 0,)),
            GenHlth=list((gen_hlth,)),
            MentHlth=list((ment_hlth,)),
            PhysHlth=list((phys_hlth,)),
            DiffWalk=list((1 if diff_walk == "Oui" else 0,)),
            Sex=list((1 if sex == "Homme" else 0,)),
            Age=list((age_cat,)),
            Education=list((education,)),
            Income=list((income,))
        ))
        
        explainer = load_artifact(CDC_EXP_PATH)
        if explainer is not None:
            with st.spinner("Calcul du score et des facteurs explicatifs SHAP..."):
                proba, contribs = explainer.explain_one(input_data, top_k=6)
                show_risk_gauge(round(proba * 100, 1), 14.2, "Mode Grand Public - IA CDC")
                show_shap_explanation(contribs)
        else:
            proba = model.predict_proba(input_data)[0, 1] * 100
            show_risk_gauge(round(proba, 1), 14.2, "Mode Grand Public - IA CDC")

def render_clinical_form():
    st.markdown("Remplissez les résultats du bilan biologique (Modèle Clinique - Seuil d'alerte : **22.0%**) :")
    col1, col2 = st.columns(2)
    
    with col1:
        gender = st.selectbox("Sexe", ["Female", "Male", "Other"])
        age = st.number_input("Âge du patient (ans)", min_value=1, max_value=120, value=45)
        hypertension = st.selectbox("Antécédents d'hypertension ?", ["Non", "Oui"])
        heart_disease = st.selectbox("Maladie cardiaque ?", ["Non", "Oui"])
        
    with col2:
        smoking = st.selectbox("Tabagisme", ["never", "former", "current", "ever", "not current", "No Info"])
        bmi = st.number_input("IMC / BMI", min_value=10.0, max_value=60.0, value=27.5)
        hba1c = st.number_input("Taux d'HbA1c (%)", min_value=3.0, max_value=15.0, value=5.7, step=0.1)
        glucose = st.number_input("Glycémie à jeun (mg/dL)", min_value=50, max_value=400, value=100)
        
    if st.button("🩺 Analyser le profil clinique (Modèle Clinique)", type="primary"):
        model = load_artifact(CLINICAL_MODEL_PATH)
        if model is None:
            st.error("❌ Modèle introuvable : 'clinical_pipeline.joblib'.")
            return

        input_data = pd.DataFrame(dict(
            gender=list((gender,)),
            age=list((age,)),
            hypertension=list((1 if hypertension == "Oui" else 0,)),
            heart_disease=list((1 if heart_disease == "Oui" else 0,)),
            smoking_history=list((smoking,)),
            bmi=list((bmi,)),
            HbA1c_level=list((hba1c,)),
            blood_glucose_level=list((glucose,))
        ))

        explainer = load_artifact(CLINICAL_EXP_PATH)
        if explainer is not None:
            with st.spinner("Calcul du score et des facteurs explicatifs SHAP..."):
                proba, contribs = explainer.explain_one(input_data, top_k=6)
                show_risk_gauge(round(proba * 100, 1), 22.0, "Mode Clinique - IA Clinique")
                show_shap_explanation(contribs)
        else:
            proba = model.predict_proba(input_data)[0, 1] * 100
            show_risk_gauge(round(proba, 1), 22.0, "Mode Clinique - IA Clinique")
