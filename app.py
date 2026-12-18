import streamlit as st
from ethics import show_ethics_disclaimer
from components import render_public_form, render_clinical_form

st.set_page_config(
    page_title="DiabRisk - Dépistage du Diabète",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 DiabRisk : Évaluation du Risque de Diabète")
st.markdown("Bienvenue sur la plateforme intelligente d'aide au dépistage précoce du diabète.")

show_ethics_disclaimer()

consent = st.checkbox("J'ai lu et compris que cet outil ne constitue pas un diagnostic médical.")

if consent:
    st.divider()
    tab1, tab2 = st.tabs(["👤 Mode Grand Public (Sans prise de sang)", "🏥 Mode Clinique (Avec bilan sanguin)"])
    
    with tab1:
        st.subheader("Évaluation basée sur le mode de vie (Modèle CDC)")
        render_public_form()
        
    with tab2:
        st.subheader("Évaluation clinique avancée (HbA1c & Glycémie)")
        render_clinical_form()
else:
    st.info("Veuillez cocher la case ci-dessus pour accéder aux formulaires d'évaluation.")