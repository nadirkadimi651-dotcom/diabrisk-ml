import streamlit as st
import ethics
from components import render_public_form, render_clinical_form

st.set_page_config(
    page_title="DiabRisk - Dépistage Intelligent du Diabète",
    page_icon="🩺",
    layout="wide"
)

st.markdown("""
<style>
.main-banner {
    background: linear-gradient(135deg, #0077b6 0%, #00b4d8 100%);
    padding: 25px;
    border-radius: 12px;
    color: white;
    margin-bottom: 20px;
    box-shadow: 0 4px 12px rgba(0, 119, 182, 0.15);
}
.main-banner h1 {
    color: white !important;
    margin: 0;
    font-size: 2.1rem;
}
.main-banner p {
    color: #e0f7fa;
    margin: 8px 0 0 0;
    font-size: 1.05rem;
}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("🩺 À propos de DiabRisk")
    st.info(
        "**DiabRisk** est un outil d'aide au dépistage précoce du diabète de type 2 basé sur l'Intelligence Artificielle explicable (**SHAP**)."
    )
    st.markdown("### 📊 Nos deux modes :")
    st.markdown("- **Mode Grand Public :** Évaluation sans prise de sang via le mode de vie (*seuil d'alerte : 14.21%*).")
    st.markdown("- **Mode Clinique :** Analyse biologique avec HbA1c et glycémie (*seuil d'alerte : 21.97%*).")
    st.divider()
    st.caption("🔒 Conforme à la loi marocaine n° 09-08 (CNDP). Aucune donnée n'est enregistrée.")

st.markdown("""
<div class="main-banner">
    <h1>🩺 DiabRisk : Dépistage Intelligent du Diabète</h1>
    <p>Plateforme d'évaluation précoce du risque diabétique par Machine Learning Explicable</p>
</div>
""", unsafe_allow_html=True)

for fn_name in dir(ethics):
    if fn_name.startswith("show_"):
        getattr(ethics, fn_name)()
st.warning("🧪 **Mode démonstration :** Cette application utilise uniquement des profils simulés à des fins académiques.")

consent_fn = getattr(ethics, "get_user_consent", None)
if consent_fn and not consent_fn():
    st.warning("👆 Veuillez cocher la case ci-dessus pour accéder aux formulaires d'évaluation.")
    st.stop()

st.divider()

tab1, tab2 = st.tabs([
    "🏃 Mode Grand Public (Mode de vie)",
    "🔬 Mode Clinique (Bilan biologique)"
])

with tab1:
    st.subheader("Évaluation basée sur le mode de vie (Modèle CDC)")
    render_public_form()

with tab2:
    st.subheader("Évaluation clinique (Données biologiques)")
    render_clinical_form()
