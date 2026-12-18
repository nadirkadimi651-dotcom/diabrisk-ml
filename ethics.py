import streamlit as st

def show_ethics_disclaimer():
    st.warning(
        "⚠️ **Avertissement Médical (Non-Diagnostic) :** "
        "DiabRisk est un outil d'aide au dépistage basé sur l'intelligence artificielle. "
        "Les résultats fournis sont purement indicatifs et ne remplacent en aucun cas "
        "l'avis, le diagnostic ou la prescription d'un professionnel de santé."
    )
    
    with st.expander("🔒 Protection des données personnelles (Loi n° 09-08 - CNDP)"):
        st.info(
            "Conformément à la loi marocaine n° 09-08 relative à la protection des personnes "
            "physiques à l'égard du traitement des données à caractère personnel : "
            "aucune donnée médicale ou personnelle saisie dans cette application n'est "
            "enregistrée, stockée ou partagée. Toutes les analyses sont effectuées en temps réel "
            "et effacées dès la fermeture de la session."
        )