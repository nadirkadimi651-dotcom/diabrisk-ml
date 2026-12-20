# 🩺 DiabRisk - Prédiction du Risque de Diabète

Application d'aide au dépistage du diabète basée sur une architecture bi-dataset et l'IA explicable (SHAP).

## Architecture à 2 Modes
1. **Mode Grand Public (Sans prise de sang)** : Basé sur les indicateurs de mode de vie (CDC BRFSS 2015).
2. **Mode Clinique (Avec bilan biologique)** : Basé sur les données cliniques incluant l'HbA1c et la glycémie.

## Installation et Lancement
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Équipe & Encadrement
- **Encadrant :** Pr. Youness Abouqora
- **Équipe :** Ousmane Togoï Djorkodeï, Maroua El Hassani, Hafssa Jbiha
-## 👥 Équipe du projet
- **Hafssa Jbiha** : Application web Streamlit, intégration, cadre éthique (Loi 09-08 / CNDP) et déploiement
- **Ousmane Togoï Djorkodeï** : Pipelines Machine Learning, prétraitement et validation croisée
- **Maroua El Hassani** : Analyse exploratoire (EDA), benchmarking, seuils optimaux et explicabilité SHAP
