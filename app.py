
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Prédiction fev/fvc", page_icon="🫁")

@st.cache_resource
def load_models():
    gb_mean = joblib.load("gb_mean.joblib")
    gb_low = joblib.load("gb_low.joblib")
    gb_high = joblib.load("gb_high.joblib")
    return gb_mean, gb_low, gb_high

gb_mean, gb_low, gb_high = load_models()

st.title("🫁 Prédiction du rapport fev/fvc")
st.markdown(
    "Application de prédiction du rapport **fev/fvc** chez la femme, "
    "à partir de l'**âge** et de la **taille**, par un modèle de **Gradient Boosting**."
)

st.sidebar.header("Caractéristiques du sujet")
age = st.sidebar.slider("Âge (années)", min_value=4, max_value=95, value=30, step=1)
height = st.sidebar.slider("Taille (cm)", min_value=90, max_value=190, value=160, step=1)

if st.sidebar.button("Prédire"):
    X_new = pd.DataFrame({"age": [age], "height": [height]})
    pred = gb_mean.predict(X_new)[0]
    low = gb_low.predict(X_new)[0]
    high = gb_high.predict(X_new)[0]
    low, high = min(low, high), max(low, high)

    st.subheader("Résultat de la prédiction")
    col1, col2, col3 = st.columns(3)
    col1.metric("Borne inférieure (90%)", f"{low:.3f}")
    col2.metric("Prédiction (espérance)", f"{pred:.3f}")
    col3.metric("Borne supérieure (90%)", f"{high:.3f}")

    st.info(
        f"Pour une femme de {age} ans et {height} cm, le rapport fev/fvc prédit est "
        f"de **{pred:.3f}**, avec un intervalle de confiance à 90% de **[{low:.3f} ; {high:.3f}]**."
    )
else:
    st.write("Renseignez l'âge et la taille dans la barre latérale, puis cliquez sur *Prédire*.")

st.markdown("---")
st.caption("Modèle : Gradient Boosting (perte quantile pour les bornes 5% / 95%). Exercice IFPERA - LOMBAT.")
