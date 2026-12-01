"""Séance 7 — Application Streamlit : classer un patient et montrer ses voisins.
Lancer : streamlit run app.py"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# --- 1. Configuration de la page (doit être la première commande Streamlit)
st.set_page_config(page_title="KNN · expression de gènes", page_icon="🧬")
st.title("🧬 Qui sont les voisins de ce patient ?")
st.warning("Outil pédagogique sur données simulées et anonymes : ce n'est pas un outil de diagnostic.")


# --- 2. Chargement du modèle (une seule fois grâce au cache)
@st.cache_resource
def charger_modele():
    # Path(__file__).parent = le dossier où se trouve app.py : le chemin marche en local comme en ligne
    return joblib.load(Path(__file__).parent / "modele_genes.joblib")


P = charger_modele()
modele, X, y, k = P["modele"], P["X"], P["y"], P["k"]

# --- 3. Saisie : deux curseurs
st.subheader("1. Saisissez les mesures du patient")
c1, c2 = st.columns(2)
g1 = c1.slider("Expression du gène 1", 1.0, 10.0, 5.5, step=0.1)
g2 = c2.slider("Expression du gène 2", 1.0, 10.0, 5.0, step=0.1)
patient = pd.DataFrame([{"Gene One": g1, "Gene Two": g2}])   # mêmes noms de colonnes qu'à l'entraînement

# --- 4. Prédiction et voisins
st.subheader("2. Résultat du modèle")
proba = modele.predict_proba(patient)[0, 1]
_, idx = modele[-1].kneighbors(modele[0].transform(patient))   # on standardise, puis on cherche les voisins
voisins = X.iloc[idx[0]]
nb_cancers = int(y.iloc[idx[0]].sum())

st.metric("Probabilité de cancer", f"{proba:.0%}", help=f"Part des {k} voisins les plus proches atteints d'un cancer")
if proba >= 0.5:
    st.error(f"{nb_cancers} voisins sur {k} ont un cancer")
else:
    st.success(f"Seulement {nb_cancers} voisins sur {k} ont un cancer")

# --- 5. Graphique : tous les patients, les voisins entourés, le nouveau patient en étoile
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(X["Gene One"], X["Gene Two"], c=y.map({0: "#3A6EA5", 1: "#E07B2E"}), s=5, alpha=.25)
ax.scatter(voisins["Gene One"], voisins["Gene Two"], facecolors="none", edgecolors="black", s=60, label="voisins")
ax.scatter([g1], [g2], marker="*", s=350, color="black", label="patient")
ax.set_xlabel("Gène 1"); ax.set_ylabel("Gène 2"); ax.legend()
st.pyplot(fig)
plt.close(fig)
st.caption("Bleu : pas de cancer · orange : cancer. Données simulées et anonymes.")
