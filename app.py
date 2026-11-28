"""
app.py — Application Streamlit (point d'entrée)
===============================================
Lancement :   streamlit run app.py

Déroulement (une seule page)
    Barre latérale : source des données, paramètres du HMM, seuils.
    1. Données                 aperçu, statistiques, choix des colonnes, bouton « Entraîner »
    2. Résultats de détection  Normal / Suspect / Anomalie, graphiques
    3. Détails                 tableau des connexions, téléchargement CSV
    4. Modèle HMM              états cachés, transitions, émissions, Viterbi, BIC
    5. Évaluation              accuracy, précision, rappel, F1, matrice de confusion
    + Explication mathématique

Liens entre les fichiers
    preprocessing/data_preprocessing.py -> chargement, nettoyage, encodage
    train.py                            -> entraînement du HMM (fit_hmm_bundle)
    models/hmm_model.py                 -> HMM gaussien, Forward, Viterbi, sauvegarde
    detection/anomaly_detection.py      -> scores -> Normal / Suspect / Anomalie
    visualization/dashboard.py          -> style + graphiques Plotly
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from detection.anomaly_detection import (LEVELS, analyze_traffic, apply_thresholds,
                                         evaluate, sequence_table, thresholds_from_bundle)
from models.hmm_model import MODEL_PATH, load_bundle, stationary_distribution
from preprocessing.data_preprocessing import (FEATURE_DESCRIPTIONS, candidate_columns,
                                              dataset_summary, default_columns,
                                              load_dataset, read_traffic_csv)
from train import TEST, fit_hmm_bundle, split_parts
from visualization import dashboard as viz

ROOT = Path(__file__).resolve().parent
LOGO = ROOT / "assets" / "logo.png"
PLOT_CFG = {"displaylogo": False}

st.set_page_config(page_title="Détection des anomalies réseau", page_icon="🛡️", layout="wide")
st.markdown(viz.CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner="Chargement de NSL-KDD…")
def load_builtin() -> pd.DataFrame:
    return load_dataset()


@st.cache_data(show_spinner="Lecture du fichier…")
def load_upload(content: bytes) -> pd.DataFrame:
    return read_traffic_csv(io.BytesIO(content))


def fmt(n: float) -> str:
    return f"{n:,.0f}".replace(",", " ")


# --------------------------------------------------------------------------- #
# Barre latérale
# --------------------------------------------------------------------------- #
with st.sidebar:
    if LOGO.exists():
        st.image(str(LOGO), width=64)
    st.header("Configuration")
    source = st.radio("Source des données", ["Dataset NSL-KDD fourni", "Importer un CSV"])
    uploaded = None
    if source == "Importer un CSV":
        uploaded = st.file_uploader("Importer un dataset CSV", type=["csv", "txt"])
    st.info("Le dataset doit être organisé en lignes (connexions) et colonnes (caractéristiques). "
            "Gardez l'ordre chronologique si possible.")

    st.header("Paramètres HMM")
    auto_k = st.checkbox("Choisir K automatiquement (BIC, 2 à 6)", value=False)
    n_states = st.slider("Nombre d'états cachés", 2, 8, 4, disabled=auto_k)
    seq_len = st.slider("Taille d'une séquence", 10, 200, 100, step=10)
    train_frac = st.slider("Partie utilisée pour l'entraînement", 0.5, 0.9, 0.8, 0.05,
                           help="Les premières lignes servent à l'entraînement, les suivantes au test. "
                                "Pour NSL-KDD fourni, le split officiel KDDTrain+ / KDDTest+ est utilisé.")
    normal_only = st.checkbox("Entraîner sur le trafic normal uniquement", value=True,
                              help="Nécessite une colonne de labels. Le HMM apprend alors ce qu'est un "
                                   "trafic normal, et tout trafic improbable est signalé.")

    st.header("Seuils de décision")
    q_s = st.slider("Seuil suspect (quantile)", 0.80, 0.995, 0.95, 0.005,
                    help="Quantile du score d'anomalie sur le trafic normal de validation.")
    q_a = st.slider("Seuil anomalie (quantile)", q_s, 0.999, max(0.99, q_s), 0.001)
    st.divider()
    load_saved = st.button("📂 Charger le modèle sauvegardé", width="stretch",
                           disabled=not MODEL_PATH.exists())

# --------------------------------------------------------------------------- #
# En-tête + données
# --------------------------------------------------------------------------- #
st.title("🛡️ Détection des anomalies réseau")
st.markdown('<div class="subtitle">Projet académique — Modèle de Markov Caché (Gaussian HMM)</div>',
            unsafe_allow_html=True)

if source == "Importer un CSV":
    if uploaded is None:
        st.warning("Importe un fichier CSV pour commencer.")
        st.markdown("""
**Datasets possibles :**
- **NSL-KDD** : `KDDTrain+.txt` ou `KDDTest+.txt` (reconnus automatiquement, même sans en-tête).
- **CIC-IDS2017** : flux réseau et types d'attaques (colonne `Label`).
- **UNSW-NB15** : caractéristiques de trafic et catégories (`label`, `attack_cat`).

Commence avec un petit extrait (quelques milliers de lignes) pour tester l'application.
""")
        st.stop()
    try:
        df = load_upload(uploaded.getvalue())
    except Exception as exc:
        st.error(f"Impossible de lire ce fichier : {exc}")
        st.stop()
    data_key = f"upload:{uploaded.name}:{uploaded.size}"
else:
    df = load_builtin()
    data_key = "nsl-kdd"

if st.session_state.get("data_key") != data_key:  # nouvelles données -> anciens résultats effacés
    st.session_state.pop("results", None)
    st.session_state.pop("bundle", None)
    st.session_state["data_key"] = data_key

st.header("1. Données")
summ = dataset_summary(df)
c = st.columns(4)
c[0].metric("Connexions (lignes)", fmt(summ["rows"]))
c[1].metric("Colonnes", summ["columns"])
c[2].metric("Valeurs manquantes", fmt(summ["missing_values"]))
c[3].metric("Labels disponibles", "Oui" if summ["has_labels"] else "Non")

numeric_all, categorical_all = candidate_columns(df)
with st.expander("Aperçu et statistiques des données"):
    st.dataframe(df.head(200), width="stretch", height=280)
    if numeric_all:
        feat = st.selectbox("Variable à visualiser", numeric_all,
                            format_func=lambda f: f"{f} — {FEATURE_DESCRIPTIONS.get(f, '')}".rstrip(" —"))
        a, b = st.columns([1.3, 1])
        a.plotly_chart(viz.fig_feature_distribution(df, feat), width="stretch", config=PLOT_CFG)
        b.dataframe(df[numeric_all].describe().T.round(3), width="stretch", height=340)

if "split" in df and set(df["split"].astype(str).unique()) >= {"train", "test"}:
    st.caption("Split officiel utilisé : **KDDTrain+ → entraînement**, **KDDTest+ → test** "
               "(connexions jamais vues pendant l'entraînement).")
else:
    st.caption(f"Les **{train_frac:.0%}** premières lignes servent à l'entraînement, "
               f"les **{1 - train_frac:.0%}** suivantes au test.")

default_num, default_cat = default_columns(df)
num_cols = st.multiselect("Colonnes numériques utilisées par le HMM", numeric_all, default=default_num)
cat_cols = st.multiselect("Colonnes catégorielles (encodage one-hot)", categorical_all, default=default_cat)

if st.button("🚀 Entraîner le HMM et analyser le trafic", type="primary", width="stretch"):
    if not num_cols:
        st.error("Choisissez au moins une colonne numérique.")
        st.stop()
    bar = st.progress(0.0, text="Entraînement du HMM (Baum-Welch)…")
    try:
        bundle, parts = fit_hmm_bundle(
            df, num_cols, cat_cols, n_states=None if auto_k else n_states, candidates=range(2, 7),
            seq_len=seq_len, train_frac=train_frac, normal_only=normal_only,
            progress=lambda p, msg: bar.progress(p, text=msg))
        bar.progress(1.0, text="Analyse du trafic (algorithmes Forward et Viterbi)…")
        results = analyze_traffic(bundle, df.reset_index(drop=True))
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    results["partie"] = parts
    st.session_state.update(bundle=bundle, results=results)
    bar.empty()
    st.success(f"Analyse terminée en {bundle['train_info']['seconds']} s. "
               "Le modèle est sauvegardé dans models/trained_model.pkl.")

if load_saved:
    bundle = load_bundle()
    missing = [col for col in bundle["preprocessor"].numeric_features if col not in df]
    if missing:
        st.error("Le modèle sauvegardé utilise des colonnes absentes de ces données : " + ", ".join(missing))
    else:
        results = analyze_traffic(bundle, df.reset_index(drop=True))
        results["partie"] = split_parts(df, train_frac)
        st.session_state.update(bundle=bundle, results=results)
        st.success("Modèle sauvegardé chargé et appliqué aux données.")

if "results" not in st.session_state:
    st.info("Réglez les paramètres puis cliquez sur **Entraîner le HMM et analyser le trafic**.")
    st.stop()

bundle = st.session_state["bundle"]
thresholds = thresholds_from_bundle(bundle, q_s, q_a)
res = apply_thresholds(st.session_state["results"], thresholds)
model = bundle["model"]

if not bundle["normal_only"]:
    st.warning("Le HMM a été entraîné sur tout le trafic d'entraînement (pas de labels ou option décochée) : "
               "les seuils supposent que ce trafic est majoritairement normal.")

# --------------------------------------------------------------------------- #
# 2. Résultats
# --------------------------------------------------------------------------- #
st.header("2. Résultats de détection")
counts = res["level"].value_counts().reindex(LEVELS, fill_value=0)
n = len(res)
cards = [("Connexions analysées", fmt(n), f"K = {bundle['n_states']} états cachés", viz.ACCENT, "")]
cards += [(lvl if lvl != "Anomalie" else "Anomalies", fmt(counts[lvl]), f"{counts[lvl] / n:.1%} du trafic",
           viz.STATUS_COLORS[lvl], viz.STATUS_ICONS[lvl]) for lvl in LEVELS]
for col, args in zip(st.columns(4), cards):
    col.markdown(viz.metric_card(*args), unsafe_allow_html=True)
st.write("")
a, b = st.columns([1, 1.5])
a.plotly_chart(viz.fig_level_pie(res), width="stretch", config=PLOT_CFG)
b.plotly_chart(viz.fig_anomaly_scatter(res, thresholds), width="stretch", config=PLOT_CFG)
a, b = st.columns(2)
a.plotly_chart(viz.fig_score_distribution(res, thresholds), width="stretch", config=PLOT_CFG)
b.plotly_chart(viz.fig_traffic_evolution(res, max(50, min(1000, n // 50))), width="stretch", config=PLOT_CFG)
st.markdown(viz.note(
    f"<b>Comment la décision est prise.</b> Score d'anomalie = −log P(oₜ | o₁…oₜ₋₁, λ), calculé par l'algorithme "
    f"Forward. Les seuils sont les quantiles <b>{q_s:.3f}</b> (suspect = {thresholds['suspect']:.2f}) et "
    f"<b>{q_a:.3f}</b> (anomalie = {thresholds['anomaly']:.2f}) de ce score sur du trafic <i>normal</i> de "
    f"validation : environ {1 - q_s:.1%} du trafic normal est donc signalé (taux de fausses alertes attendu)."),
    unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# 3. Détails
# --------------------------------------------------------------------------- #
st.header("3. Détails des connexions analysées")
f1, f2, f3 = st.columns([2, 1, 1])
levels = f1.multiselect("Niveaux affichés", LEVELS, default=["Anomalie", "Suspect"])
part_filter = f2.selectbox("Partie", ["Toutes", "test", "entraînement"])
worst_first = f3.checkbox("Les plus anormales d'abord", value=True)
view = res[res["level"].isin(levels)]
if part_filter != "Toutes":
    view = view[view["partie"] == part_filter]
if worst_first:
    view = view.sort_values("anomaly_score", ascending=False)
first = ["position", "partie", "level", "anomaly_score", "hidden_state", "state_confidence", "label", "attack_category"]
show = view.head(1000)
show = show[[c for c in first if c in show] + [c for c in show if c not in first]]
st.caption(f"{fmt(len(view))} connexions correspondent (1 000 premières affichées). "
           "`hidden_state` = état estimé par le modèle ; `label` = vérité terrain du dataset.")
st.dataframe(
    show.style.map(lambda v: f"color: {viz.STATUS_COLORS.get(v, viz.TEXT)}; font-weight: 600", subset=["level"])
    .format({"anomaly_score": "{:.2f}", "log_likelihood": "{:.2f}", "sequence_score": "{:.2f}",
             "state_confidence": "{:.2f}"}),
    width="stretch", height=360, hide_index=True)
st.download_button("⬇️ Télécharger tous les résultats (CSV)", res.to_csv(index=False).encode("utf-8"),
                   "resultats_detection_hmm.csv", "text/csv")
with st.expander("Vue par séquence (log-vraisemblance moyenne de chaque séquence)"):
    st.dataframe(sequence_table(res).sort_values("loglik_moyenne").round(3), width="stretch",
                 hide_index=True, height=300)

# --------------------------------------------------------------------------- #
# 4. Modèle HMM
# --------------------------------------------------------------------------- #
st.header("4. Modèle HMM")
info = bundle["train_info"]
c = st.columns(4)
c[0].metric("États cachés K", bundle["n_states"])
c[1].metric("Dimension des observations", len(bundle["feature_names"]))
c[2].metric("Connexions d'entraînement", fmt(info["train_connections"]))
c[3].metric("Itérations EM", f"{info['iterations']} ({'convergé' if info['converged'] else 'non convergé'})")

t1, t2, t3, t4, t5 = st.tabs(["États cachés", "Probabilités de transition", "Probabilités d'émission",
                              "Chemin de Viterbi", "Choix de K et vérification"])
with t1:
    st.markdown(viz.note("Les états cachés sont <b>appris sans labels</b> : ce sont des régimes de trafic, "
                         "<b>pas</b> les classes Normal / DoS / Probe… Leur description vient de leurs vecteurs "
                         "moyens (+ = au-dessus de la moyenne, − = en dessous)."), unsafe_allow_html=True)
    st.dataframe(bundle["state_table"], width="stretch", hide_index=True, column_config={
        "part_long_terme": st.column_config.ProgressColumn("part à long terme π∞", format="%.3f",
                                                           min_value=0, max_value=1),
        "auto_transition": st.column_config.NumberColumn("aⱼⱼ", format="%.3f"),
        "duree_moyenne": st.column_config.NumberColumn("durée moyenne 1/(1−aⱼⱼ)", format="%.2f"),
    })
    st.plotly_chart(viz.fig_emission_means(model, bundle["feature_names"]), width="stretch", config=PLOT_CFG)
with t2:
    a, b = st.columns([1.3, 1])
    a.plotly_chart(viz.fig_transition_matrix(model.transmat_), width="stretch", config=PLOT_CFG)
    with b:
        st.markdown("**Distribution initiale π et distribution stationnaire π∞** (π∞A = π∞)")
        st.dataframe(pd.DataFrame({"état": [f"S{j}" for j in range(bundle["n_states"])],
                                   "π (départ)": model.startprob_.round(3),
                                   "π∞ (long terme)": stationary_distribution(model.transmat_).round(3)}),
                     hide_index=True, width="stretch")
        gain = bundle["markov_check"]["gain_per_obs"]
        st.metric("Gain de la matrice A vs états indépendants", f"{gain:+.4f} nats / connexion")
        st.caption("Proche de 0 : les connexions consécutives sont presque indépendantes. C'est le cas de "
                   "NSL-KDD, dont les lignes sont mélangées et sans horodatage. Avec un trafic trié dans le "
                   "temps, A capterait la dynamique temporelle.")
with t3:
    st.markdown(r"Loi d'émission de l'état $j$ : $\;b_j(\mathbf o_t)=\mathcal N(\mathbf o_t;\boldsymbol\mu_j,"
                r"\operatorname{diag}(\boldsymbol\sigma_j^2))$")
    names = bundle["feature_names"]
    feat = st.selectbox("Variable", names)
    sample = bundle["preprocessor"].transform(df.sample(min(3000, len(df)), random_state=0))
    st.plotly_chart(viz.fig_emission_density(model, names, feat, sample), width="stretch", config=PLOT_CFG)
with t4:
    start = st.slider("Début de la fenêtre (connexion)", 0, max(0, n - 300), 0, step=100)
    st.plotly_chart(viz.fig_state_path(res, start, 300), width="stretch", config=PLOT_CFG)
with t5:
    if len(bundle["bic_table"]) > 1:
        a, b = st.columns([1.2, 1])
        a.plotly_chart(viz.fig_bic(bundle["bic_table"], bundle["n_states"]), width="stretch", config=PLOT_CFG)
        b.dataframe(bundle["bic_table"].round(3), hide_index=True, width="stretch")
    else:
        st.caption("K fixé manuellement. Cochez « Choisir K automatiquement (BIC) » pour comparer plusieurs K.")
    v = bundle["verification"]
    st.markdown("Nos implémentations NumPy de **Forward** et **Viterbi** (`models/hmm_model.py`) "
                "comparées à hmmlearn sur les données de validation :")
    c = st.columns(3)
    c[0].metric("log P(O|λ) — notre Forward", f"{v['forward_loglik_ours']:,.2f}")
    c[1].metric("log P(O|λ) — hmmlearn", f"{v['forward_loglik_hmmlearn']:,.2f}")
    c[2].metric("Chemins de Viterbi identiques", f"{v['viterbi_agreement']:.2%}")

# --------------------------------------------------------------------------- #
# 5. Évaluation
# --------------------------------------------------------------------------- #
st.header("5. Évaluation du modèle")
test_res = res[res["partie"] == TEST]
m = evaluate(test_res)
if m is None:
    st.info("Pas de colonne de labels (ou pas de partie test) : l'évaluation est impossible sur ces données.")
else:
    st.caption(f"Calculée sur la **partie test uniquement** ({fmt(m['n'])} connexions jamais utilisées pour "
               "l'entraînement). Les labels du dataset servent de vérité terrain.")
    c = st.columns(5)
    for col, (name, key) in zip(c, [("Accuracy", "accuracy"), ("Précision", "precision"), ("Rappel", "recall"),
                                    ("F1-score", "f1"), ("ROC-AUC", "roc_auc")]):
        col.markdown(viz.metric_card(name, f"{m[key]:.3f}"), unsafe_allow_html=True)
    st.write("")
    a, b = st.columns(2)
    a.plotly_chart(viz.fig_confusion(m["confusion_matrix"]), width="stretch", config=PLOT_CFG)
    b.plotly_chart(viz.fig_detection_by_category(m["by_category"]), width="stretch", config=PLOT_CFG)
    a, b = st.columns(2)
    a.plotly_chart(viz.fig_levels_by_category(test_res), width="stretch", config=PLOT_CFG)
    b.plotly_chart(viz.fig_state_vs_label(test_res), width="stretch", config=PLOT_CFG)
    st.markdown(viz.note(
        f"Taux de fausses alertes sur le trafic normal : <b>{m['false_positive_rate']:.1%}</b> "
        f"(objectif fixé par le seuil : ≈ {1 - q_s:.1%}). En ne gardant que « Anomalie » comme attaque : "
        f"précision <b>{m['strict_precision']:.3f}</b>, rappel <b>{m['strict_recall']:.3f}</b>. "
        "Les attaques qui changent fortement les statistiques du trafic (DoS, Probe) sont bien détectées. "
        "Les attaques R2L / U2R ressemblent à des connexions normales et sont plus difficiles à repérer."),
        unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Théorie
# --------------------------------------------------------------------------- #
with st.expander("📘 Explication mathématique du HMM"):
    st.markdown(r"""
**1. Le modèle.** Une suite d'états cachés $q_1,\dots,q_T\in\{1..K\}$ (chaîne de Markov) produit les
observations $\mathbf o_1,\dots,\mathbf o_T$ (une connexion = un vecteur). Le modèle est $\lambda=(\pi,A,B)$ :

* $\pi_i=P(q_1=i)$ : distribution initiale ;
* $a_{ij}=P(q_{t+1}=j\mid q_t=i)$ : matrice de transition, $\sum_j a_{ij}=1$ ;
* $b_j(\mathbf o)=\mathcal N(\mathbf o;\boldsymbol\mu_j,\operatorname{diag}\boldsymbol\sigma_j^2)$ : densité d'émission gaussienne.

$$P(O,Q\mid\lambda)=\pi_{q_1}b_{q_1}(\mathbf o_1)\prod_{t=2}^{T}a_{q_{t-1}q_t}\,b_{q_t}(\mathbf o_t)$$

**2. Algorithme Forward (évaluation).**
$\alpha_1(j)=\pi_jb_j(\mathbf o_1)$, $\;\alpha_t(j)=\big[\sum_i\alpha_{t-1}(i)a_{ij}\big]b_j(\mathbf o_t)$,
$\;P(O\mid\lambda)=\sum_j\alpha_T(j)$, soit un coût $O(K^2T)$ au lieu de $O(K^T)$.
Avec normalisation, $c_t=P(\mathbf o_t\mid\mathbf o_{1:t-1},\lambda)$ et $\log P(O\mid\lambda)=\sum_t\log c_t$.
**Score d'anomalie** $=-\log c_t$.

**3. Algorithme de Viterbi (décodage).**
$\delta_t(j)=\max_i[\delta_{t-1}(i)+\log a_{ij}]+\log b_j(\mathbf o_t)$, puis retour arrière : on obtient le
chemin d'états le plus probable $Q^*=\arg\max_Q P(Q\mid O,\lambda)$ (colonne `hidden_state`).
Forward **somme** sur tous les chemins ; Viterbi **maximise**.

**4. Apprentissage : Baum-Welch (EM).**
$\gamma_t(i)=\frac{\alpha_t(i)\beta_t(i)}{P(O|\lambda)}$, $\;\xi_t(i,j)=\frac{\alpha_t(i)a_{ij}b_j(\mathbf o_{t+1})\beta_{t+1}(j)}{P(O|\lambda)}$,
$\;\hat a_{ij}=\frac{\sum_t\xi_t(i,j)}{\sum_t\gamma_t(i)}$, $\;\hat{\boldsymbol\mu}_j=\frac{\sum_t\gamma_t(j)\mathbf o_t}{\sum_t\gamma_t(j)}$,
variances avec un plancher de 0,1 (évite les densités dégénérées sur les variables binaires).

**5. Choix de K : BIC** $=-2\log P(O\mid\hat\lambda)+p\log N$, avec $p=(K-1)+K(K-1)+2KD$.

**6. Détection.** Le HMM est entraîné sur du trafic **normal**. Les seuils sont des quantiles du score sur du
trafic normal de validation : score > $\tau_{0,99}$ → **Anomalie**, score > $\tau_{0,95}$ → **Suspect**,
sinon **Normal**.

**7. États cachés ≠ labels.** Les états sont estimés sans labels. Les labels du dataset servent uniquement
à choisir le trafic normal d'entraînement et à évaluer.
""")
