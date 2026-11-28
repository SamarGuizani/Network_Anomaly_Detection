"""
app.py - Streamlit entry point
==============================
Run with:   streamlit run app.py

Pages (sidebar navigation)
    Dashboard          overview of the analyzed traffic
    Dataset            choose / upload data, statistics, preprocessing
    HMM Model          hidden states, transition & emission probabilities,
                       BIC model selection, retraining
    Anomaly Detection  scores, thresholds, Viterbi path, results table
    Evaluation         accuracy / precision / recall / F1 / confusion matrix
    Theory             the mathematics of the HMM used in this project

How the files connect
    preprocessing/data_preprocessing.py  -> load + clean + encode data
    models/hmm_model.py                  -> Gaussian HMM, Forward, Viterbi
    detection/anomaly_detection.py       -> scores -> Normal/Suspicious/Anomalous
    visualization/dashboard.py           -> theme + Plotly figures
    train.py                             -> full training pipeline
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from detection.anomaly_detection import (LEVELS, analyze_traffic, evaluate,
                                         sequence_table, thresholds_from_bundle)
from models.hmm_model import MODEL_PATH, load_bundle, stationary_distribution
from preprocessing.data_preprocessing import (CATEGORICAL_FEATURES, FEATURE_DESCRIPTIONS,
                                              LOG_FEATURES, NUMERIC_FEATURES,
                                              dataset_summary, load_dataset,
                                              read_traffic_csv)
from visualization import dashboard as viz

ROOT = Path(__file__).resolve().parent
LOGO = ROOT / "assets" / "logo.png"

st.set_page_config(page_title="HMM Network Anomaly Detection", page_icon="🛡️", layout="wide")
st.markdown(viz.CSS, unsafe_allow_html=True)
PLOT_CFG = {"displaylogo": False}


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Loading NSL-KDD ...")
def load_full_dataset() -> pd.DataFrame:
    return load_dataset()


@st.cache_resource(show_spinner="Loading trained HMM ...")
def get_bundle(model_mtime: float):
    return load_bundle()


@st.cache_data(show_spinner="Running Forward and Viterbi algorithms ...", max_entries=6)
def run_analysis(_bundle, model_mtime: float, data_key: str, _df: pd.DataFrame,
                 s_pct: float, a_pct: float) -> tuple[pd.DataFrame, dict]:
    thresholds = thresholds_from_bundle(_bundle, s_pct, a_pct)
    return analyze_traffic(_bundle, _df, thresholds), thresholds


def model_mtime() -> float:
    return MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0


def fmt(n: float) -> str:
    return f"{n:,.0f}"


def train_now(**kwargs) -> None:
    from train import run_training  # imported lazily: only needed for training
    bar = st.progress(0.0, text="Training HMM (Baum-Welch) ...")
    run_training(progress=lambda p, msg: bar.progress(p, text=msg), **kwargs)
    get_bundle.clear()
    run_analysis.clear()
    st.success("Model trained and saved to models/trained_model.pkl")
    st.rerun()


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    if LOGO.exists():
        st.image(str(LOGO), width=72)
    st.markdown("### HMM Anomaly Detector")
    st.caption("Probability Modeling project · NSL-KDD")
    page = st.radio("Navigation", ["🏠 Dashboard", "📂 Dataset", "🧠 HMM Model",
                                   "🚨 Anomaly Detection", "📈 Evaluation", "📘 Theory"],
                    label_visibility="collapsed")
    st.divider()
    st.markdown("**Decision thresholds**")
    st.caption("Percentiles of the score on held-out *normal* traffic.")
    s_pct = st.slider("Suspicious below percentile", 1.0, 20.0, 5.0, 0.5)
    a_pct = st.slider("Anomalous below percentile", 0.1, s_pct, min(1.0, s_pct), 0.1)

bundle = get_bundle(model_mtime())
full_df = load_full_dataset()

if "data_key" not in st.session_state:
    st.session_state.data_key = "KDDTest+ (unseen test split)"
    st.session_state.df = full_df[full_df["split"] == "test"].reset_index(drop=True)
df: pd.DataFrame = st.session_state.df
data_key: str = st.session_state.data_key

with st.sidebar:
    st.divider()
    st.markdown(f"**Data:** {data_key}  \n{fmt(len(df))} connections")
    if bundle:
        st.markdown(f"**Model:** Gaussian HMM, K = {bundle['n_states']} states")
    else:
        st.warning("No trained model yet.")

results, thresholds = (None, None)
if bundle is not None:
    results, thresholds = run_analysis(bundle, model_mtime(), data_key, df, s_pct, a_pct)


def need_model() -> bool:
    """Show a train button when no model exists. Returns True if missing."""
    if bundle is not None:
        return False
    st.info("No trained model found. Train it once (about 40 s), or run `python train.py`.")
    if st.button("Train the HMM now", type="primary"):
        train_now()
    return True


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_dashboard():
    st.markdown(viz.hero("🛡️ Network Anomaly Detection with Hidden Markov Models",
                         "A Gaussian HMM learns the probability law of normal traffic; "
                         "connections that are improbable under it are flagged."),
                unsafe_allow_html=True)
    if need_model():
        return
    counts = results["level"].value_counts().reindex(LEVELS, fill_value=0)
    n = len(results)
    cols = st.columns(4)
    cards = [("Analyzed connections", fmt(n), data_key, viz.ACCENT, "◉")] + [
        (f"{lvl} traffic", fmt(counts[lvl]), f"{counts[lvl] / n:.1%} of connections",
         viz.STATUS_COLORS[lvl], viz.STATUS_ICONS[lvl]) for lvl in LEVELS]
    for col, (t, v, s, c, i) in zip(cols, cards):
        col.markdown(viz.metric_card(t, v, s, c, i), unsafe_allow_html=True)
    st.write("")
    c1, c2 = st.columns([1, 1.25])
    c1.plotly_chart(viz.fig_level_donut(results), width="stretch", config=PLOT_CFG)
    c2.plotly_chart(viz.fig_levels_by_category(results), width="stretch", config=PLOT_CFG)
    window = max(50, min(500, n // 40))
    st.plotly_chart(viz.fig_traffic_evolution(results, window), width="stretch", config=PLOT_CFG)
    m = evaluate(results)
    if m:
        st.markdown(viz.note(
            f"Against the dataset labels: precision <b>{m['precision']:.1%}</b>, recall "
            f"<b>{m['recall']:.1%}</b>, F1 <b>{m['f1']:.3f}</b>, ROC-AUC <b>{m['roc_auc']:.3f}</b>. "
            "Labels are used only for this comparison, never by the model."), unsafe_allow_html=True)


def page_dataset():
    st.markdown(viz.hero("📂 Dataset management",
                         "NSL-KDD: 41 features per connection + label. Upload your own CSV in the same format."),
                unsafe_allow_html=True)
    sources = ["KDDTest+ (unseen test split)", "KDDTrain+ (training split)", "Upload a CSV"]
    current = data_key if data_key in sources else "Upload a CSV"
    choice = st.radio("Data source", sources, index=sources.index(current), horizontal=True)
    if choice == "Upload a CSV":
        up = st.file_uploader("CSV file (NSL-KDD columns, header optional)", type=["csv", "txt"])
        if up is not None:
            key = f"Upload: {up.name}"
            if key != data_key:
                try:
                    st.session_state.df = read_traffic_csv(up).reset_index(drop=True)
                    st.session_state.data_key = key
                    st.rerun()
                except Exception as exc:  # show the reason to the user
                    st.error(f"Could not read this file: {exc}")
    elif choice != data_key:
        split = "test" if choice.startswith("KDDTest") else "train"
        st.session_state.df = full_df[full_df["split"] == split].reset_index(drop=True)
        st.session_state.data_key = choice
        st.rerun()

    summ = dataset_summary(df)
    c = st.columns(5)
    c[0].metric("Rows", fmt(summ["rows"]))
    c[1].metric("Columns", summ["columns"])
    c[2].metric("Missing values", fmt(summ["missing_values"]))
    c[3].metric("Duplicate rows", fmt(summ["duplicate_rows"]))
    c[4].metric("Labels available", "Yes" if summ["has_labels"] else "No")
    if summ["missing_required_columns"]:
        st.warning("Missing columns (filled with training medians / 'OTHER'): "
                   + ", ".join(summ["missing_required_columns"]))

    tab1, tab2, tab3 = st.tabs(["Data preview", "Statistics & distributions", "Preprocessing"])
    with tab1:
        st.dataframe(df.head(500), width="stretch", height=380)
        st.caption("First 500 rows. Row order is kept: the HMM reads connections as a sequence.")
    with tab2:
        if "attack_category" in df:
            a, b = st.columns([1, 1.4])
            a.plotly_chart(viz.fig_category_counts(df), width="stretch", config=PLOT_CFG)
            with b:
                feat = st.selectbox("Feature", NUMERIC_FEATURES,
                                    format_func=lambda f: f"{f} – {FEATURE_DESCRIPTIONS.get(f, '')}")
                st.plotly_chart(viz.fig_feature_distribution(df, feat, feat in LOG_FEATURES),
                                width="stretch", config=PLOT_CFG)
        else:
            feat = st.selectbox("Feature", NUMERIC_FEATURES)
            st.plotly_chart(viz.fig_feature_distribution(df, feat, feat in LOG_FEATURES),
                            width="stretch", config=PLOT_CFG)
        present = [f for f in NUMERIC_FEATURES if f in df]
        st.dataframe(df[present].describe().T.round(3), width="stretch")
    with tab3:
        st.markdown("""
**Pipeline applied to every connection** (parameters learned on KDDTrain+ only):

1. **Feature selection** – 16 numeric + 2 categorical features describing data volume,
   connection counts, duration and error rates (table below).
2. **Missing values** – non-numeric / infinite values become missing and are filled with the
   *training* median; unknown categories become `OTHER`.
3. **Log transform** – `log(1+x)` on heavy-tailed volumes and counts so a Gaussian emission is reasonable.
4. **Encoding** – one-hot for `protocol_type` (3) and grouped `flag` (5).
5. **Normalization** – z-score $z=(x-\\bar x)/s$ with `StandardScaler`.
6. **Sequences** – rows are kept in file order and cut into sequences of 100 connections
   (the `lengths` argument of hmmlearn).
7. **Train / test** – the HMM is fitted on *normal* KDDTrain+ connections (last 20 % of sequences held out
   to calibrate thresholds); KDDTest+ is the independent test set.
""")
        rows = [{"feature": f, "meaning": FEATURE_DESCRIPTIONS.get(f, ""),
                 "transform": "log(1+x), z-score" if f in LOG_FEATURES else "z-score"}
                for f in NUMERIC_FEATURES]
        rows += [{"feature": f, "meaning": FEATURE_DESCRIPTIONS.get(f, ""),
                  "transform": f"one-hot {cats}"} for f, cats in CATEGORICAL_FEATURES.items()]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.markdown(viz.note("NSL-KDD has no raw <i>packet count</i> field; traffic volume is measured in bytes "
                             "(src_bytes, dst_bytes) and activity by connection counts (count, srv_count)."),
                    unsafe_allow_html=True)


def page_model():
    st.markdown(viz.hero("🧠 Hidden Markov Model",
                         "λ = (π, A, B): initial distribution, transition matrix, Gaussian emissions."),
                unsafe_allow_html=True)
    with st.expander("⚙️ Retrain the model", expanded=bundle is None):
        with st.form("train"):
            auto = st.checkbox("Choose K automatically with BIC (K = 2 … 8)", value=True)
            k = st.slider("Number of hidden states K (if not automatic)", 2, 8, 4)
            seq_len = st.select_slider("Sequence length", [50, 100, 200, 500], value=100)
            normal_only = st.checkbox("Train on normal traffic only (recommended)", value=True)
            if st.form_submit_button("Train", type="primary"):
                train_now(n_states=None if auto else k, seq_len=seq_len, normal_only=normal_only)
    if bundle is None:
        return
    model, info = bundle["model"], bundle["train_info"]
    names = bundle["feature_names"]
    c = st.columns(5)
    c[0].metric("Hidden states K", bundle["n_states"])
    c[1].metric("Observation dim D", len(names))
    c[2].metric("Training connections", fmt(info["train_connections"]))
    c[3].metric("EM iterations", info["iterations"])
    c[4].metric("Converged", "Yes" if info["converged"] else "No")
    if not bundle["normal_only"]:
        st.warning("This model was trained on all traffic (normal + attacks), not on normal traffic only.")

    t1, t2, t3, t4, t5 = st.tabs(["Hidden states", "Transition probabilities",
                                  "Emission probabilities", "Model selection (BIC)", "Algorithm check"])
    with t1:
        st.markdown(viz.note(
            "Hidden states are <b>learned without labels</b>. They are regimes of traffic that the model found "
            "useful to describe the data — <b>not</b> the classes Normal/DoS/Probe… "
            "Their description below is read from their mean vectors (+ = above average, − = below)."),
            unsafe_allow_html=True)
        st.dataframe(
            bundle["state_table"].assign(state=lambda d: "S" + d["state"].astype(str)),
            width="stretch", hide_index=True,
            column_config={
                "long_run_share": st.column_config.ProgressColumn("long-run share π∞", format="%.3f",
                                                                  min_value=0, max_value=1),
                "self_transition": st.column_config.NumberColumn("aⱼⱼ", format="%.3f"),
                "expected_duration": st.column_config.NumberColumn("E[stay] = 1/(1−aⱼⱼ)", format="%.2f"),
            })
        a, b = st.columns([1, 1.6])
        a.plotly_chart(viz.fig_state_occupancy(results, bundle["n_states"]), width="stretch", config=PLOT_CFG)
        b.plotly_chart(viz.fig_emission_means(model, names), width="stretch", config=PLOT_CFG)
    with t2:
        a, b = st.columns([1.3, 1])
        a.plotly_chart(viz.fig_transition_matrix(model.transmat_), width="stretch", config=PLOT_CFG)
        with b:
            st.markdown("**Initial distribution π** and **stationary distribution π∞** (π∞A = π∞)")
            st.dataframe(pd.DataFrame({
                "state": [f"S{j}" for j in range(bundle["n_states"])],
                "π (start)": model.startprob_.round(3),
                "π∞ (long run)": stationary_distribution(model.transmat_).round(3),
            }), hide_index=True, width="stretch")
            mc = bundle["markov_check"]
            st.metric("Log-likelihood gain of A vs. independent states",
                      f"{mc['gain_per_obs']:+.4f} nats / connection")
            st.markdown(viz.note(
                "Each row of A is almost identical to π∞, and replacing A by independent draws from π∞ "
                "changes the likelihood by ≈ 0. <b>This is an honest finding about NSL-KDD</b>: its records are "
                "shuffled and have no timestamps, so consecutive rows are nearly independent and the HMM "
                "behaves close to a Gaussian mixture. On time-ordered traffic (e.g. CIC-IDS2017 flows sorted by "
                "time) the off-diagonal structure of A would carry real temporal information."),
                unsafe_allow_html=True)
    with t3:
        st.markdown(r"Emission law of state $j$: $\;b_j(\mathbf o_t)=\mathcal N(\mathbf o_t;\boldsymbol\mu_j,"
                    r"\operatorname{diag}(\boldsymbol\sigma_j^2))=\prod_{d}\frac{1}{\sqrt{2\pi\sigma_{jd}^2}}"
                    r"e^{-(o_{td}-\mu_{jd})^2/2\sigma_{jd}^2}$")
        feat = st.selectbox("Feature", names, index=names.index("src_bytes"))
        sample = bundle["preprocessor"].transform(df.sample(min(3000, len(df)), random_state=0))
        st.plotly_chart(viz.fig_emission_density(model, names, feat, sample), width="stretch", config=PLOT_CFG)
        var = np.diagonal(model.covars_, axis1=1, axis2=2)
        st.markdown("**Emission parameters (standardized units)**")
        st.dataframe(pd.DataFrame({"state": [f"S{j}" for j in range(len(var))],
                                   "μ": model.means_[:, names.index(feat)].round(3),
                                   "σ²": var[:, names.index(feat)].round(3)}),
                     hide_index=True, width="stretch")
    with t4:
        a, b = st.columns([1.2, 1])
        a.plotly_chart(viz.fig_bic(bundle["bic_table"], bundle["n_states"]), width="stretch", config=PLOT_CFG)
        b.dataframe(bundle["bic_table"].round(3), hide_index=True, width="stretch")
        b.caption("BIC = −2 log P(O|λ) + p log N. With ~54 000 training observations the penalty is weak, "
                  "so BIC keeps improving with K; the gains shrink after K ≈ 7.")
    with t5:
        v = bundle["verification"]
        st.markdown("The project re-implements the **Forward** and **Viterbi** recursions in NumPy "
                    "(`models/hmm_model.py`) and checks them against hmmlearn on the validation data:")
        c = st.columns(3)
        c[0].metric("log P(O|λ) – our Forward", f"{v['forward_loglik_ours']:,.2f}")
        c[1].metric("log P(O|λ) – hmmlearn", f"{v['forward_loglik_hmmlearn']:,.2f}")
        c[2].metric("Viterbi paths identical", f"{v['viterbi_agreement']:.2%}")


def page_detection():
    st.markdown(viz.hero("🚨 Anomaly detection",
                         "Score = log P(oₜ | o₁…oₜ₋₁, λ) from the Forward algorithm; "
                         "state = Viterbi path."), unsafe_allow_html=True)
    if need_model():
        return
    c = st.columns(4)
    c[0].metric(f"τ suspicious ({s_pct:.1f}th pct)", f"{thresholds['suspicious']:.2f}")
    c[1].metric(f"τ anomalous ({a_pct:.1f}th pct)", f"{thresholds['anomalous']:.2f}")
    c[2].metric("τ sequence (avg log-lik)", f"{thresholds['sequence']:.2f}")
    c[3].metric("Unusual sequences", f"{results.groupby('sequence_id')['unusual_sequence'].first().sum():,}"
                f" / {results['sequence_id'].nunique():,}")
    st.markdown(viz.note(
        f"<b>Why these thresholds?</b> They are percentiles of the score on held-out <i>normal</i> connections. "
        f"Expected false-positive rate ≈ {s_pct:.1f}% (flagged) and ≈ {a_pct:.1f}% (anomalous) on normal traffic. "
        "Move the sidebar sliders to trade recall for false alarms. A <i>sequence</i> (100 consecutive "
        "connections) is unusual when its average log-likelihood is below the 5th percentile of normal "
        "sequences — in KDDTest+ almost every sequence mixes in many attacks, so most are flagged."),
        unsafe_allow_html=True)

    st.plotly_chart(viz.fig_score_distribution(results, thresholds), width="stretch", config=PLOT_CFG)
    n = len(results)
    win = st.slider("Window to inspect (start position)", 0, max(0, n - 300), 0, step=100)
    a, b = st.columns(2)
    a.plotly_chart(viz.fig_score_timeline(results, thresholds, win, 300), width="stretch", config=PLOT_CFG)
    b.plotly_chart(viz.fig_state_path(results, win, 300), width="stretch", config=PLOT_CFG)

    st.subheader("Detection results")
    f1, f2 = st.columns([2, 1])
    levels = f1.multiselect("Show levels", LEVELS, default=["Anomalous", "Suspicious"])
    sort_low = f2.checkbox("Most improbable first", value=True)
    view = results[results["level"].isin(levels)]
    if sort_low:
        view = view.sort_values("score")
    st.caption(f"{fmt(len(view))} connections match – showing the first 1 000. "
               "`hidden_state` is the model's estimate; `label` is the dataset's ground truth.")
    first = ["position", "level", "score", "hidden_state", "state_confidence", "label", "attack_category"]
    show = view.head(1000)
    show = show[[c for c in first if c in show] + [c for c in show if c not in first]]
    st.dataframe(
        show.style.map(lambda v: f"color: {viz.STATUS_COLORS.get(v, viz.TEXT)}; font-weight: 600",
                       subset=["level"]).format({"score": "{:.2f}", "sequence_score": "{:.2f}",
                                                 "state_confidence": "{:.2f}"}),
        width="stretch", height=380, hide_index=True)
    st.download_button("⬇️ Download all results (CSV)", results.to_csv(index=False).encode(),
                       "hmm_detection_results.csv", "text/csv")
    with st.expander("Sequence-level view (average log-likelihood per sequence)"):
        seq = sequence_table(results)
        st.dataframe(seq.sort_values("avg_loglik").round(3), width="stretch", hide_index=True, height=320)


def page_evaluation():
    st.markdown(viz.hero("📈 Model evaluation",
                         "HMM decisions compared with the dataset labels (ground truth)."),
                unsafe_allow_html=True)
    if need_model():
        return
    m = evaluate(results)
    if m is None:
        st.info("This dataset has no `label` column, so the model cannot be evaluated on it.")
        return
    c = st.columns(5)
    for col, (name, key) in zip(c, [("Accuracy", "accuracy"), ("Precision", "precision"),
                                    ("Recall", "recall"), ("F1-score", "f1"), ("ROC-AUC", "roc_auc")]):
        col.markdown(viz.metric_card(name, f"{m[key]:.3f}", "attack = Suspicious ∪ Anomalous"
                                     if key != "roc_auc" else "threshold-free, uses −score"),
                     unsafe_allow_html=True)
    st.write("")
    a, b = st.columns(2)
    a.plotly_chart(viz.fig_confusion(m["confusion_matrix"]), width="stretch", config=PLOT_CFG)
    b.plotly_chart(viz.fig_detection_by_category(m["by_category"]), width="stretch", config=PLOT_CFG)
    a, b = st.columns([1, 1.3])
    with a:
        st.markdown("**Three-level decision vs. ground truth**")
        st.dataframe(m["level_vs_truth"], width="stretch")
        st.markdown(f"Using only **Anomalous** as the attack decision: precision "
                    f"**{m['strict_precision']:.3f}**, recall **{m['strict_recall']:.3f}**.")
    b.plotly_chart(viz.fig_state_vs_label(results), width="stretch", config=PLOT_CFG)
    st.markdown(viz.note(
        "<b>Reading the results.</b> The model only learned what normal traffic looks like. Attacks that "
        "produce very different traffic statistics (DoS floods, Probe scans) are improbable under it and are "
        "detected well. R2L and U2R attacks are single, normal-looking connections (a login, a file transfer); "
        "with these features they are hard to distinguish from normal traffic, so their recall is low. "
        "Metrics depend on the dataset chosen in the sidebar; with KDDTest+ none of these connections were seen "
        "during training."), unsafe_allow_html=True)


def page_theory():
    st.markdown(viz.hero("📘 Mathematical foundation",
                         "Hidden Markov Models and how they are used for anomaly detection."),
                unsafe_allow_html=True)
    st.markdown(r"""
### 1. The model
An HMM describes two coupled random processes:

* a **hidden state** sequence $Q=(q_1,\dots,q_T)$, $q_t\in\{1,\dots,K\}$ — a first-order Markov chain;
* an **observation** sequence $O=(\mathbf o_1,\dots,\mathbf o_T)$, here $\mathbf o_t\in\mathbb R^{24}$ =
  the preprocessed features of connection $t$.

It is fully specified by $\lambda=(\pi,A,B)$:

| Symbol | Definition | In this project |
|---|---|---|
| $\pi_i$ | $P(q_1=i)$ | initial state distribution |
| $a_{ij}$ | $P(q_{t+1}=j\mid q_t=i)$, $\sum_j a_{ij}=1$ | transition matrix ($K\times K$) |
| $b_j(\mathbf o)$ | $p(\mathbf o_t=\mathbf o\mid q_t=j)$ | Gaussian $\mathcal N(\boldsymbol\mu_j,\operatorname{diag}\boldsymbol\sigma_j^2)$ |

Two assumptions: **Markov** $P(q_t\mid q_{1:t-1})=P(q_t\mid q_{t-1})$ and **output independence**
$p(\mathbf o_t\mid q_{1:T},\mathbf o_{\neq t})=p(\mathbf o_t\mid q_t)$. Hence

$$P(O,Q\mid\lambda)=\pi_{q_1}b_{q_1}(\mathbf o_1)\prod_{t=2}^{T}a_{q_{t-1}q_t}\,b_{q_t}(\mathbf o_t).$$

### 2. Evaluation — Forward algorithm
$P(O\mid\lambda)=\sum_Q P(O,Q\mid\lambda)$ has $K^T$ terms; the Forward recursion computes it in $O(K^2T)$:

$$\alpha_1(j)=\pi_j b_j(\mathbf o_1),\qquad
\alpha_t(j)=\Big[\sum_{i=1}^{K}\alpha_{t-1}(i)\,a_{ij}\Big]b_j(\mathbf o_t),\qquad
P(O\mid\lambda)=\sum_j\alpha_T(j).$$

To avoid numerical underflow, $\alpha_t$ is normalised at every step. The normalising constant is

$$c_t=\sum_j\alpha_t(j)\big/\textstyle\sum_j\alpha_{t-1}(j)=P(\mathbf o_t\mid\mathbf o_1,\dots,\mathbf o_{t-1},\lambda),
\qquad \log P(O\mid\lambda)=\sum_t\log c_t .$$

$\log c_t$ is exactly the **anomaly score** of connection $t$ (`forward_log` in `models/hmm_model.py`).
The normalised $\hat\alpha_t(j)=P(q_t=j\mid\mathbf o_{1:t})$ gives the filtered state probability shown as
`state_confidence`.

### 3. Decoding — Viterbi algorithm
The most probable state path $Q^*=\arg\max_Q P(Q\mid O,\lambda)$ is found by dynamic programming:

$$\delta_1(j)=\log\pi_j+\log b_j(\mathbf o_1),\quad
\delta_t(j)=\max_i\big[\delta_{t-1}(i)+\log a_{ij}\big]+\log b_j(\mathbf o_t),\quad
\psi_t(j)=\arg\max_i[\cdot],$$

then backtracking $q_T^*=\arg\max_j\delta_T(j)$, $q_{t-1}^*=\psi_t(q_t^*)$. This gives the `hidden_state`
column. Forward **sums** over paths (probability of the data); Viterbi **maximises** (best explanation).

### 4. Learning — Baum-Welch (EM)
With the backward variable $\beta_t(i)=\sum_j a_{ij}b_j(\mathbf o_{t+1})\beta_{t+1}(j)$:

$$\gamma_t(i)=\frac{\alpha_t(i)\beta_t(i)}{P(O\mid\lambda)},\qquad
\xi_t(i,j)=\frac{\alpha_t(i)a_{ij}b_j(\mathbf o_{t+1})\beta_{t+1}(j)}{P(O\mid\lambda)}$$

$$\hat a_{ij}=\frac{\sum_t\xi_t(i,j)}{\sum_t\gamma_t(i)},\qquad
\hat{\boldsymbol\mu}_j=\frac{\sum_t\gamma_t(j)\mathbf o_t}{\sum_t\gamma_t(j)},\qquad
\hat\sigma^2_{jd}=\max\Big(\frac{\sum_t\gamma_t(j)(o_{td}-\hat\mu_{jd})^2}{\sum_t\gamma_t(j)},\,0.1\Big).$$

Each iteration cannot decrease $P(O\mid\lambda)$. The variance floor 0.1 prevents degenerate spikes on
binary features (regularised M-step). hmmlearn's `GaussianHMM.fit` performs these steps.

### 5. Choosing K — BIC
$\mathrm{BIC}=-2\log P(O\mid\hat\lambda)+p\log N$, with $p=(K-1)+K(K-1)+2KD$ free parameters.

### 6. From probabilities to anomalies
1. Train $\lambda$ on **normal** traffic only → $\lambda$ is a probability model of normal behaviour.
2. For a new connection compute $s_t=\log P(\mathbf o_t\mid\mathbf o_{1:t-1},\lambda)$.
3. Calibrate on held-out normal data: $\tau_s=$ 5th percentile, $\tau_a=$ 1st percentile of $s_t$.
4. Decide: $s_t<\tau_a\Rightarrow$ **Anomalous**, $\tau_a\le s_t<\tau_s\Rightarrow$ **Suspicious**, else **Normal**.
   This bounds the false-positive rate on normal traffic at ≈ 5 % (flagged) and ≈ 1 % (anomalous).
5. Sequence level: a sequence is unusual when $\frac1T\log P(O\mid\lambda)$ is below the 5th percentile of
   normal validation sequences.

### 7. Hidden states ≠ labels
States are estimated **without labels**: they are statistical regimes (e.g. "UDP, many same-service connections").
Dataset labels (normal / DoS / Probe / R2L / U2R) are used only (a) to select normal traffic for training and
(b) to evaluate. The *Evaluation* page cross-tabulates states against labels to show this.
""")


PAGES = {"🏠 Dashboard": page_dashboard, "📂 Dataset": page_dataset, "🧠 HMM Model": page_model,
         "🚨 Anomaly Detection": page_detection, "📈 Evaluation": page_evaluation, "📘 Theory": page_theory}
PAGES[page]()
