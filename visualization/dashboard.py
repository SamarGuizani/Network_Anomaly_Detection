"""
dashboard.py
============
Rôle
    Tous les éléments visuels de l'application : style CSS (thème clair),
    cartes de métriques et graphiques Plotly. Chaque fonction reçoit des
    données et renvoie une figure, pour que app.py reste court et lisible.

Liens
    * app.py appelle ces fonctions avec les résultats de
      detection/anomaly_detection.py et le modèle de models/hmm_model.py.

Couleurs
    * Statut (réservé) : Normal = vert, Suspect = orange, Anomalie = rouge.
    * États cachés     : ordre catégoriel fixe (état k -> couleur k).
    * Vérité terrain   : Normal réel = bleu, Attaque réelle = magenta.
    * Intensités       : rampe d'un seul bleu (clair -> foncé).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# --------------------------------------------------------------------------- #
# Thème clair
# --------------------------------------------------------------------------- #
PAGE_BG = "#f6f8fb"
SURFACE = "#ffffff"
BORDER = "#e3e8ef"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#ececec"
AXIS = "#c2c2c2"
ACCENT = "#257de0"

LEVELS = ["Normal", "Suspect", "Anomalie"]
STATUS_COLORS = {"Normal": "#0aac23", "Suspect": "#f18a59", "Anomalie": "#dc3c3d"}
STATUS_ICONS = {"Normal": "✔", "Suspect": "⚠", "Anomalie": "⛔"}
TRUTH_COLORS = {"Normal réel": "#257de0", "Attaque réelle": "#ee7fac"}
STATE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
                "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE_RAMP = [[0.0, "#f2f7fe"], [0.25, "#b6d5f8"], [0.5, "#6aabf1"],
             [0.75, "#2370cd"], [1.0, "#0e3d7e"]]
DIVERGING = [[0.0, "#257de0"], [0.5, "#efefef"], [1.0, "#ec4647"]]


def state_color(k: int) -> str:
    return STATE_COLORS[k % len(STATE_COLORS)]


CSS = f"""
<style>
.stApp {{ background: {PAGE_BG}; }}
section[data-testid="stSidebar"] {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
.block-container {{ padding-top: 2rem; }}
.subtitle {{ color: {TEXT_2}; margin-top: -0.6rem; margin-bottom: 1.2rem; }}
.card {{
  background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px;
  padding: .9rem 1.1rem; border-left: 5px solid var(--accent);
  box-shadow: 0 1px 2px rgba(16,24,40,.04);
}}
.card .t {{ color: {TEXT_2}; font-size: .85rem; }}
.card .v {{ color: {TEXT}; font-size: 1.9rem; font-weight: 700; line-height: 1.3; }}
.card .s {{ color: {TEXT_2}; font-size: .8rem; }}
.note {{
  background: #eef5fe; border-left: 4px solid {ACCENT}; border-radius: 6px;
  padding: .7rem 1rem; color: #23395d; font-size: .9rem; margin: .4rem 0 1rem;
}}
div[data-testid="stMetric"] {{ background: {SURFACE}; border: 1px solid {BORDER};
  border-radius: 10px; padding: .6rem .9rem; }}
</style>
"""


def metric_card(title: str, value: str, subtitle: str = "", color: str = ACCENT, icon: str = "") -> str:
    icon_html = f"{icon} " if icon else ""
    return (f'<div class="card" style="--accent:{color}"><div class="t">{icon_html}{title}</div>'
            f'<div class="v">{value}</div><div class="s">{subtitle}</div></div>')


def note(text: str) -> str:
    return f'<div class="note">{text}</div>'


def _style(fig: go.Figure, title: str = "", height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_white", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(color=TEXT, size=12),
        title=dict(text=title, font=dict(size=15, color=TEXT), x=0.01, y=0.97),
        height=height, margin=dict(l=55, r=20, t=70 if title else 25, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(color=TEXT_2)),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font=dict(color=TEXT)),
        bargap=0.25,
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS,
                     tickfont=dict(color=TEXT_2), title_font=dict(color=TEXT_2))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS,
                     tickfont=dict(color=TEXT_2), title_font=dict(color=TEXT_2))
    return fig


# --------------------------------------------------------------------------- #
# Résultats de détection
# --------------------------------------------------------------------------- #
def fig_level_pie(results: pd.DataFrame) -> go.Figure:
    counts = results["level"].value_counts().reindex(LEVELS, fill_value=0)
    fig = go.Figure(go.Pie(
        labels=[f"{STATUS_ICONS[l]} {l}" for l in LEVELS], values=counts.values, hole=0.55,
        marker=dict(colors=[STATUS_COLORS[l] for l in LEVELS], line=dict(color=SURFACE, width=2)),
        textinfo="label+percent", textposition="outside", sort=False,
        hovertemplate="%{label}<br>%{value:,} connexions (%{percent})<extra></extra>",
    ))
    fig.add_annotation(text=f"<b>{len(results):,}</b><br>connexions", showarrow=False,
                       font=dict(size=14, color=TEXT))
    fig.update_layout(showlegend=False)
    return _style(fig, "Répartition des résultats", 380)


def fig_anomaly_scatter(results: pd.DataFrame, thresholds: dict) -> go.Figure:
    """Score d'anomalie de chaque connexion, coloré par décision."""
    cap = float(np.percentile(results["anomaly_score"], 99.9))
    fig = go.Figure()
    for lvl in LEVELS:
        s = results[results["level"] == lvl]
        label = s["label"] if "label" in s else pd.Series("—", index=s.index)
        fig.add_trace(go.Scattergl(
            x=s["position"], y=s["anomaly_score"].clip(upper=cap), mode="markers",
            name=f"{STATUS_ICONS[lvl]} {lvl}",
            marker=dict(color=STATUS_COLORS[lvl], size=5 if lvl == "Normal" else 7, opacity=0.85),
            customdata=np.stack([s["hidden_state"], label], axis=1) if len(s) else None,
            hovertemplate="connexion %{x}<br>score %{y:.2f}<br>état S%{customdata[0]}"
                          "<br>label du dataset : %{customdata[1]}<extra>" + lvl + "</extra>",
        ))
    for key, lvl in [("suspect", "Suspect"), ("anomaly", "Anomalie")]:
        fig.add_hline(y=thresholds[key], line=dict(color=STATUS_COLORS[lvl], dash="dash", width=1.5),
                      annotation_text=f"seuil {lvl.lower()}", annotation_position="top left",
                      annotation_font_color=TEXT_2)
    fig.update_xaxes(title="connexion (ordre du fichier)")
    fig.update_yaxes(title="score d'anomalie = −log P(oₜ | o₁..oₜ₋₁)")
    return _style(fig, "Score d'anomalie par connexion", 380)


def fig_score_distribution(results: pd.DataFrame, thresholds: dict) -> go.Figure:
    hi = np.percentile(results["anomaly_score"], 99.5)
    x = results["anomaly_score"].clip(upper=hi)
    fig = go.Figure()
    if "is_attack" in results:
        for val, name in [(0, "Normal réel"), (1, "Attaque réelle")]:
            fig.add_histogram(x=x[results["is_attack"] == val], name=name, nbinsx=90, opacity=0.75,
                              marker=dict(color=TRUTH_COLORS[name], line=dict(color=SURFACE, width=1)),
                              hovertemplate="score %{x}<br>%{y:,} connexions<extra>" + name + "</extra>")
        fig.update_layout(barmode="overlay")
    else:
        fig.add_histogram(x=x, nbinsx=90, marker_color=ACCENT, name="connexions")
    for key, qkey, lvl, side in [("suspect", "q_suspect", "Suspect", "top left"),
                                 ("anomaly", "q_anomaly", "Anomalie", "top right")]:
        fig.add_vline(x=thresholds[key], line=dict(color=STATUS_COLORS[lvl], dash="dash", width=2),
                      annotation_text=f"seuil {lvl.lower()} (q = {thresholds[qkey]:.2f})",
                      annotation_position=side, annotation_font_color=TEXT)
    fig.update_xaxes(title="score d'anomalie (plus grand = moins probable)")
    fig.update_yaxes(title="connexions")
    return _style(fig, "Distribution du score d'anomalie", 380)


def fig_levels_by_category(results: pd.DataFrame) -> go.Figure:
    tab = pd.crosstab(results["attack_category"], results["level"]).reindex(columns=LEVELS, fill_value=0)
    order = ["Normal", "DoS", "Probe", "R2L", "U2R"]
    tab = tab.reindex([o for o in order if o in tab.index] + [i for i in tab.index if i not in order])
    share = tab.div(tab.sum(axis=1), axis=0)
    fig = go.Figure()
    for lvl in LEVELS:
        fig.add_bar(y=[f"{i} ({tab.loc[i].sum():,})" for i in share.index], x=share[lvl], name=lvl,
                    orientation="h", marker=dict(color=STATUS_COLORS[lvl], line=dict(color=SURFACE, width=2)),
                    customdata=tab[lvl], hovertemplate=f"{lvl} : %{{x:.1%}} (%{{customdata:,}})<extra>%{{y}}</extra>")
    fig.update_layout(barmode="stack", yaxis=dict(autorange="reversed"), legend_traceorder="normal")
    fig.update_xaxes(tickformat=".0%", range=[0, 1], title="part des connexions")
    return _style(fig, "Type réel de trafic → décision du HMM", 380)


def fig_traffic_evolution(results: pd.DataFrame, window: int) -> go.Figure:
    flagged = (results["level"] != "Normal").astype(float).rolling(window, min_periods=1).mean()
    fig = go.Figure()
    if "is_attack" in results:
        truth = results["is_attack"].astype(float).rolling(window, min_periods=1).mean()
        fig.add_scatter(x=results["position"], y=truth, name="Part d'attaques réelles (labels)",
                        mode="lines", line=dict(color=TRUTH_COLORS["Attaque réelle"], width=2, dash="dot"))
    fig.add_scatter(x=results["position"], y=flagged, name="Part signalée par le HMM (Suspect + Anomalie)",
                    mode="lines", line=dict(color=STATUS_COLORS["Anomalie"], width=2))
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="connexion (ordre du fichier)")
    fig.update_yaxes(title=f"part sur {window} connexions", tickformat=".0%", range=[0, 1])
    return _style(fig, "Évolution du trafic réseau", 360)


# --------------------------------------------------------------------------- #
# Structure du HMM
# --------------------------------------------------------------------------- #
def fig_transition_matrix(A: np.ndarray) -> go.Figure:
    labels = [f"S{i}" for i in range(A.shape[0])]
    fig = go.Figure(go.Heatmap(
        z=A, x=labels, y=labels, colorscale=BLUE_RAMP, zmin=0, zmax=max(A.max(), 0.01),
        text=np.round(A, 2), texttemplate="%{text}", xgap=2, ygap=2,
        colorbar=dict(title="aᵢⱼ"),
        hovertemplate="P(qₜ₊₁ = %{x} | qₜ = %{y}) = %{z:.3f}<extra></extra>",
    ))
    fig.update_xaxes(title="vers l'état j")
    fig.update_yaxes(title="depuis l'état i", autorange="reversed")
    return _style(fig, "Matrice de transition A", 420)


def fig_state_path(results: pd.DataFrame, start: int, n: int) -> go.Figure:
    w = results.iloc[start:start + n]
    states = sorted(results["hidden_state"].unique())
    fig = go.Figure()
    fig.add_scatter(x=w["position"], y=w["hidden_state"], mode="lines", line_shape="hv",
                    line=dict(color=AXIS, width=1), hoverinfo="skip", showlegend=False)
    for k in states:
        s = w[w["hidden_state"] == k]
        fig.add_scatter(x=s["position"], y=s["hidden_state"], mode="markers", name=f"S{k}",
                        marker=dict(color=state_color(k), size=9, line=dict(color=SURFACE, width=2)),
                        customdata=s["level"], hovertemplate="connexion %{x} → S%{y}<br>décision : "
                                                             "%{customdata}<extra></extra>")
    fig.update_yaxes(title="état caché", tickvals=states, ticktext=[f"S{k}" for k in states])
    fig.update_xaxes(title="connexion")
    _style(fig, "Chemin de Viterbi q* = argmax P(Q | O, λ)", 400)
    fig.update_layout(margin=dict(t=100), legend=dict(y=1.02))
    return fig


def fig_emission_means(model, feature_names: list[str]) -> go.Figure:
    mu = model.means_
    lim = float(np.percentile(np.abs(mu), 98)) or 1.0
    fig = go.Figure(go.Heatmap(
        z=mu, x=feature_names, y=[f"S{k}" for k in range(len(mu))], colorscale=DIVERGING,
        zmid=0, zmin=-lim, zmax=lim, xgap=2, ygap=2, colorbar=dict(title="μ (z)"),
        hovertemplate="%{y} · %{x}<br>μ = %{z:.2f} écarts-types<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-45)
    return _style(fig, "Moyennes d'émission μⱼ (unités standardisées)", 440)


def fig_emission_density(model, feature_names: list[str], feature: str, X_sample=None) -> go.Figure:
    d = feature_names.index(feature)
    mu = model.means_[:, d]
    sd = np.sqrt(np.diagonal(model.covars_, axis1=1, axis2=2)[:, d])
    xs = np.linspace(float((mu - 4 * sd).min()), float((mu + 4 * sd).max()), 400)
    fig = go.Figure()
    if X_sample is not None:
        fig.add_histogram(x=X_sample[:, d], histnorm="probability density", nbinsx=80,
                          name="données observées", marker_color="#d5dbe3")
    for k in range(len(mu)):
        pdf = np.exp(-0.5 * ((xs - mu[k]) / sd[k]) ** 2) / (sd[k] * np.sqrt(2 * np.pi))
        fig.add_scatter(x=xs, y=pdf, mode="lines", name=f"S{k}", line=dict(color=state_color(k), width=2),
                        hovertemplate=f"S{k} : N(μ={mu[k]:.2f}, σ={sd[k]:.2f})<extra></extra>")
    fig.update_xaxes(title=f"{feature} (standardisé)")
    fig.update_yaxes(title="densité")
    return _style(fig, f"Densités d'émission bⱼ pour « {feature} »", 400)


def fig_bic(table: pd.DataFrame, selected: int) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=table["n_states"], y=table["BIC"], mode="lines+markers", name="BIC",
                    line=dict(color=ACCENT, width=2), marker=dict(size=9))
    sel = table[table["n_states"] == selected]
    fig.add_scatter(x=sel["n_states"], y=sel["BIC"], mode="markers+text", text=[f"K = {selected}"],
                    textposition="top center", marker=dict(size=15, color=ACCENT, symbol="star"),
                    showlegend=False, hoverinfo="skip")
    fig.update_xaxes(title="nombre d'états cachés K", dtick=1)
    fig.update_yaxes(title="BIC (plus petit = meilleur)")
    return _style(fig, "Choix du nombre d'états (BIC)", 340)


# --------------------------------------------------------------------------- #
# Données et évaluation
# --------------------------------------------------------------------------- #
def fig_feature_distribution(df: pd.DataFrame, feature: str) -> go.Figure:
    values = pd.to_numeric(df[feature], errors="coerce")
    log = bool(values.min() >= 0 and values.max() > 10 and values.skew() > 2)
    x = np.log1p(values) if log else values
    fig = go.Figure()
    if "is_attack" in df:
        for val, name in [(0, "Normal réel"), (1, "Attaque réelle")]:
            fig.add_histogram(x=x[df["is_attack"] == val], name=name, nbinsx=60, opacity=0.75,
                              marker=dict(color=TRUTH_COLORS[name], line=dict(color=SURFACE, width=1)))
        fig.update_layout(barmode="overlay")
    else:
        fig.add_histogram(x=x, nbinsx=60, marker_color=ACCENT, name=feature)
    fig.update_xaxes(title=f"log(1 + {feature})" if log else feature)
    fig.update_yaxes(title="connexions")
    return _style(fig, f"Distribution du trafic : {feature}", 340)


def fig_confusion(cm: np.ndarray) -> go.Figure:
    labels = ["Normal", "Attaque"]
    total = cm.sum()
    text = [[f"{v:,}<br>({v / total:.1%})" for v in row] for row in cm]
    fig = go.Figure(go.Heatmap(
        z=cm, x=[f"Prédit {l}" for l in labels], y=[f"Réel {l}" for l in labels],
        colorscale=BLUE_RAMP, text=text, texttemplate="%{text}", textfont=dict(size=14),
        xgap=3, ygap=3, showscale=False, hovertemplate="%{y} / %{x} : %{z:,}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    return _style(fig, "Matrice de confusion (attaque = Suspect ou Anomalie)", 380)


def fig_detection_by_category(by_cat: pd.DataFrame) -> go.Figure:
    d = by_cat.reset_index()
    fig = go.Figure(go.Bar(
        x=d["attack_category"], y=d["taux_signale"], marker=dict(color=ACCENT, line=dict(color=SURFACE, width=2)),
        text=[f"{v:.0%}" for v in d["taux_signale"]], textposition="outside", customdata=d["connexions"],
        hovertemplate="%{x} : %{y:.1%} signalé sur %{customdata:,}<extra></extra>",
    ))
    fig.update_yaxes(title="part signalée", tickformat=".0%", range=[0, 1.12])
    return _style(fig, "Taux de détection par type réel (Normal = fausses alertes)", 380)


def fig_state_vs_label(results: pd.DataFrame) -> go.Figure:
    tab = pd.crosstab(results["hidden_state"], results["attack_category"])
    share = tab / tab.sum(axis=0)
    fig = go.Figure(go.Heatmap(
        z=share.values, x=list(share.columns), y=[f"S{k}" for k in share.index],
        colorscale=BLUE_RAMP, zmin=0, zmax=1, xgap=2, ygap=2,
        text=np.round(share.values * 100).astype(int), texttemplate="%{text}%",
        colorbar=dict(title="part", tickformat=".0%"), customdata=tab.values,
        hovertemplate="%{y} contient %{z:.1%} du trafic %{x} (%{customdata:,})<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", title="état caché (estimé par le HMM)")
    fig.update_xaxes(title="label du dataset (vérité terrain)")
    return _style(fig, "États cachés vs labels réels (% par colonne)", 420)
