"""
dashboard.py
============
Purpose
    All visual building blocks of the Streamlit app: the dark theme CSS, metric
    cards, and every Plotly figure. Functions only take data and return a
    figure / HTML string, so app.py stays short and readable.

Connections to other files
    * app.py calls these functions with:
        - results tables from detection/anomaly_detection.py (analyze_traffic)
        - the trained model from models/hmm_model.py
        - the dataset from preprocessing/data_preprocessing.py

Colour roles
    * Status (reserved):  Normal = green, Suspicious = orange, Anomalous = red.
    * Hidden states:      fixed categorical order (state k -> slot k).
    * Ground truth:       Actual normal = blue, Actual attack = magenta.
    * Magnitudes:         single-hue blue ramp. Signed values: blue-gray-red.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# --------------------------------------------------------------------------- #
# Theme
# --------------------------------------------------------------------------- #
PAGE_BG = "#0d1117"
SURFACE = "#161b22"
BORDER = "#30363d"
TEXT = "#e6edf3"
TEXT_2 = "#9da7b3"
GRID = "#262c36"
AXIS = "#474f5a"

STATUS_COLORS = {"Normal": "#0aac23", "Suspicious": "#f18a59", "Anomalous": "#dc3c3d"}
STATUS_ICONS = {"Normal": "✔", "Suspicious": "⚠", "Anomalous": "⛔"}
TRUTH_COLORS = {"Actual normal": "#338ced", "Actual attack": "#e24d8b"}
STATE_COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05",
                "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
BLUE_RAMP = [[0.0, "#1b2433"], [0.25, "#1757ac"], [0.5, "#2370cd"],
             [0.75, "#519ced"], [1.0, "#b6d5f8"]]
# Ramp for heatmaps that carry white text labels: stops at a mid-blue so the
# label keeps >= 4.5:1 contrast on every cell.
TEXT_RAMP = [[0.0, "#1b2433"], [0.5, "#1757ac"], [1.0, "#2370cd"]]
DIVERGING = [[0.0, "#338ced"], [0.5, "#383838"], [1.0, "#eb6263"]]
ACCENT = "#338ced"


def state_color(k: int) -> str:
    return STATE_COLORS[k % len(STATE_COLORS)]


CSS = f"""
<style>
.stApp {{ background: {PAGE_BG}; }}
section[data-testid="stSidebar"] {{ background: #0a0e14; border-right: 1px solid {BORDER}; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
.hero {{
  padding: 1.1rem 1.4rem; border: 1px solid {BORDER}; border-radius: 14px;
  background: linear-gradient(135deg, #10203a 0%, {SURFACE} 60%);
  margin-bottom: 1.2rem;
}}
.hero h1 {{ margin: 0; font-size: 1.7rem; color: {TEXT}; }}
.hero p {{ margin: .3rem 0 0; color: {TEXT_2}; font-size: .95rem; }}
.card {{
  background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px;
  padding: 1rem 1.1rem; height: 100%; border-top: 3px solid var(--accent);
}}
.card .t {{ color: {TEXT_2}; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; }}
.card .v {{ color: {TEXT}; font-size: 1.9rem; font-weight: 700; line-height: 1.25; }}
.card .s {{ color: {TEXT_2}; font-size: .82rem; }}
.card .dot {{ color: var(--accent); }}
.note {{
  background: {SURFACE}; border-left: 3px solid {ACCENT}; border-radius: 6px;
  padding: .7rem 1rem; color: {TEXT_2}; font-size: .9rem; margin: .4rem 0 1rem;
}}
div[data-testid="stMetric"] {{ background: {SURFACE}; border: 1px solid {BORDER};
  border-radius: 10px; padding: .6rem .9rem; }}
</style>
"""


def hero(title: str, subtitle: str) -> str:
    return f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>'


def note(text: str) -> str:
    return f'<div class="note">{text}</div>'


def metric_card(title: str, value: str, subtitle: str = "", color: str = ACCENT,
                icon: str = "") -> str:
    icon_html = f'<span class="dot">{icon}</span> ' if icon else ""
    return (f'<div class="card" style="--accent:{color}"><div class="t">{icon_html}{title}</div>'
            f'<div class="v">{value}</div><div class="s">{subtitle}</div></div>')


def _style(fig: go.Figure, title: str = "", height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(color=TEXT, size=12),
        title=dict(text=title, font=dict(size=15, color=TEXT), x=0.01, y=0.97),
        height=height, margin=dict(l=55, r=20, t=60 if title else 25, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=TEXT_2)),
        hoverlabel=dict(bgcolor="#0a0e14", bordercolor=BORDER, font=dict(color=TEXT)),
        bargap=0.25,
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS,
                     tickfont=dict(color=TEXT_2), title_font=dict(color=TEXT_2))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS,
                     tickfont=dict(color=TEXT_2), title_font=dict(color=TEXT_2))
    return fig


# --------------------------------------------------------------------------- #
# Detection results
# --------------------------------------------------------------------------- #
LEVELS = ["Normal", "Suspicious", "Anomalous"]


def fig_level_donut(results: pd.DataFrame) -> go.Figure:
    counts = results["level"].value_counts().reindex(LEVELS, fill_value=0)
    fig = go.Figure(go.Pie(
        labels=[f"{STATUS_ICONS[l]} {l}" for l in LEVELS], values=counts.values, hole=0.62,
        marker=dict(colors=[STATUS_COLORS[l] for l in LEVELS], line=dict(color=SURFACE, width=2)),
        textinfo="label+percent", textposition="outside", sort=False,
        hovertemplate="%{label}<br>%{value:,} connections (%{percent})<extra></extra>",
    ))
    fig.add_annotation(text=f"<b>{len(results):,}</b><br><span style='color:{TEXT_2}'>connections</span>",
                       showarrow=False, font=dict(size=15, color=TEXT))
    fig.update_layout(showlegend=False)
    return _style(fig, "HMM decision per connection", 360)


def fig_levels_by_category(results: pd.DataFrame) -> go.Figure:
    """100% stacked bars: how each actual traffic type was classified."""
    col = "attack_category" if "attack_category" in results else None
    groups = results[col] if col else pd.Series("All traffic", index=results.index)
    tab = pd.crosstab(groups, results["level"]).reindex(columns=LEVELS, fill_value=0)
    order = ["Normal", "DoS", "Probe", "R2L", "U2R", "Other attack"]
    tab = tab.reindex([o for o in order if o in tab.index] + [i for i in tab.index if i not in order])
    share = tab.div(tab.sum(axis=1), axis=0)
    fig = go.Figure()
    for lvl in LEVELS:
        fig.add_bar(
            y=[f"{i} ({tab.loc[i].sum():,})" for i in share.index], x=share[lvl], name=lvl,
            orientation="h", marker=dict(color=STATUS_COLORS[lvl], line=dict(color=SURFACE, width=2)),
            customdata=tab[lvl], hovertemplate=f"{lvl}: %{{x:.1%}} (%{{customdata:,}})<extra>%{{y}}</extra>",
        )
    fig.update_layout(barmode="stack", yaxis=dict(autorange="reversed"), legend_traceorder="normal")
    fig.update_xaxes(tickformat=".0%", range=[0, 1], title="share of connections")
    return _style(fig, "Actual traffic type → HMM decision" if col else "HMM decisions", 360)


def fig_score_distribution(results: pd.DataFrame, thresholds: dict) -> go.Figure:
    """Histogram of log P(o_t | o_<t) with the two decision thresholds."""
    lo = np.percentile(results["score"], 1)
    clipped = results["score"].clip(lower=lo)
    fig = go.Figure()
    if "is_attack" in results:
        for val, name in [(0, "Actual normal"), (1, "Actual attack")]:
            fig.add_histogram(x=clipped[results["is_attack"] == val], name=name, nbinsx=90,
                              marker=dict(color=TRUTH_COLORS[name], line=dict(color=SURFACE, width=1)),
                              opacity=0.8, hovertemplate="score %{x}<br>%{y:,} connections<extra>" + name + "</extra>")
        fig.update_layout(barmode="overlay")
    else:
        fig.add_histogram(x=clipped, name="connections", nbinsx=90, marker_color=ACCENT)
    for key, lvl, side in [("suspicious", "Suspicious", "top right"), ("anomalous", "Anomalous", "top left")]:
        fig.add_vline(x=thresholds[key], line=dict(color=STATUS_COLORS[lvl], dash="dash", width=2),
                      annotation_text=f"τ {lvl.lower()} ({thresholds[key + '_pct']:.1f}th pct)",
                      annotation_font_color=TEXT, annotation_position=side)
    fig.update_xaxes(title="score = log P(oₜ | o₁..oₜ₋₁)   (lower = less probable)")
    fig.update_yaxes(title="connections")
    return _style(fig, "Forward-algorithm score distribution", 380)


def fig_traffic_evolution(results: pd.DataFrame, window: int = 300) -> go.Figure:
    """Rolling share of flagged connections (and of true attacks) along the sequence."""
    flagged = (results["level"] != "Normal").astype(float).rolling(window, min_periods=1).mean()
    anomalous = (results["level"] == "Anomalous").astype(float).rolling(window, min_periods=1).mean()
    x = results["position"]
    fig = go.Figure()
    if "is_attack" in results:
        truth = results["is_attack"].astype(float).rolling(window, min_periods=1).mean()
        fig.add_scatter(x=x, y=truth, name="Actual attack share (labels)", mode="lines",
                        line=dict(color=TRUTH_COLORS["Actual attack"], width=2, dash="dot"))
    fig.add_scatter(x=x, y=flagged, name="Flagged (Suspicious + Anomalous)", mode="lines",
                    line=dict(color=STATUS_COLORS["Suspicious"], width=2))
    fig.add_scatter(x=x, y=anomalous, name="Anomalous only", mode="lines",
                    line=dict(color=STATUS_COLORS["Anomalous"], width=2))
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="connection position in the analyzed sequence")
    fig.update_yaxes(title=f"share over last {window} connections", tickformat=".0%", range=[0, 1])
    return _style(fig, "Network traffic evolution", 380)


def fig_score_timeline(results: pd.DataFrame, thresholds: dict, start: int, n: int) -> go.Figure:
    """Per-connection score over a window, coloured by HMM decision."""
    w = results.iloc[start:start + n]
    fig = go.Figure()
    fig.add_scatter(x=w["position"], y=w["score"], mode="lines", name="score",
                    line=dict(color=AXIS, width=1), hoverinfo="skip", showlegend=False)
    for lvl in LEVELS:
        s = w[w["level"] == lvl]
        label = s["label"] if "label" in s else pd.Series("n/a", index=s.index)
        fig.add_scatter(
            x=s["position"], y=s["score"], mode="markers", name=f"{STATUS_ICONS[lvl]} {lvl}",
            marker=dict(color=STATUS_COLORS[lvl], size=8, line=dict(color=SURFACE, width=2)),
            customdata=np.stack([s["hidden_state"], label], axis=1) if len(s) else None,
            hovertemplate="#%{x}<br>score %{y:.2f}<br>state %{customdata[0]}"
                          "<br>dataset label: %{customdata[1]}<extra>" + lvl + "</extra>",
        )
    for key, lvl in [("suspicious", "Suspicious"), ("anomalous", "Anomalous")]:
        fig.add_hline(y=thresholds[key], line=dict(color=STATUS_COLORS[lvl], dash="dash", width=1.5))
    lo = max(w["score"].min(), np.percentile(results["score"], 0.5)) if len(w) else 0
    fig.update_yaxes(title="log P(oₜ | o₍<t₎)", range=[lo - 5, w["score"].max() + 3] if len(w) else None)
    fig.update_xaxes(title="connection position")
    return _style(fig, "Anomaly detection results along the sequence", 400)


# --------------------------------------------------------------------------- #
# HMM structure
# --------------------------------------------------------------------------- #
def fig_transition_matrix(A: np.ndarray) -> go.Figure:
    k = A.shape[0]
    labels = [f"S{i}" for i in range(k)]
    fig = go.Figure(go.Heatmap(
        z=A, x=labels, y=labels, colorscale=TEXT_RAMP, zmin=0, zmax=max(A.max(), 0.01),
        text=np.round(A, 2), texttemplate="%{text}", textfont=dict(color=TEXT, size=11),
        xgap=2, ygap=2, colorbar=dict(title="aᵢⱼ", tickfont=dict(color=TEXT_2)),
        hovertemplate="P(qₜ₊₁ = %{x} | qₜ = %{y}) = %{z:.3f}<extra></extra>",
    ))
    fig.update_xaxes(title="to state j", side="bottom")
    fig.update_yaxes(title="from state i", autorange="reversed")
    return _style(fig, "Transition matrix A = [P(qₜ₊₁ = j | qₜ = i)]", 420)


def fig_state_path(results: pd.DataFrame, start: int, n: int) -> go.Figure:
    """Viterbi state path q*_t over a window of connections."""
    w = results.iloc[start:start + n]
    fig = go.Figure()
    fig.add_scatter(x=w["position"], y=w["hidden_state"], mode="lines", line_shape="hv",
                    line=dict(color=AXIS, width=1), hoverinfo="skip", showlegend=False)
    for k in sorted(results["hidden_state"].unique()):
        s = w[w["hidden_state"] == k]
        label = s["label"] if "label" in s else pd.Series("n/a", index=s.index)
        fig.add_scatter(
            x=s["position"], y=s["hidden_state"], mode="markers", name=f"S{k}",
            marker=dict(color=state_color(k), size=9, line=dict(color=SURFACE, width=2)),
            customdata=np.stack([s["level"], label], axis=1) if len(s) else None,
            hovertemplate="#%{x} → state S%{y}<br>decision: %{customdata[0]}"
                          "<br>dataset label: %{customdata[1]}<extra></extra>",
        )
    fig.update_yaxes(title="hidden state", tickmode="array",
                     tickvals=sorted(results["hidden_state"].unique()),
                     ticktext=[f"S{k}" for k in sorted(results["hidden_state"].unique())])
    fig.update_xaxes(title="connection position")
    _style(fig, "Viterbi path q* = argmax P(Q | O, λ)", 400)
    fig.update_layout(margin=dict(t=100), legend=dict(y=1.02))  # room for a 2-row legend
    return fig


def fig_state_occupancy(results: pd.DataFrame, n_states: int) -> go.Figure:
    counts = results["hidden_state"].value_counts().reindex(range(n_states), fill_value=0)
    fig = go.Figure(go.Bar(
        x=[f"S{k}" for k in counts.index], y=counts.values,
        marker=dict(color=[state_color(k) for k in counts.index], line=dict(color=SURFACE, width=2)),
        hovertemplate="%{x}: %{y:,} connections<extra></extra>",
    ))
    fig.update_yaxes(title="connections")
    return _style(fig, "Connections per decoded hidden state", 340)


def fig_state_vs_label(results: pd.DataFrame) -> go.Figure:
    """Share of each actual traffic type assigned to each hidden state.

    Makes the point that states are NOT labels: one state can mix normal and
    attack traffic, and one attack family can spread over several states.
    """
    tab = pd.crosstab(results["hidden_state"], results["attack_category"])
    share = tab / tab.sum(axis=0)
    fig = go.Figure(go.Heatmap(
        z=share.values, x=list(share.columns), y=[f"S{k}" for k in share.index],
        colorscale=TEXT_RAMP, zmin=0, zmax=1, xgap=2, ygap=2,
        text=np.round(share.values * 100).astype(int), texttemplate="%{text}%",
        textfont=dict(color=TEXT, size=11), customdata=tab.values,
        colorbar=dict(title="share", tickformat=".0%", tickfont=dict(color=TEXT_2)),
        hovertemplate="%{y} holds %{z:.1%} of %{x} traffic (%{customdata:,})<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", title="HMM hidden state (estimated)")
    fig.update_xaxes(title="dataset label (ground truth)")
    return _style(fig, "Hidden states vs. actual labels (column %)", 420)


def fig_emission_means(model, feature_names: list[str]) -> go.Figure:
    mu = model.means_
    lim = float(np.percentile(np.abs(mu), 98)) or 1.0
    fig = go.Figure(go.Heatmap(
        z=mu, x=feature_names, y=[f"S{k}" for k in range(len(mu))],
        colorscale=DIVERGING, zmid=0, zmin=-lim, zmax=lim, xgap=2, ygap=2,
        colorbar=dict(title="μ (z)", tickfont=dict(color=TEXT_2)),
        hovertemplate="%{y} · %{x}<br>μ = %{z:.2f} std. dev.<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-45)
    return _style(fig, "Emission means μⱼ (standardized units)", 440)


def fig_emission_density(model, feature_names: list[str], feature: str,
                         X_sample: np.ndarray | None = None) -> go.Figure:
    """b_j restricted to one feature: N(x; μ_jd, σ²_jd) for every state j."""
    d = feature_names.index(feature)
    mu = model.means_[:, d]
    sd = np.sqrt(np.diagonal(model.covars_, axis1=1, axis2=2)[:, d])
    lo, hi = float((mu - 4 * sd).min()), float((mu + 4 * sd).max())
    xs = np.linspace(lo, hi, 400)
    fig = go.Figure()
    if X_sample is not None:
        fig.add_histogram(x=X_sample[:, d], histnorm="probability density", nbinsx=80,
                          name="observed data", marker_color="#3a4250", opacity=0.9,
                          hovertemplate="density %{y:.3f}<extra>data</extra>")
    for k in range(len(mu)):
        pdf = np.exp(-0.5 * ((xs - mu[k]) / sd[k]) ** 2) / (sd[k] * np.sqrt(2 * np.pi))
        fig.add_scatter(x=xs, y=pdf, mode="lines", name=f"S{k}",
                        line=dict(color=state_color(k), width=2),
                        hovertemplate=f"S{k}: N(μ={mu[k]:.2f}, σ={sd[k]:.2f})<br>x=%{{x:.2f}} → %{{y:.3f}}<extra></extra>")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title=f"{feature} (standardized)")
    fig.update_yaxes(title="density")
    return _style(fig, f"Emission densities bⱼ for “{feature}”", 400)


def fig_bic(table: pd.DataFrame, selected: int) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=table["n_states"], y=table["BIC"], mode="lines+markers", name="BIC",
                    line=dict(color=ACCENT, width=2), marker=dict(size=9, line=dict(color=SURFACE, width=2)),
                    hovertemplate="K=%{x}<br>BIC=%{y:,.0f}<extra></extra>")
    sel = table[table["n_states"] == selected]
    fig.add_scatter(x=sel["n_states"], y=sel["BIC"], mode="markers+text", name="selected",
                    marker=dict(size=15, color=ACCENT, symbol="star", line=dict(color=SURFACE, width=2)),
                    text=[f"K={selected}"], textposition="top center", textfont=dict(color=TEXT),
                    showlegend=False, hoverinfo="skip")
    fig.update_xaxes(title="number of hidden states K", dtick=1)
    fig.update_yaxes(title="BIC (lower is better)")
    return _style(fig, "Model selection with BIC", 340)


# --------------------------------------------------------------------------- #
# Dataset & evaluation
# --------------------------------------------------------------------------- #
def fig_feature_distribution(df: pd.DataFrame, feature: str, log_scale: bool) -> go.Figure:
    values = pd.to_numeric(df[feature], errors="coerce")
    x = np.log1p(values.clip(lower=0)) if log_scale else values
    fig = go.Figure()
    if "is_attack" in df:
        for val, name in [(0, "Actual normal"), (1, "Actual attack")]:
            fig.add_histogram(x=x[df["is_attack"] == val], name=name, nbinsx=60, opacity=0.8,
                              marker=dict(color=TRUTH_COLORS[name], line=dict(color=SURFACE, width=1)))
        fig.update_layout(barmode="overlay")
    else:
        fig.add_histogram(x=x, nbinsx=60, marker_color=ACCENT, name=feature)
    fig.update_xaxes(title=f"log(1 + {feature})" if log_scale else feature)
    fig.update_yaxes(title="connections")
    return _style(fig, f"Traffic distribution: {feature}", 360)


def fig_category_counts(df: pd.DataFrame) -> go.Figure:
    counts = df["attack_category"].value_counts()
    fig = go.Figure(go.Bar(
        x=counts.index, y=counts.values, marker=dict(color=ACCENT, line=dict(color=SURFACE, width=2)),
        text=[f"{v:,}" for v in counts.values], textposition="outside", textfont=dict(color=TEXT_2),
        hovertemplate="%{x}: %{y:,}<extra></extra>",
    ))
    fig.update_yaxes(title="connections")
    return _style(fig, "Dataset labels (ground truth)", 340)


def fig_confusion(cm: np.ndarray, labels=("Normal", "Attack")) -> go.Figure:
    total = cm.sum()
    text = [[f"{v:,}<br>({v / total:.1%})" for v in row] for row in cm]
    fig = go.Figure(go.Heatmap(
        z=cm, x=[f"Predicted {l}" for l in labels], y=[f"Actual {l}" for l in labels],
        colorscale=TEXT_RAMP, text=text, texttemplate="%{text}", textfont=dict(color=TEXT, size=14),
        xgap=3, ygap=3, showscale=False, hovertemplate="%{y} / %{x}: %{z:,}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    return _style(fig, "Confusion matrix (attack = Suspicious or Anomalous)", 380)


def fig_detection_by_category(by_cat: pd.DataFrame) -> go.Figure:
    d = by_cat.reset_index()
    fig = go.Figure(go.Bar(
        x=d["attack_category"], y=d["flagged_rate"],
        marker=dict(color=ACCENT, line=dict(color=SURFACE, width=2)),
        text=[f"{v:.0%}" for v in d["flagged_rate"]], textposition="outside", textfont=dict(color=TEXT_2),
        customdata=d["connections"],
        hovertemplate="%{x}: %{y:.1%} flagged of %{customdata:,}<extra></extra>",
    ))
    fig.update_yaxes(title="share flagged", tickformat=".0%", range=[0, 1.1])
    return _style(fig, "Flagged rate per actual category (Normal = false-positive rate)", 360)
