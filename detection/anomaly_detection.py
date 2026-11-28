"""
anomaly_detection.py
====================
Rôle
    Transformer les probabilités du HMM en décisions.

    Le HMM est un modèle du trafic NORMAL. Pour chaque connexion o_t :

        log-vraisemblance   s_t = log P(o_t | o_1, ..., o_{t-1}, λ)   (Forward)
        score d'anomalie    a_t = -s_t      (plus il est grand, plus c'est rare)

    Les seuils sont des quantiles du score d'anomalie sur le trafic NORMAL de
    validation (jamais utilisé pour l'apprentissage) :
        a_t > quantile 0,99  -> Anomalie
        a_t > quantile 0,95  -> Suspect
        sinon                -> Normal
    Par construction, environ 5 % du trafic réellement normal est signalé :
    c'est le taux de fausses alertes attendu, réglable dans l'interface.

    Au niveau séquence : une séquence est inhabituelle si sa log-vraisemblance
    moyenne (1/T) log P(O | λ) est sous le 5e percentile des séquences normales.

Liens
    * models/hmm_model.py -> forward_log, viterbi
    * train.py, app.py    -> analyze_traffic, apply_thresholds, evaluate
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from models.hmm_model import forward_log, viterbi
from preprocessing.data_preprocessing import make_lengths

LEVELS = ["Normal", "Suspect", "Anomalie"]


def calibrate_thresholds(val_scores: np.ndarray, val_seq_scores: np.ndarray,
                         q_suspect: float = 0.95, q_anomaly: float = 0.99) -> dict:
    """Seuils sur le score d'anomalie (= -log-vraisemblance) du trafic normal de validation."""
    anomaly = -np.asarray(val_scores)
    return {
        "q_suspect": q_suspect,
        "q_anomaly": q_anomaly,
        "suspect": float(np.quantile(anomaly, q_suspect)),
        "anomaly": float(np.quantile(anomaly, q_anomaly)),
        "sequence": float(np.quantile(-np.asarray(val_seq_scores), 0.95)),
    }


def thresholds_from_bundle(bundle: dict, q_suspect: float, q_anomaly: float) -> dict:
    return calibrate_thresholds(bundle["val_scores"], bundle["val_seq_scores"], q_suspect, q_anomaly)


def classify(anomaly_score: np.ndarray, thresholds: dict) -> np.ndarray:
    levels = np.full(len(anomaly_score), "Normal", dtype=object)
    levels[anomaly_score > thresholds["suspect"]] = "Suspect"
    levels[anomaly_score > thresholds["anomaly"]] = "Anomalie"
    return levels


def apply_thresholds(results: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """Reclasse des résultats déjà calculés avec de nouveaux seuils (sans réentraîner)."""
    out = results.copy()
    out["level"] = classify(out["anomaly_score"].values, thresholds)
    out["unusual_sequence"] = -out["sequence_score"] > thresholds["sequence"]
    return out


def analyze_traffic(bundle: dict, df: pd.DataFrame, thresholds: dict | None = None) -> pd.DataFrame:
    """Score et classe chaque connexion de `df` (dans l'ordre des lignes).

    Colonnes produites :
      log_likelihood   log P(o_t | o_<t)       (algorithme Forward)
      anomaly_score    -log_likelihood
      hidden_state     état de Viterbi         (estimation du modèle, PAS un label)
      state_confidence P(q_t = état | o_1..o_t)
      sequence_id / sequence_score / unusual_sequence
      level            Normal / Suspect / Anomalie
    + les colonnes de vérité terrain si le dataset en possède.
    """
    model, prep = bundle["model"], bundle["preprocessor"]
    X = prep.transform(df)
    lengths = make_lengths(len(X), bundle["seq_len"])
    cond, filtered, seq_ll = forward_log(model, X, lengths)
    states, _ = viterbi(model, X, lengths)

    out = pd.DataFrame({
        "position": np.arange(len(df)),
        "log_likelihood": cond,
        "anomaly_score": -cond,
        "hidden_state": states,
        "state_confidence": filtered[np.arange(len(X)), states],
        "sequence_id": np.repeat(np.arange(len(lengths)), lengths),
        "sequence_score": np.repeat(seq_ll / lengths, lengths),
    }, index=df.index)
    keep = [c for c in ["label", "attack_category", "is_attack"] + prep.numeric_features[:6]
            + prep.categorical_features if c in df.columns]
    out = pd.concat([out, df[list(dict.fromkeys(keep))]], axis=1)
    return apply_thresholds(out, thresholds or bundle["thresholds"])


def sequence_table(results: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par séquence : log-vraisemblance moyenne et part signalée."""
    g = results.groupby("sequence_id")
    t = pd.DataFrame({
        "premiere_connexion": g["position"].min(),
        "derniere_connexion": g["position"].max(),
        "loglik_moyenne": g["sequence_score"].first(),
        "inhabituelle": g["unusual_sequence"].first(),
        "part_signalee": g["level"].apply(lambda s: (s != "Normal").mean()),
    })
    if "is_attack" in results:
        t["part_attaques_reelles"] = g["is_attack"].mean()
    return t.reset_index()


def evaluate(results: pd.DataFrame) -> dict | None:
    """Compare les décisions du HMM aux labels du dataset (si disponibles).

    Vue binaire : « attaque prédite » = Suspect ou Anomalie.
    ROC-AUC : utilise le score d'anomalie continu (indépendant des seuils).
    """
    if "is_attack" not in results or len(results) == 0:
        return None
    y = results["is_attack"].values
    pred = (results["level"] != "Normal").astype(int).values
    strict = (results["level"] == "Anomalie").astype(int).values
    m = {
        "n": len(results),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]),
        "strict_precision": precision_score(y, strict, zero_division=0),
        "strict_recall": recall_score(y, strict, zero_division=0),
        "false_positive_rate": float(pred[y == 0].mean()) if (y == 0).any() else float("nan"),
        "roc_auc": roc_auc_score(y, results["anomaly_score"].values) if len(set(y)) == 2 else float("nan"),
        "level_vs_truth": pd.crosstab(
            results["level"], results["is_attack"].map({0: "Normal réel", 1: "Attaque réelle"})
        ).reindex(index=LEVELS, columns=["Normal réel", "Attaque réelle"], fill_value=0),
    }
    if "attack_category" in results:
        m["by_category"] = (
            results.assign(flagged=pred).groupby("attack_category")
            .agg(connexions=("flagged", "size"), taux_signale=("flagged", "mean"))
            .sort_values("connexions", ascending=False)
        )
    return m
