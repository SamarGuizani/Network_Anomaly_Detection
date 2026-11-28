"""
anomaly_detection.py
====================
Purpose
    Turn HMM probabilities into decisions.

    The HMM is a model of NORMAL traffic. For every connection o_t we compute
    the Forward-algorithm score

        s_t = log P(o_t | o_1, ..., o_{t-1}, lambda)

    i.e. how probable the new observation is given everything seen before in
    its sequence. Rare (low-probability) connections are suspicious.

    Thresholds are percentiles of s_t on held-out NORMAL validation traffic:
        s_t <  tau_anomalous  (1st percentile)  -> Anomalous
        s_t <  tau_suspicious (5th percentile)  -> Suspicious
        otherwise                                -> Normal
    By construction, about 5% of genuinely normal connections are flagged
    (expected false-positive rate), and the user can tune both percentiles.

    At the sequence level, the average score of a sequence
    (1/T) log P(O | lambda) is compared with the same percentile on validation
    sequences to flag unusual sequences.

Connections to other files
    * models/hmm_model.py         -> forward_log, viterbi
    * preprocessing/...           -> TrafficPreprocessor (inside the bundle)
    * train.py                    -> calibrate_thresholds, evaluate
    * app.py / visualization/...  -> analyze_traffic results table
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from models.hmm_model import forward_log, viterbi
from preprocessing.data_preprocessing import make_lengths

LEVELS = ["Normal", "Suspicious", "Anomalous"]


def calibrate_thresholds(val_scores: np.ndarray, val_seq_scores: np.ndarray,
                         suspicious_pct: float = 5.0, anomalous_pct: float = 1.0) -> dict:
    """Percentile thresholds computed on normal validation traffic only."""
    return {
        "suspicious_pct": suspicious_pct,
        "anomalous_pct": anomalous_pct,
        "suspicious": float(np.percentile(val_scores, suspicious_pct)),
        "anomalous": float(np.percentile(val_scores, anomalous_pct)),
        "sequence": float(np.percentile(val_seq_scores, suspicious_pct)),
    }


def thresholds_from_bundle(bundle: dict, suspicious_pct: float, anomalous_pct: float) -> dict:
    """Re-compute thresholds for user-chosen percentiles (sidebar sliders)."""
    return calibrate_thresholds(bundle["val_scores"], bundle["val_seq_scores"],
                                suspicious_pct, anomalous_pct)


def classify(scores: np.ndarray, thresholds: dict) -> np.ndarray:
    levels = np.full(len(scores), "Normal", dtype=object)
    levels[scores < thresholds["suspicious"]] = "Suspicious"
    levels[scores < thresholds["anomalous"]] = "Anomalous"
    return levels


def analyze_traffic(bundle: dict, df: pd.DataFrame, thresholds: dict | None = None) -> pd.DataFrame:
    """Score and classify every connection of `df` (kept in its row order).

    Returns one row per connection with:
      score            log P(o_t | o_<t)   (Forward algorithm)
      hidden_state     Viterbi state       (model's estimate, NOT a label)
      state_confidence P(q_t = state | o_1..o_t)
      sequence_id / sequence_score / unusual_sequence
      level            Normal / Suspicious / Anomalous
    plus the ground-truth columns if the dataset has labels.
    """
    thresholds = thresholds or bundle["thresholds"]
    model, prep = bundle["model"], bundle["preprocessor"]
    X = prep.transform(df)
    lengths = make_lengths(len(X), bundle["seq_len"])

    cond, filtered, seq_ll = forward_log(model, X, lengths)
    states, _ = viterbi(model, X, lengths)

    seq_id = np.repeat(np.arange(len(lengths)), lengths)
    seq_score = np.repeat(seq_ll / lengths, lengths)

    out = pd.DataFrame({
        "position": np.arange(len(df)),
        "score": cond,
        "hidden_state": states,
        "state_confidence": filtered[np.arange(len(X)), states],
        "sequence_id": seq_id,
        "sequence_score": seq_score,
        "unusual_sequence": seq_score < thresholds["sequence"],
        "level": classify(cond, thresholds),
    }, index=df.index)
    keep = [c for c in ["protocol_type", "service", "flag", "duration", "src_bytes",
                        "dst_bytes", "count", "label", "attack_category", "is_attack"]
            if c in df.columns]
    return pd.concat([df[keep], out], axis=1)


def sequence_table(results: pd.DataFrame) -> pd.DataFrame:
    """One row per sequence: average score and share of flagged connections."""
    agg = {"sequence_score": "first", "unusual_sequence": "first",
           "level": lambda s: (s != "Normal").mean(), "position": ["min", "max"]}
    if "is_attack" in results:
        agg["is_attack"] = "mean"
    t = results.groupby("sequence_id").agg(agg)
    t.columns = ["avg_loglik", "unusual", "flagged_share", "first_record", "last_record"] + \
                (["true_attack_share"] if "is_attack" in results else [])
    return t.reset_index()


def evaluate(results: pd.DataFrame) -> dict | None:
    """Compare HMM decisions with dataset labels (only if labels exist).

    Binary view: prediction "attack" = Suspicious or Anomalous.
    ROC-AUC uses -score as a continuous anomaly score (threshold-free).
    """
    if "is_attack" not in results:
        return None
    y = results["is_attack"].values
    pred = (results["level"] != "Normal").astype(int).values
    strict = (results["level"] == "Anomalous").astype(int).values
    metrics = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]),
        "strict_precision": precision_score(y, strict, zero_division=0),
        "strict_recall": recall_score(y, strict, zero_division=0),
        "level_vs_truth": pd.crosstab(
            results["level"], results["is_attack"].map({0: "Actual normal", 1: "Actual attack"})
        ).reindex(index=LEVELS, columns=["Actual normal", "Actual attack"], fill_value=0),
        "roc_auc": roc_auc_score(y, -results["score"].values) if len(set(y)) == 2 else float("nan"),
    }
    if "attack_category" in results:
        metrics["by_category"] = (
            results.assign(flagged=pred)
            .groupby("attack_category")
            .agg(connections=("flagged", "size"), flagged_rate=("flagged", "mean"))
            .sort_values("connections", ascending=False)
        )
    return metrics
