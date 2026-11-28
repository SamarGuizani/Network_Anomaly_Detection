"""
data_preprocessing.py
=====================
Purpose
    Load the NSL-KDD dataset, clean it, and turn each network connection into a
    numeric observation vector o_t that the Gaussian HMM can model.

Connections to other files
    * models/hmm_model.py    -> consumes the observation matrix X and the
                                sequence `lengths` produced here.
    * detection/anomaly_detection.py -> calls `TrafficPreprocessor.transform`
                                on any new dataset before scoring it.
    * train.py / app.py      -> call `load_dataset` and `read_traffic_csv`.

Run directly to (re)build data/network_traffic.csv from the raw NSL-KDD files:
    python -m preprocessing.data_preprocessing
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DATA_PATH = ROOT / "data" / "network_traffic.csv"

# --------------------------------------------------------------------------- #
# NSL-KDD schema
# --------------------------------------------------------------------------- #
NSL_KDD_FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
NSL_KDD_COLUMNS = NSL_KDD_FEATURES + ["label", "difficulty"]

# Standard mapping of NSL-KDD attack names to the four attack families.
ATTACK_CATEGORIES = {
    "DoS": ["back", "land", "neptune", "pod", "smurf", "teardrop", "apache2",
            "mailbomb", "processtable", "udpstorm", "worm"],
    "Probe": ["ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"],
    "R2L": ["ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy",
            "warezclient", "warezmaster", "sendmail", "named", "snmpgetattack",
            "snmpguess", "xlock", "xsnoop", "httptunnel"],
    "U2R": ["buffer_overflow", "loadmodule", "perl", "rootkit", "ps",
            "sqlattack", "xterm"],
}
_ATTACK_TO_CATEGORY = {a: c for c, attacks in ATTACK_CATEGORIES.items() for a in attacks}

# --------------------------------------------------------------------------- #
# Features used by the HMM
# --------------------------------------------------------------------------- #
# Heavy-tailed counts/volumes: log(1+x) makes them closer to Gaussian.
LOG_FEATURES = ["duration", "src_bytes", "dst_bytes", "count", "srv_count",
                "dst_host_count", "dst_host_srv_count"]
# Rates in [0, 1] and binary flags: used as they are.
RATE_FEATURES = ["logged_in", "serror_rate", "rerror_rate", "same_srv_rate",
                 "diff_srv_rate", "dst_host_same_srv_rate",
                 "dst_host_diff_srv_rate", "dst_host_serror_rate",
                 "dst_host_rerror_rate"]
NUMERIC_FEATURES = LOG_FEATURES + RATE_FEATURES
# Categorical variables -> one-hot encoding with a fixed set of categories.
CATEGORICAL_FEATURES = {
    "protocol_type": ["tcp", "udp", "icmp"],
    "flag": ["SF", "S0", "REJ", "RST", "OTHER"],
}

# How the project's "traffic concepts" map to NSL-KDD columns.
# NSL-KDD has no raw packet counter, so it is reported as not available.
FEATURE_DESCRIPTIONS = {
    "duration": "Connection duration (seconds)",
    "src_bytes": "Data transferred: bytes source -> destination",
    "dst_bytes": "Data transferred: bytes destination -> source",
    "count": "Number of connections to the same host (last 2 s)",
    "srv_count": "Number of connections to the same service (last 2 s)",
    "dst_host_count": "Connections to the same destination host (last 100)",
    "dst_host_srv_count": "Connections to the same host+service (last 100)",
    "logged_in": "1 if the login succeeded",
    "serror_rate": "Share of connections with SYN errors",
    "rerror_rate": "Share of connections with REJ errors",
    "same_srv_rate": "Share of connections to the same service",
    "diff_srv_rate": "Share of connections to different services",
    "dst_host_same_srv_rate": "Same as above, over the last 100 connections",
    "dst_host_diff_srv_rate": "Same as above, over the last 100 connections",
    "dst_host_serror_rate": "SYN-error share, last 100 connections to host",
    "dst_host_rerror_rate": "REJ-error share, last 100 connections to host",
    "protocol_type": "Transport protocol (tcp / udp / icmp)",
    "flag": "Connection status flag (SF = normal completion, S0 = no reply ...)",
}


def _group_flag(flag: pd.Series) -> pd.Series:
    """Reduce the 11 NSL-KDD flags to 5 groups (keeps the one-hot small)."""
    flag = flag.astype(str).str.upper().str.strip()
    out = pd.Series("OTHER", index=flag.index)
    out[flag == "SF"] = "SF"
    out[flag == "S0"] = "S0"
    out[flag == "REJ"] = "REJ"
    out[flag.str.startswith("RST")] = "RST"
    return out


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def add_label_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add `attack_category` and binary `is_attack` when a `label` column exists.

    These are GROUND-TRUTH labels from the dataset. The HMM never sees them when
    scoring; they are only used to select normal training data and to evaluate.
    """
    if "label" not in df.columns:
        return df
    df = df.copy()
    df["label"] = df["label"].astype(str).str.strip().str.rstrip(".")
    df["attack_category"] = df["label"].map(_ATTACK_TO_CATEGORY)
    df.loc[df["label"] == "normal", "attack_category"] = "Normal"
    df["attack_category"] = df["attack_category"].fillna("Other attack")
    df["is_attack"] = (df["label"] != "normal").astype(int)
    return df


def load_raw_nsl_kdd(path: Path) -> pd.DataFrame:
    """Read a raw NSL-KDD file (no header, 43 columns)."""
    df = pd.read_csv(path, header=None, names=NSL_KDD_COLUMNS)
    return add_label_columns(df)


def prepare_dataset(raw_dir: Path = RAW_DIR, out_path: Path = DATA_PATH) -> pd.DataFrame:
    """Merge KDDTrain+ and KDDTest+ into one CSV with a `split` column.

    The original row order is preserved (`record_id`), because the HMM treats the
    rows as an ordered observation sequence.
    """
    train = load_raw_nsl_kdd(raw_dir / "KDDTrain+.txt")
    test = load_raw_nsl_kdd(raw_dir / "KDDTest+.txt")
    train.insert(0, "split", "train")
    test.insert(0, "split", "test")
    df = pd.concat([train, test], ignore_index=True)
    df.insert(0, "record_id", np.arange(len(df)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load data/network_traffic.csv, building it from the raw files if needed."""
    if not Path(path).exists():
        return prepare_dataset(out_path=Path(path))
    return add_label_columns(pd.read_csv(path))


def read_traffic_csv(file) -> pd.DataFrame:
    """Read a user-uploaded CSV, with or without a header row.

    Accepts the project CSV format, or raw NSL-KDD files (41, 42 or 43 columns
    without header).
    """
    df = pd.read_csv(file)
    if "src_bytes" not in df.columns:
        if hasattr(file, "seek"):
            file.seek(0)
        df = pd.read_csv(file, header=None)
        n = df.shape[1]
        if n in (41, 42, 43):
            df.columns = NSL_KDD_COLUMNS[:n]
        else:
            raise ValueError(
                f"Unrecognised format: {n} columns and no 'src_bytes' header. "
                "Upload an NSL-KDD file or a CSV with NSL-KDD column names."
            )
    return add_label_columns(df)


def dataset_summary(df: pd.DataFrame) -> dict:
    """Basic quality report shown on the Dataset page."""
    required = NUMERIC_FEATURES + list(CATEGORICAL_FEATURES)
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_required_columns": [c for c in required if c not in df.columns],
        "has_labels": "is_attack" in df.columns,
    }


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
class TrafficPreprocessor:
    """Cleans a traffic DataFrame and turns it into standardized vectors.

    Steps (all parameters learned in `fit` on the TRAINING data only):
      1. Coerce numeric columns, replace +/-inf, impute missing values with the
         training median (numeric) or 'OTHER' (categorical).
      2. log(1 + x) on heavy-tailed volume/count features.
      3. One-hot encode protocol_type and grouped flag.
      4. Standardize: z = (x - mean) / std.
    """

    def __init__(self) -> None:
        self.medians_: dict[str, float] = {}
        self.scaler_ = StandardScaler()
        self.feature_names_: list[str] = []

    # -- internal ---------------------------------------------------------- #
    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for col in NUMERIC_FEATURES:
            values = pd.to_numeric(df[col], errors="coerce") if col in df else np.nan
            values = pd.Series(values, index=df.index).replace([np.inf, -np.inf], np.nan)
            fill = self.medians_.get(col, values.median())
            out[col] = values.fillna(0.0 if pd.isna(fill) else fill).clip(lower=0)
        out["protocol_type"] = (
            df["protocol_type"].astype(str).str.lower().str.strip()
            if "protocol_type" in df else "OTHER"
        )
        out["flag"] = _group_flag(df["flag"]) if "flag" in df else "OTHER"
        return out

    def _engineer(self, clean: pd.DataFrame) -> pd.DataFrame:
        feats = clean[NUMERIC_FEATURES].copy()
        feats[LOG_FEATURES] = np.log1p(feats[LOG_FEATURES])
        for col, cats in CATEGORICAL_FEATURES.items():
            for cat in cats:
                feats[f"{col}={cat}"] = (clean[col] == cat).astype(float)
        return feats

    # -- public ------------------------------------------------------------ #
    def fit(self, df: pd.DataFrame) -> "TrafficPreprocessor":
        raw = self._clean(df)
        self.medians_ = raw[NUMERIC_FEATURES].median().to_dict()
        feats = self._engineer(raw)
        self.feature_names_ = list(feats.columns)
        self.scaler_.fit(feats.values)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        feats = self._engineer(self._clean(df))
        return self.scaler_.transform(feats[self.feature_names_].values)

    def inverse_feature_values(self, z: np.ndarray) -> pd.DataFrame:
        """Map standardized vectors back to readable units (undo z-score + log)."""
        x = pd.DataFrame(self.scaler_.inverse_transform(z), columns=self.feature_names_)
        x[LOG_FEATURES] = np.expm1(x[LOG_FEATURES])
        return x


def make_lengths(n_obs: int, seq_len: int) -> np.ndarray:
    """Cut an ordered series of n_obs observations into consecutive sequences.

    hmmlearn expects the concatenated matrix X plus a `lengths` array; the
    forward recursion restarts (from pi) at the start of each sequence.
    """
    if n_obs <= 0:
        return np.array([], dtype=int)
    n_full, rest = divmod(n_obs, seq_len)
    lengths = [seq_len] * n_full + ([rest] if rest else [])
    return np.asarray(lengths, dtype=int)


if __name__ == "__main__":
    data = prepare_dataset()
    print(f"Wrote {DATA_PATH} - {len(data):,} rows")
    print(data.groupby(["split", "attack_category"]).size().unstack(fill_value=0))
