"""
data_preprocessing.py
=====================
Rôle
    Charger les données réseau (NSL-KDD ou un CSV importé), les nettoyer et
    transformer chaque connexion en un vecteur numérique o_t que le HMM
    gaussien peut modéliser.

Liens avec les autres fichiers
    * models/hmm_model.py            -> reçoit la matrice X et les `lengths`
    * detection/anomaly_detection.py -> appelle TrafficPreprocessor.transform
    * train.py / app.py              -> load_dataset, read_traffic_csv, ...

Exécution directe (reconstruit data/network_traffic.csv) :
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
# Schéma NSL-KDD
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

# Correspondance standard : nom d'attaque NSL-KDD -> famille d'attaque.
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
# Variables utilisées par défaut (NSL-KDD)
# --------------------------------------------------------------------------- #
# Volumes / comptages à queue lourde : log(1+x) les rend plus proches d'une gaussienne.
LOG_FEATURES = ["duration", "src_bytes", "dst_bytes", "count", "srv_count",
                "dst_host_count", "dst_host_srv_count"]
RATE_FEATURES = ["logged_in", "serror_rate", "rerror_rate", "same_srv_rate",
                 "diff_srv_rate", "dst_host_same_srv_rate",
                 "dst_host_diff_srv_rate", "dst_host_serror_rate",
                 "dst_host_rerror_rate"]
NUMERIC_FEATURES = LOG_FEATURES + RATE_FEATURES
CATEGORICAL_FEATURES = ["protocol_type", "flag"]

# Colonnes qui ne sont jamais des variables d'entrée.
NON_FEATURE_COLUMNS = {"record_id", "split", "label", "difficulty", "attack_category",
                       "is_attack", "attack_cat", "class", "attack"}
LABEL_CANDIDATES = ["label", "class", "attack_cat", "attack"]
NORMAL_VALUES = {"normal", "benign", "0", "0.0", "none"}

FEATURE_DESCRIPTIONS = {
    "duration": "Durée de la connexion (s)",
    "src_bytes": "Données transférées : octets source → destination",
    "dst_bytes": "Données transférées : octets destination → source",
    "count": "Nombre de connexions vers le même hôte (2 dernières s)",
    "srv_count": "Nombre de connexions vers le même service (2 dernières s)",
    "dst_host_count": "Connexions vers le même hôte (100 dernières)",
    "dst_host_srv_count": "Connexions vers le même hôte + service (100 dernières)",
    "logged_in": "1 si l'authentification a réussi",
    "serror_rate": "Part des connexions avec erreur SYN",
    "rerror_rate": "Part des connexions rejetées (REJ)",
    "same_srv_rate": "Part des connexions vers le même service",
    "diff_srv_rate": "Part des connexions vers des services différents",
    "dst_host_same_srv_rate": "Idem, sur les 100 dernières connexions",
    "dst_host_diff_srv_rate": "Idem, sur les 100 dernières connexions",
    "dst_host_serror_rate": "Part d'erreurs SYN vers l'hôte (100 dernières)",
    "dst_host_rerror_rate": "Part de rejets vers l'hôte (100 dernières)",
    "protocol_type": "Protocole de transport (tcp / udp / icmp)",
    "flag": "État de la connexion (SF = terminée normalement, S0 = sans réponse…)",
}


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
def find_label_column(df: pd.DataFrame) -> str | None:
    lower = {c.strip().lower(): c for c in df.columns}
    return next((lower[c] for c in LABEL_CANDIDATES if c in lower), None)


def add_label_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute `label`, `attack_category` et `is_attack` (0/1) si une colonne de
    vérité terrain existe (label, Label, class, attack_cat…).

    Ce sont les étiquettes du DATASET. Le HMM ne les voit jamais pour calculer
    les scores : elles servent uniquement à choisir le trafic normal
    d'entraînement et à évaluer les résultats.
    """
    col = find_label_column(df)
    if col is None:
        return df
    df = df.copy()
    lab = df[col].astype(str).str.strip().str.rstrip(".")
    df["label"] = lab
    df["is_attack"] = (~lab.str.lower().isin(NORMAL_VALUES)).astype(int)
    source = df["attack_cat"].astype(str).str.strip() if "attack_cat" in df else lab
    cat = source.map(_ATTACK_TO_CATEGORY).fillna(source)
    cat[df["is_attack"] == 0] = "Normal"
    top = cat.value_counts().index[:8]
    df["attack_category"] = cat.where(cat.isin(top), "Autre attaque")
    return df


def load_raw_nsl_kdd(path: Path) -> pd.DataFrame:
    """Lit un fichier NSL-KDD brut (sans en-tête, 43 colonnes)."""
    return add_label_columns(pd.read_csv(path, header=None, names=NSL_KDD_COLUMNS))


def prepare_dataset(raw_dir: Path = RAW_DIR, out_path: Path = DATA_PATH) -> pd.DataFrame:
    """Fusionne KDDTrain+ et KDDTest+ dans un CSV avec une colonne `split`.
    L'ordre des lignes est conservé : le HMM lit les connexions comme une séquence."""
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
    """Charge data/network_traffic.csv (le construit depuis data/raw si besoin)."""
    if not Path(path).exists():
        return prepare_dataset(out_path=Path(path))
    return add_label_columns(pd.read_csv(path))


def read_traffic_csv(file) -> pd.DataFrame:
    """Lit un CSV importé, avec ou sans ligne d'en-tête.
    Les fichiers NSL-KDD bruts (41, 42 ou 43 colonnes sans en-tête) sont reconnus."""
    df = pd.read_csv(file, low_memory=False)
    numeric_names = sum(str(c).replace(".", "").isdigit() for c in df.columns)
    if numeric_names > len(df.columns) / 2:  # la 1re ligne était des données
        if hasattr(file, "seek"):
            file.seek(0)
        df = pd.read_csv(file, header=None, low_memory=False)
        if df.shape[1] in (41, 42, 43):
            df.columns = NSL_KDD_COLUMNS[:df.shape[1]]
        else:
            df.columns = [f"col_{i}" for i in range(df.shape[1])]
    df.columns = [str(c).strip() for c in df.columns]
    return add_label_columns(df)


def candidate_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Colonnes numériques et catégorielles utilisables comme variables."""
    usable = [c for c in df.columns if c not in NON_FEATURE_COLUMNS]
    numeric = [c for c in usable if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 1]
    categorical = [c for c in usable if c not in numeric and 1 < df[c].nunique() <= 50]
    return numeric, categorical


def default_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Sélection par défaut : les variables NSL-KDD si présentes, sinon jusqu'à
    15 colonnes numériques."""
    numeric, categorical = candidate_columns(df)
    nsl_num = [c for c in NUMERIC_FEATURES if c in numeric]
    if len(nsl_num) >= 5:
        return nsl_num, [c for c in CATEGORICAL_FEATURES if c in categorical]
    return numeric[:15], []


def dataset_summary(df: pd.DataFrame) -> dict:
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "has_labels": "is_attack" in df.columns,
    }


# --------------------------------------------------------------------------- #
# Ingénierie des variables
# --------------------------------------------------------------------------- #
class TrafficPreprocessor:
    """Nettoie un DataFrame de trafic et le transforme en vecteurs standardisés.

    Étapes (tous les paramètres sont appris dans `fit` sur la partie
    ENTRAÎNEMENT uniquement) :
      1. conversion en nombres, ±inf -> manquant, imputation par la médiane
         (numérique) ou 'OTHER' (catégoriel) ;
      2. log(1 + x) sur les variables positives à queue lourde ;
      3. encodage one-hot des variables catégorielles (6 modalités les plus
         fréquentes + OTHER) ;
      4. standardisation z = (x - moyenne) / écart-type.
    """

    def __init__(self, numeric_features: list[str] | None = None,
                 categorical_features: list[str] | None = None, top_categories: int = 6) -> None:
        self.numeric_features = list(numeric_features if numeric_features is not None else NUMERIC_FEATURES)
        self.categorical_features = list(categorical_features if categorical_features is not None
                                         else CATEGORICAL_FEATURES)
        self.top_categories = top_categories
        self.medians_: dict[str, float] = {}
        self.log_features_: list[str] = []
        self.categories_: dict[str, list[str]] = {}
        self.scaler_ = StandardScaler()
        self.feature_names_: list[str] = []

    def _numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for col in self.numeric_features:
            values = pd.to_numeric(df[col], errors="coerce") if col in df else pd.Series(np.nan, index=df.index)
            out[col] = values.replace([np.inf, -np.inf], np.nan)
        return out

    def _categorical(self, df: pd.DataFrame, col: str) -> pd.Series:
        if col not in df:
            return pd.Series("OTHER", index=df.index)
        return df[col].astype(str).str.strip().replace({"nan": "OTHER", "": "OTHER", "None": "OTHER"})

    def _engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        num = self._numeric(df)
        feats = num.fillna(pd.Series(self.medians_)).fillna(0.0)
        for col in self.log_features_:
            feats[col] = np.log1p(feats[col].clip(lower=0))
        for col, cats in self.categories_.items():
            values = self._categorical(df, col)
            values = values.where(values.isin(cats), "OTHER")
            for cat in cats + ["OTHER"]:
                feats[f"{col}={cat}"] = (values == cat).astype(float)
        return feats

    def fit(self, df: pd.DataFrame) -> "TrafficPreprocessor":
        num = self._numeric(df)
        self.medians_ = num.median().fillna(0.0).to_dict()
        self.log_features_ = [
            c for c in self.numeric_features
            if c in LOG_FEATURES or (num[c].min() >= 0 and num[c].max() > 10 and num[c].skew() > 2)
        ]
        self.categories_ = {
            col: [c for c in self._categorical(df, col).value_counts().index[:self.top_categories] if c != "OTHER"]
            for col in self.categorical_features
        }
        feats = self._engineer(df)
        self.feature_names_ = list(feats.columns)
        self.scaler_.fit(feats.values)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        feats = self._engineer(df)
        return self.scaler_.transform(feats[self.feature_names_].values)


def make_lengths(n_obs: int, seq_len: int) -> np.ndarray:
    """Découpe une série ordonnée de n_obs observations en séquences consécutives.
    hmmlearn attend la matrice X concaténée + un tableau `lengths` ; la récursion
    Forward repart de π au début de chaque séquence."""
    if n_obs <= 0:
        return np.array([], dtype=int)
    n_full, rest = divmod(n_obs, seq_len)
    return np.asarray([seq_len] * n_full + ([rest] if rest else []), dtype=int)


if __name__ == "__main__":
    data = prepare_dataset()
    print(f"Écrit {DATA_PATH} - {len(data):,} lignes")
    print(data.groupby(["split", "attack_category"]).size().unstack(fill_value=0))
