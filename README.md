# Network Anomaly Detection Using Hidden Markov Models (HMM)

An academic project for a **Probability Modeling** course. A Gaussian Hidden Markov Model learns the
probability law of *normal* network traffic (NSL-KDD); connections that are improbable under that law are
classified as **Normal**, **Suspicious** or **Anomalous**. Everything runs in Python with a Streamlit dashboard.

---

## 1. Architecture

```text
            ┌──────────────────────────┐
 NSL-KDD ──►│ preprocessing/           │  clean · impute · log(1+x) · one-hot · z-score
 (CSV)      │ data_preprocessing.py    │  keep row order → sequences of 100 connections
            └────────────┬─────────────┘
                         │ X (T×24), lengths
            ┌────────────▼─────────────┐
            │ models/hmm_model.py      │  Gaussian HMM λ=(π,A,B), Baum-Welch (hmmlearn)
            │                          │  BIC model selection · own Forward & Viterbi
            └────────────┬─────────────┘
                         │ log P(oₜ|o₁..ₜ₋₁), Viterbi states
            ┌────────────▼─────────────┐
            │ detection/               │  percentile thresholds on normal validation data
            │ anomaly_detection.py     │  → Normal / Suspicious / Anomalous · metrics
            └────────────┬─────────────┘
                         │ results table
            ┌────────────▼─────────────┐
            │ visualization/dashboard  │  dark theme + Plotly figures
            │ app.py (Streamlit)       │  6 pages, sidebar navigation
            └──────────────────────────┘
   train.py  = runs the whole pipeline and saves models/trained_model.pkl
```

```text
Network_Anomaly_Detection/
├── app.py                         Streamlit app (entry point)
├── train.py                       training pipeline (CLI + used by the app)
├── data/
│   ├── raw/KDDTrain+.txt          original NSL-KDD files
│   ├── raw/KDDTest+.txt
│   └── network_traffic.csv        merged dataset with header + split column
├── models/
│   ├── hmm_model.py               HMM, BIC, Forward, Viterbi, persistence
│   └── trained_model.pkl          saved bundle (model + preprocessor + thresholds)
├── preprocessing/data_preprocessing.py
├── detection/anomaly_detection.py
├── visualization/dashboard.py
├── assets/logo.png
├── .streamlit/config.toml         dark theme
├── requirements.txt
└── README.md
```

| File | Purpose | Connected to |
|---|---|---|
| `preprocessing/data_preprocessing.py` | Loads NSL-KDD, builds `network_traffic.csv`, `TrafficPreprocessor` (cleaning, encoding, scaling), `make_lengths` (sequences) | used by `train.py`, `detection`, `app.py` |
| `models/hmm_model.py` | `FlooredGaussianHMM`, `train_hmm`, `select_n_states` (BIC), `emission_log_prob`, `forward_log`, `viterbi`, `describe_states`, `save/load_bundle` | uses preprocessing output; used by `detection`, `train.py` |
| `detection/anomaly_detection.py` | `calibrate_thresholds`, `analyze_traffic` (scores + states + levels), `evaluate`, `sequence_table` | uses `hmm_model`; used by `train.py`, `app.py` |
| `visualization/dashboard.py` | CSS theme, metric cards, every Plotly chart | used by `app.py` |
| `train.py` | full pipeline: preprocess → BIC → train → verify → calibrate → evaluate → save | uses all modules |
| `app.py` | Streamlit UI: Dashboard, Dataset, HMM Model, Anomaly Detection, Evaluation, Theory | uses all modules |

---

## 2. Installation (Windows, VS Code)

Requires **Python 3.10 – 3.12** (hmmlearn ships wheels for these versions).

```powershell
cd Network_Anomaly_Detection
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

(With [uv](https://docs.astral.sh/uv/): `uv venv .venv --python 3.12` then `uv pip install -r requirements.txt`.)

In VS Code: *Ctrl+Shift+P → Python: Select Interpreter →* `.venv\Scripts\python.exe`.

macOS / Linux: `source .venv/bin/activate` instead of `.venv\Scripts\activate`.

## 3. Execution

```powershell
# (optional) rebuild data/network_traffic.csv from data/raw
python -m preprocessing.data_preprocessing

# (optional) retrain the model – about 40 s; prints BIC table, states, metrics
python train.py              # K chosen by BIC among 2..8
python train.py --states 4   # fixed K

# start the application
streamlit run app.py
```

The app opens at <http://localhost:8501>. A trained model is already included. If
`models/trained_model.pkl` is missing, the app shows a **Train** button.

If the raw files are missing, download `KDDTrain+.txt` and `KDDTest+.txt` (NSL-KDD, University of
New Brunswick – <https://www.unb.ca/cic/datasets/nsl.html>) into `data/raw/`.

---

## 4. Data preparation

* **Dataset**: NSL-KDD. KDDTrain+ = 125 973 connections (67 343 normal), KDDTest+ = 22 544 connections
  (9 711 normal), which include attack types absent from the training set.
* **Selected features (24 dimensions after encoding)**

| Course concept | NSL-KDD features |
|---|---|
| Data transferred | `src_bytes`, `dst_bytes` |
| Number of connections | `count`, `srv_count`, `dst_host_count`, `dst_host_srv_count` |
| Connection duration | `duration` |
| Connection behaviour | `logged_in`, `serror_rate`, `rerror_rate`, `same_srv_rate`, `diff_srv_rate`, `dst_host_same_srv_rate`, `dst_host_diff_srv_rate`, `dst_host_serror_rate`, `dst_host_rerror_rate` |
| Categorical | `protocol_type` (one-hot, 3), `flag` grouped into SF/S0/REJ/RST/OTHER (one-hot, 5) |

  NSL-KDD has **no packet-count field**; volume is measured in bytes.
* **Cleaning**: non-numeric / infinite values become missing values, which are imputed with the *training* median. Unknown categories become `OTHER`.
* **Transform**: `log(1+x)` on heavy-tailed counts/volumes, then z-score (`StandardScaler` fitted on KDDTrain+).
* **Sequences**: row order is preserved and cut into sequences of 100 connections (hmmlearn `lengths`).
* **Split**: HMM fitted on **normal** KDDTrain+ connections only (54 000 obs, 540 sequences); the last 20 %
  of those sequences (13 343 obs) is a validation set used to calibrate thresholds; **KDDTest+ is the test set**.
  Labels are used only to select normal training traffic and to evaluate, never to score.

---

## 5. Mathematical model

### 5.1 Definition
Hidden states $q_t\in\{1..K\}$ form a Markov chain; each connection is an observation
$\mathbf o_t\in\mathbb R^{24}$. The model is $\lambda=(\pi,A,B)$:

* $\pi_i=P(q_1=i)$: initial distribution
* $a_{ij}=P(q_{t+1}=j\mid q_t=i)$: transition matrix, $\sum_j a_{ij}=1$
* $b_j(\mathbf o)=\mathcal N(\mathbf o;\boldsymbol\mu_j,\operatorname{diag}\boldsymbol\sigma^2_j)
  =\prod_{d=1}^{D}\frac{1}{\sqrt{2\pi\sigma^2_{jd}}}\exp\!\big(-\frac{(o_d-\mu_{jd})^2}{2\sigma^2_{jd}}\big)$: emission density

With the Markov and output-independence assumptions:
$$P(O,Q\mid\lambda)=\pi_{q_1}b_{q_1}(\mathbf o_1)\prod_{t=2}^{T}a_{q_{t-1}q_t}b_{q_t}(\mathbf o_t).$$

### 5.2 Forward algorithm (evaluation): `forward_log`
$$\alpha_1(j)=\pi_jb_j(\mathbf o_1),\qquad \alpha_t(j)=\Big[\sum_i\alpha_{t-1}(i)a_{ij}\Big]b_j(\mathbf o_t),\qquad P(O\mid\lambda)=\sum_j\alpha_T(j)$$
Cost is $O(K^2T)$ instead of $O(K^T)$. With per-step normalisation,
$c_t=P(\mathbf o_t\mid\mathbf o_{1:t-1},\lambda)$ and $\log P(O\mid\lambda)=\sum_t\log c_t$.
**$\log c_t$ is the anomaly score of connection $t$.** The normalised $\hat\alpha_t(j)=P(q_t=j\mid\mathbf o_{1:t})$
is reported as `state_confidence`.

### 5.3 Viterbi algorithm (decoding): `viterbi`
$$\delta_t(j)=\max_i[\delta_{t-1}(i)+\log a_{ij}]+\log b_j(\mathbf o_t),\quad \psi_t(j)=\arg\max_i[\cdot],\quad q^*_{t-1}=\psi_t(q^*_t)$$
gives the most probable hidden-state path (`hidden_state` column). Forward **sums** over all paths,
Viterbi **maximises** over them.

### 5.4 Baum-Welch / EM (learning): `hmmlearn.GaussianHMM.fit`
$$\gamma_t(i)=\frac{\alpha_t(i)\beta_t(i)}{P(O|\lambda)},\quad
\xi_t(i,j)=\frac{\alpha_t(i)a_{ij}b_j(\mathbf o_{t+1})\beta_{t+1}(j)}{P(O|\lambda)},\quad
\hat a_{ij}=\frac{\sum_t\xi_t(i,j)}{\sum_t\gamma_t(i)},\quad
\hat{\boldsymbol\mu}_j=\frac{\sum_t\gamma_t(j)\mathbf o_t}{\sum_t\gamma_t(j)}$$
$$\hat\sigma^2_{jd}=\max\Big(\tfrac{\sum_t\gamma_t(j)(o_{td}-\hat\mu_{jd})^2}{\sum_t\gamma_t(j)},\;0.1\Big)$$
The **variance floor 0.1** (`FlooredGaussianHMM`) is a regularised M-step. Without it, binary/one-hot
features reach near-zero variance inside a state, the density becomes a spike, and log-likelihoods explode
(we observed +80 nats/observation before adding it). hmmlearn's own `min_covar` is only applied at
initialisation.

### 5.5 Number of states: BIC
$\mathrm{BIC}=-2\log P(O\mid\hat\lambda)+p\log N$, $p=(K-1)+K(K-1)+2KD$.

### 5.6 Anomaly detection rule
1. $\lambda$ is trained on normal traffic only, so it models *normal behaviour*.
2. Score: $s_t=\log P(\mathbf o_t\mid\mathbf o_{1:t-1},\lambda)$ (Forward).
3. Thresholds = percentiles of $s_t$ on **normal validation** data: $\tau_s$ = 5th, $\tau_a$ = 1st percentile.
4. $s_t<\tau_a$ → **Anomalous**; $\tau_a\le s_t<\tau_s$ → **Suspicious**; otherwise **Normal**.
   This fixes the expected false-positive rate on normal traffic at ≈ 5 % / ≈ 1 % (adjustable in the sidebar).
5. Sequence level: a sequence is unusual if $\frac1T\log P(O\mid\lambda)$ is below the 5th percentile of normal
   validation sequences.

### 5.7 Hidden states vs. labels
Hidden states are **estimated without labels**. They are statistical regimes (for example "UDP with many
same-service connections", or "REJ flag with high error rate"). They are **not** the dataset classes
normal/DoS/Probe/R2L/U2R. The Evaluation page cross-tabulates states against labels to show this.

---

## 6. Results obtained (run of `python train.py`, seed 42)

These figures come from the included model. They will change slightly if you retrain with other settings.

**Model selection.** BIC decreased monotonically from K = 2 to K = 8 (1.68 M → 0.48 M), with gains shrinking
after K = 7, so **K = 8** was selected. EM converged in 77 iterations.

**Algorithm verification.** Our NumPy Forward gives log P(O|λ) = −58 379.54 on validation data, identical to
hmmlearn's `score`. Our Viterbi path matches hmmlearn's `predict` on 100 % of observations.

**Test set (KDDTest+, 22 544 connections, attack = Suspicious ∪ Anomalous):**

| Metric | Value |
|---|---|
| Accuracy | 0.834 |
| Precision | 0.958 |
| Recall | 0.741 |
| F1-score | 0.835 |
| ROC-AUC (threshold-free) | 0.969 |
| False-positive rate on normal traffic | 4.3 % (design target 5 %) |

Confusion matrix (rows = actual, columns = predicted):

|  | Pred. normal | Pred. attack |
|---|---|---|
| **Actual normal** | 9 291 | 420 |
| **Actual attack** | 3 328 | 9 505 |

Detection rate by family: **DoS 90.6 %**, **Probe 96.2 %**, R2L 13.9 %, U2R 23.9 %.

**Interpretation**
* DoS floods and Probe scans change traffic statistics (connection counts, error rates, flags) a lot, so they are
  improbable under the normal model and get detected.
* R2L/U2R attacks are single connections that look statistically normal (a login, a file transfer). A model of
  traffic statistics cannot separate them well. This is a known limitation on NSL-KDD and a direction for future work
  (content features, per-host sequences).
* **Honest finding about temporal structure.** Every row of the learned transition matrix A is almost equal
  to the stationary distribution, and replacing A by independent draws changes the log-likelihood by
  −0.0003 nats per connection. NSL-KDD records are shuffled and carry no timestamps, so consecutive rows are
  nearly independent and the HMM behaves close to a Gaussian mixture on this dataset. The pipeline itself is
  fully sequential: on time-ordered traffic (e.g. CIC-IDS2017 flows sorted by timestamp, grouped per host)
  A would capture real temporal dynamics. The app reports this check on the *HMM Model → Transition
  probabilities* tab.

---

## 7. Using the application

| Page | What to show |
|---|---|
| 🏠 Dashboard | totals per level, decision donut, actual-type → decision bars, traffic evolution |
| 📂 Dataset | switch KDDTest+/KDDTrain+ or **upload a CSV** (header optional, labels optional), statistics, preprocessing steps |
| 🧠 HMM Model | hidden-state table, emission means, transition matrix, π / π∞, emission densities, BIC, algorithm check, **retrain** |
| 🚨 Anomaly Detection | thresholds, score histogram, per-connection timeline, Viterbi path, filterable results table, CSV download, sequence view |
| 📈 Evaluation | accuracy / precision / recall / F1 / ROC-AUC, confusion matrix, per-category detection, states vs labels |
| 📘 Theory | all formulas above |

Sidebar sliders change the threshold percentiles live. All charts and metrics update.

---

## 8. Suggested 15-minute presentation

| Time | Content | In the app |
|---|---|---|
| 0:00 – 1:30 | Problem: intrusion detection as "is this traffic probable?"; why a probabilistic model | Dashboard hero |
| 1:30 – 4:30 | HMM theory: states, observations, λ=(π,A,B), the two assumptions, joint probability | Theory page (§1) |
| 4:30 – 6:00 | Forward vs Viterbi vs Baum-Welch: what each computes, complexity $O(K^2T)$ | Theory page (§2–4) |
| 6:00 – 7:30 | Data: NSL-KDD, feature mapping, preprocessing, normal-only training, sequences | Dataset page |
| 7:30 – 10:00 | The trained model: BIC choice of K, hidden-state descriptions, transition matrix + the honest independence finding, emission densities, our Forward = hmmlearn | HMM Model page |
| 10:00 – 12:30 | Detection live: score histogram, threshold justification, **move the slider**, Viterbi path, table of most improbable connections | Anomaly Detection page |
| 12:30 – 14:00 | Evaluation: metrics, confusion matrix, DoS/Probe vs R2L/U2R, states ≠ labels heatmap | Evaluation page |
| 14:00 – 15:00 | Limitations (shuffled data, R2L/U2R, Gaussian assumption) and future work (time-ordered datasets, per-host HMMs, full covariances, HMM-GMM emissions) | — |

Tips: keep the app open on the Dashboard before starting, and pre-select KDDTest+. Show one formula per idea
and connect it immediately to a chart (Forward → score histogram, Viterbi → state path, A → heatmap).

---

## 9. Limitations & future work
* NSL-KDD has no temporal order (see §6), so the Markov dynamics are barely exercised. Use a timestamped dataset to exploit them.
* Diagonal Gaussian emissions ignore feature correlations. Full covariances or GMM emissions are possible extensions.
* Threshold percentiles trade recall against false alarms. They are calibrated on normal data, not tuned on the test set.
* Unsupervised states need human interpretation. Their descriptions are read from the mean vectors.
