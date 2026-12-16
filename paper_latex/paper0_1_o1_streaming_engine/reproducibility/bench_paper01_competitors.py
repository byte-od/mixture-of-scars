#!/usr/bin/env python3
"""Fair competitor benchmarks & unified AUROC/PR-AUC/Recall evaluator for Paper 0.1.

Runs strictly causal streaming baselines on the exact same SHA-256-verified public
datasets and exact same ground-truth masks/labels evaluated by bench_paper01_native.c:
  1. ScarPhysicalSCacheO1 (C11 native scores & recalls loaded from out/)
  2. Frequent Directions (FD, Liberty 2013) - causal subspace sketch + partial-cue projection
  3. Surprise-Gated NN-Proto (matched M-slot budget, FIFO-on-surprise + cosine NN recall)
  4. Vitter Reservoir Sampling (Algorithm R, matched M-slot budget, 25 deterministic trials)
  5. Causal EWMA Z-Score (per-channel streaming anomaly baseline)
  6. Causal Isolation Forest (scikit-learn, 100 trees, trained strictly on past/train window)
  7. Fixed FIFO Ring Buffer (matched M-slot recency baseline)

Outputs:
  - out/competitors_anomaly_detection.tsv
  - out/competitors_partial_recall.tsv
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[3]
STREAM_DIR = REPO_ROOT / "data" / "public_streaming_benchmarks"
OUT_DIR = Path(__file__).resolve().parent / "out"
SCORES_DIR = OUT_DIR / "scores"


def load_smd(mid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tr = np.loadtxt(STREAM_DIR / "smd" / f"{mid}_train.txt", delimiter=",", dtype=np.float32)
    te = np.loadtxt(STREAM_DIR / "smd" / f"{mid}_test.txt", delimiter=",", dtype=np.float32)
    lb = np.loadtxt(STREAM_DIR / "smd" / f"{mid}_label.txt", dtype=np.uint8)
    return tr, te, lb


def load_skab(fname: str) -> tuple[None, np.ndarray, np.ndarray]:
    rows: list[list[float]] = []
    lbls: list[int] = []
    with (STREAM_DIR / "skab" / fname).open("r", encoding="utf-8") as f:
        _hdr = f.readline()
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(";")
            if len(parts) < 10:
                continue
            rows.append([float(x) for x in parts[1:9]])
            lbls.append(1 if float(parts[9]) > 0.5 else 0)
    return None, np.asarray(rows, dtype=np.float32), np.asarray(lbls, dtype=np.uint8)


def load_nab(fname: str, key: str, w: int = 8) -> tuple[None, np.ndarray, np.ndarray]:
    with (STREAM_DIR / "nab" / "combined_windows.json").open("r", encoding="utf-8") as f:
        wins = json.load(f).get(key, [])
    win_pairs = [(lo[:19], hi[:19]) for lo, hi in wins]
    vals: list[float] = []
    lbls: list[int] = []
    with (STREAM_DIR / "nab" / fname).open("r", encoding="utf-8") as f:
        _hdr = f.readline()
        for line in f:
            line = line.strip()
            if not line or "," not in line:
                continue
            ts, v = line.split(",", 1)
            ts19 = ts[:19]
            vals.append(float(v))
            is_a = any(lo <= ts19 <= hi for lo, hi in win_pairs)
            lbls.append(1 if is_a else 0)
    raw = np.asarray(vals, dtype=np.float32)
    rl = np.asarray(lbls, dtype=np.uint8)
    nf = len(raw) - (w - 1)
    X = np.lib.stride_tricks.sliding_window_view(raw, w).copy()
    y = rl[w - 1 :].copy()
    assert X.shape == (nf, w)
    return None, X, y


def load_bin_dataset(name: str, C: int) -> tuple[None, np.ndarray, np.ndarray]:
    X = np.fromfile(SCORES_DIR / f"{name}_frames.f32", dtype=np.float32).reshape(-1, C)
    y = np.fromfile(SCORES_DIR / f"{name}_labels.u8", dtype=np.uint8)
    assert X.shape[0] == y.shape[0]
    return None, X, y


def best_f1_from_scores(y_true: np.ndarray, scores: np.ndarray) -> float:
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return 0.0
    p, r, _ = precision_recall_curve(y_true, scores)
    denom = p + r
    f1 = np.where(denom > 0, 2.0 * p * r / np.maximum(denom, 1e-12), 0.0)
    return float(np.max(f1))


def compute_ad_metrics(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float, float]:
    s = np.nan_to_num(scores.astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return 0.5, 0.0, 0.0
    auroc = float(roc_auc_score(y_true, s))
    prauc = float(average_precision_score(y_true, s))
    bf1 = best_f1_from_scores(y_true, s)
    return auroc, prauc, bf1


def cos_vec(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def select_eval_indices(y: np.ndarray, max_eval: int = 400) -> np.ndarray:
    pos = np.flatnonzero(y > 0)
    if len(pos) <= max_eval:
        return pos
    stride = len(pos) // max_eval
    return pos[::stride][:max_eval]


# ============================================================================
# Baseline 1: Frequent Directions (Liberty 2013) — Causal Subspace Sketch
# ============================================================================

class FrequentDirections:
    """Deterministic Frequent Directions matrix sketch (ell rows, C cols)."""

    def __init__(self, C: int, ell: int, warmup_steps: int = 24) -> None:
        self.C = C
        self.ell = min(ell, C)
        self.warmup_steps = max(2, warmup_steps)
        self.B = np.zeros((2 * self.ell, C), dtype=np.float64)
        self.next_row = 0
        self.mean = np.zeros(C, dtype=np.float64)
        self.r_acc = np.zeros(C, dtype=np.float64)
        self.std = np.zeros(C, dtype=np.float64)
        self.nom_std = np.zeros(C, dtype=np.float64)
        self.n_seen = 0
        self.basis = np.zeros((self.ell, C), dtype=np.float64)  # orthonormal rows

    def byte_footprint(self) -> int:
        # B[2*ell, C] + basis[ell, C] + mean/std[2*C] in float64
        return (2 * self.ell * self.C + self.ell * self.C + 2 * self.C) * 8

    def _shrink(self) -> None:
        _, s, vt = np.linalg.svd(self.B, full_matrices=False)
        k = min(self.ell, len(s))
        # Shrink by s[k]^2 (the (ell+1)-th singular value) so full rank ell is preserved!
        delta = (s[k] ** 2) if len(s) > k else 0.0
        s_shrunk = np.sqrt(np.maximum(s[:k] ** 2 - delta, 0.0))
        self.B.fill(0.0)
        self.B[:k] = (s_shrunk[:, None]) * vt[:k]
        valid = s_shrunk > 1e-12
        self.basis.fill(0.0)
        if np.any(valid):
            self.basis[: np.sum(valid)] = vt[:k][valid]
        self.next_row = k

    def causal_score_and_update(self, x: np.ndarray) -> float:
        xf = x.astype(np.float64)
        self.n_seen += 1
        if self.n_seen == 1:
            self.mean = xf.copy()
            self.r_acc.fill(0.0)
            self.std.fill(0.0)
            return 0.0
        if self.n_seen <= self.warmup_steps:
            # Exact hypot-Welford warmup (matches SCache; do not pollute sketch before scale stabilizes)
            k_d = float(self.n_seen)
            delta = xf - self.mean
            self.mean += delta / k_d
            self.r_acc = np.hypot(self.r_acc, np.sqrt((k_d - 1.0) / k_d) * np.abs(delta))
            self.std = self.r_acc / np.sqrt(k_d)
            if self.n_seen == self.warmup_steps:
                self.nom_std = self.std.copy()
            return 0.0

        # Causal projection residual score BEFORE updating sketch (clipped identically to SCache/EWMA)
        eps_c = np.maximum(1e-12 * np.maximum(self.std, np.abs(self.mean)), 1e-12)
        sd_safe = np.maximum(self.std, eps_c)
        z = np.clip((xf - self.mean) / sd_safe, -1e6, 1e6)
        proj = self.basis.T @ (self.basis @ z)
        resid = z - proj
        score = float(np.linalg.norm(resid) / np.sqrt(self.C))

        # Update EWMA slowly and insert standardized vector into sketch
        self.mean = 0.99 * self.mean + 0.01 * xf
        self.std = np.hypot(np.sqrt(0.99) * self.std, np.sqrt(0.01) * np.abs(xf - self.mean))
        self.nom_std = np.maximum(self.nom_std, self.std)

        eps_u = np.maximum(1e-12 * np.maximum(self.std, np.abs(self.mean)), 1e-12)
        z_upd = np.clip((xf - self.mean) / np.maximum(self.std, eps_u), -1e6, 1e6)
        self.B[self.next_row] = z_upd
        self.next_row += 1
        if self.next_row >= 2 * self.ell:
            self._shrink()
        return score

    def finalize_basis(self) -> None:
        if self.next_row > 0:
            self._shrink()

    def recall_partial(self, cue: np.ndarray, obs_mask: np.ndarray, ridge: float = 1e-2) -> np.ndarray:
        V = self.basis  # [ell, C]
        obs = obs_mask.astype(bool)
        # Floor recall scale with 1e-2 * peak_std so quiescent late-stream channels do not blow up z_obs
        eps_c = np.maximum(1e-12 * np.maximum(self.std, np.abs(self.mean)), 1e-12)
        sd_safe = np.maximum(self.std, np.maximum(1e-2 * self.nom_std, eps_c))
        z_obs = np.clip((cue[obs].astype(np.float64) - self.mean[obs]) / sd_safe[obs], -1e6, 1e6)
        V_obs = V[:, obs]  # [ell, C_obs]
        G = V_obs @ V_obs.T + ridge * np.eye(self.ell)
        rhs = V_obs @ z_obs
        coeff = np.linalg.solve(G, rhs)
        z_rec = V.T @ coeff
        x_rec = self.mean + sd_safe * z_rec
        x_rec[obs] = cue[obs]
        return x_rec.astype(np.float32)


# ============================================================================
# Baseline 2: Causal EWMA Z-Score (Lightweight Streaming Detector)
# ============================================================================

def run_ewma_zscore(
    X_tr: np.ndarray | None, X_te: np.ndarray, decay: float = 0.99, warmup_steps: int = 24
) -> tuple[np.ndarray, float, float, int]:
    C = X_te.shape[1]
    mu = np.zeros(C, dtype=np.float64)
    r_acc = np.zeros(C, dtype=np.float64)
    sd = np.zeros(C, dtype=np.float64)
    n = 0
    w_steps = max(2, warmup_steps)

    def step(x: np.ndarray) -> float:
        nonlocal mu, r_acc, sd, n
        xf = x.astype(np.float64)
        n += 1
        if n == 1:
            mu = xf.copy()
            r_acc.fill(0.0)
            sd.fill(0.0)
            return 0.0
        if n <= w_steps:
            k_d = float(n)
            d = xf - mu
            mu = mu + d / k_d
            r_acc = np.hypot(r_acc, np.sqrt((k_d - 1.0) / k_d) * np.abs(d))
            sd = r_acc / np.sqrt(k_d)
            return 0.0
        eps_c = np.maximum(1e-12 * np.maximum(sd, np.abs(mu)), 1e-12)
        z = np.clip((xf - mu) / np.maximum(sd, eps_c), -1e6, 1e6)
        sc = float(np.sqrt(np.mean(z * z)))
        mu = decay * mu + (1.0 - decay) * xf
        sd = np.hypot(np.sqrt(decay) * sd, np.sqrt(1.0 - decay) * np.abs(xf - mu))
        return sc

    if X_tr is not None:
        for i in range(len(X_tr)):
            step(X_tr[i])

    scores = np.empty(len(X_te), dtype=np.float32)
    lats = np.empty(len(X_te), dtype=np.float64)
    for i in range(len(X_te)):
        t0 = time.perf_counter_ns()
        scores[i] = step(X_te[i])
        t1 = time.perf_counter_ns()
        lats[i] = (t1 - t0) * 1e-3
    # State footprint: mu[C] + sd[C] FP64
    return scores, float(np.median(lats)), float(np.percentile(lats, 99)), 2 * C * 8


# ============================================================================
# Baseline 3: Surprise-Gated NN-Proto (Matched M-Slot Budget, No Biorth/Grassmann)
# ============================================================================

def run_surprise_nn_proto(
    X_tr: np.ndarray | None,
    tr_scores: np.ndarray | None,
    X_te: np.ndarray,
    scache_scores: np.ndarray,
    eval_idx: np.ndarray,
    M: int,
    thresh: float = 2.0,
) -> tuple[float, float, int]:
    C = X_te.shape[1]
    slots = np.zeros((M, C), dtype=np.float32)
    used = 0
    head = 0
    # Populate from train prefix (if present) and test stream using exact same causal surprise gate (> thresh)
    if X_tr is not None and tr_scores is not None:
        for t in range(len(X_tr)):
            if tr_scores[t] > thresh:
                slots[head] = X_tr[t]
                head = (head + 1) % M
                used = min(M, used + 1)
    for t in range(len(X_te)):
        if scache_scores[t] > thresh:
            slots[head] = X_te[t]
            head = (head + 1) % M
            used = min(M, used + 1)
    if used == 0:
        return 0.0, 0.0, M * C * 4

    obs = np.zeros(C, dtype=bool)
    obs[: max(1, C // 2)] = True
    bank = slots[:used]
    bank_obs = bank[:, obs]
    bank_obs_norm = np.linalg.norm(bank_obs, axis=1) + 1e-12

    cos_f, cos_u = [], []
    for idx in eval_idx:
        target = X_te[idx]
        q_obs = target[obs]
        qn = float(np.linalg.norm(q_obs)) + 1e-12
        sims = (bank_obs @ q_obs) / (bank_obs_norm * qn)
        best = int(np.argmax(sims))
        rec = bank[best].copy()
        rec[obs] = q_obs
        cos_f.append(cos_vec(rec, target))
        cos_u.append(cos_vec(rec[~obs], target[~obs]))
    # State bytes: M*C*2 (FP16) + metadata to match SCache slot store (or M*C*4 FP32)
    return float(np.mean(cos_f)), float(np.mean(cos_u)), M * C * 4


# ============================================================================
# Baseline 4: Vitter Reservoir Sampling (Algorithm R, Matched M slots, 25 trials)
# ============================================================================

def run_vitter_reservoir(
    X_tr: np.ndarray | None, X_te: np.ndarray, eval_idx: np.ndarray, M: int, n_trials: int = 25
) -> tuple[float, float, float, float, int]:
    """Algorithm R over the full single-pass stream (X_tr followed by X_te when X_tr is present)."""
    X_full = np.vstack([X_tr, X_te]) if (X_tr is not None and len(X_tr) > 0) else X_te
    T, C = X_full.shape
    obs = np.zeros(C, dtype=bool)
    obs[: max(1, C // 2)] = True
    trial_f, trial_u = [], []
    for seed in range(n_trials):
        rng = np.random.default_rng(1000 + seed)
        res = np.empty((M, C), dtype=np.float32)
        filled = min(M, T)
        res[:filled] = X_full[:filled]
        for t in range(M, T):
            j = int(rng.integers(0, t + 1))
            if j < M:
                res[j] = X_full[t]
        bank = res[:filled]
        bank_obs = bank[:, obs]
        bank_obs_norm = np.linalg.norm(bank_obs, axis=1) + 1e-12
        cf, cu = [], []
        for idx in eval_idx:
            target = X_te[idx]
            q_obs = target[obs]
            qn = float(np.linalg.norm(q_obs)) + 1e-12
            sims = (bank_obs @ q_obs) / (bank_obs_norm * qn)
            best = int(np.argmax(sims))
            rec = bank[best].copy()
            rec[obs] = q_obs
            cf.append(cos_vec(rec, target))
            cu.append(cos_vec(rec[~obs], target[~obs]))
        trial_f.append(float(np.mean(cf)))
        trial_u.append(float(np.mean(cu)))
    return (
        float(np.median(trial_f)),
        float(np.percentile(trial_f, 75) - np.percentile(trial_f, 25)),
        float(np.median(trial_u)),
        float(np.percentile(trial_u, 75) - np.percentile(trial_u, 25)),
        M * C * 4,
    )


# ============================================================================
# Baseline 5: Fixed FIFO Ring Buffer (Last M Frames)
# ============================================================================

def run_fifo_ring(X_te: np.ndarray, eval_idx: np.ndarray, M: int) -> tuple[float, float, int]:
    T, C = X_te.shape
    obs = np.zeros(C, dtype=bool)
    obs[: max(1, C // 2)] = True
    bank = X_te[max(0, T - M) :]
    bank_obs = bank[:, obs]
    bank_obs_norm = np.linalg.norm(bank_obs, axis=1) + 1e-12
    cf, cu = [], []
    for idx in eval_idx:
        target = X_te[idx]
        q_obs = target[obs]
        qn = float(np.linalg.norm(q_obs)) + 1e-12
        sims = (bank_obs @ q_obs) / (bank_obs_norm * qn)
        best = int(np.argmax(sims))
        rec = bank[best].copy()
        rec[obs] = q_obs
        cf.append(cos_vec(rec, target))
        cu.append(cos_vec(rec[~obs], target[~obs]))
    return float(np.mean(cf)), float(np.mean(cu)), M * C * 4


# ============================================================================
# Baseline 6: Causal Isolation Forest (scikit-learn, strictly causal fit)
# ============================================================================

def run_isolation_forest(
    X_tr: np.ndarray | None, X_te: np.ndarray
) -> tuple[np.ndarray, float, float, int, int]:
    """Strictly causal Isolation Forest:
    - When X_tr is provided (SMD): fit on FULL X_tr (no truncation), evaluate on all of X_te (eval_start = 0).
    - On single-file streams (X_tr is None): fit strictly on causal prefix X_te[:cut], evaluate on X_te[cut:]
      (zero future lookahead, zero train/eval overlap; ALL 4 AD methods evaluated on the identical X_te[cut:] slice!).
    """
    if X_tr is not None and len(X_tr) > 0:
        fit_X = X_tr
        eval_start = 0
    else:
        eval_start = min(256, len(X_te) // 5)
        fit_X = X_te[:eval_start]

    clf = IsolationForest(n_estimators=100, max_samples=min(256, len(fit_X)), random_state=42, n_jobs=1)
    clf.fit(fit_X)
    model_bytes = len(pickle.dumps(clf))

    X_eval = X_te[eval_start:]
    sample_n = min(500, len(X_eval))
    lats = np.empty(sample_n, dtype=np.float64)
    for i in range(sample_n):
        row = X_eval[i : i + 1]
        t0 = time.perf_counter_ns()
        _ = -clf.decision_function(row)
        t1 = time.perf_counter_ns()
        lats[i] = (t1 - t0) * 1e-3

    scores = (-clf.decision_function(X_te)).astype(np.float32)
    return scores, float(np.median(lats)), float(np.percentile(lats, 99)), model_bytes, eval_start


def main() -> int:
    # Load native C11 summary rows for direct comparison
    native_rows: dict[str, dict[str, str]] = {}
    with (OUT_DIR / "exp4_public_streams_native.tsv").open("r", encoding="utf-8") as f:
        hdr = f.readline().strip().split("\t")
        for line in f:
            vals = line.strip().split("\t")
            if len(vals) == len(hdr):
                row = dict(zip(hdr, vals))
                native_rows[row["dataset"]] = row

    datasets: list[tuple[str, str, int, int, bool, Any]] = [
        ("smd_m1_1", "Server Telemetry (SMD)", 38, 48, True, lambda: load_smd("machine-1-1")),
        ("smd_m2_1", "Server Telemetry (SMD)", 38, 48, True, lambda: load_smd("machine-2-1")),
        ("smd_m3_2", "Server Telemetry (SMD)", 38, 48, True, lambda: load_smd("machine-3-2")),
        ("skab_valve1_0", "Industrial IoT (SKAB)", 8, 32, True, lambda: load_skab("valve1_0.csv")),
        ("skab_valve2_0", "Industrial IoT (SKAB)", 8, 32, True, lambda: load_skab("valve2_0.csv")),
        ("skab_other_1", "Industrial IoT (SKAB)", 8, 32, True, lambda: load_skab("other_1.csv")),
        ("nab_ec2_24ae8d", "Cloud/Sensor (NAB)", 8, 32, True, lambda: load_nab("ec2_cpu_utilization_24ae8d.csv", "realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv")),
        ("nab_ec2_825cc2", "Cloud/Sensor (NAB)", 8, 32, True, lambda: load_nab("ec2_cpu_utilization_825cc2.csv", "realAWSCloudwatch/ec2_cpu_utilization_825cc2.csv")),
        ("nab_machine_temp", "Cloud/Sensor (NAB)", 8, 32, True, lambda: load_nab("machine_temperature_system_failure.csv", "realKnownCause/machine_temperature_system_failure.csv")),
        ("nasa_shuttle", "Spacecraft Bus (NASA)", 8, 32, True, lambda: load_bin_dataset("nasa_shuttle", 8)),
        ("nasa_shuttle_rare", "Spacecraft Rare (NASA)", 8, 32, True, lambda: load_bin_dataset("nasa_shuttle_rare", 8)),
        ("mitbih_119", "Holter ECG (MIT-BIH)", 16, 32, True, lambda: load_bin_dataset("mitbih_119", 16)),
        ("physionet_eeg", "Cortical EEG (PhysioNet)", 64, 48, False, lambda: load_bin_dataset("physionet_eeg", 64)),
        ("earthscope_noto", "Seismology (EarthScope)", 12, 32, False, lambda: load_bin_dataset("earthscope_noto", 12)),
    ]

    ad_out = OUT_DIR / "competitors_anomaly_detection.tsv"
    rec_out = OUT_DIR / "competitors_partial_recall.tsv"

    with ad_out.open("w", encoding="utf-8") as fad, rec_out.open("w", encoding="utf-8") as frec:
        fad.write(
            "dataset\tdomain\tchannels\tn_test\tpos_rate\t"
            "scache_auroc\tscache_prauc\tscache_f1\tscache_arena_B\tscache_p50_us\t"
            "ewma_auroc\tewma_prauc\tewma_f1\tewma_bytes\tewma_p50_us\t"
            "fd_auroc\tfd_prauc\tfd_f1\tfd_ell\tfd_bytes\tfd_p50_us\t"
            "iforest_auroc\tiforest_prauc\tiforest_f1\tiforest_bytes\tiforest_p50_us\n"
        )
        frec.write(
            "dataset\tdomain\tchannels\tslots\tn_eval\t"
            "scache_biorth_full\tscache_biorth_unobs\tscache_tsallis_full\tscache_tsallis_unobs\tscache_arena_B\tscache_phys_B\t"
            "fd_ell\tfd_full\tfd_unobs\tfd_bytes\t"
            "nnproto_full\tnnproto_unobs\tnnproto_bytes\t"
            "reservoir_full_med\treservoir_full_iqr\treservoir_unobs_med\treservoir_unobs_iqr\treservoir_bytes\t"
            "fifo_full\tfifo_unobs\tfifo_bytes\n"
        )

        for name, domain, C, M, has_gt_ad, loader in datasets:
            if name not in native_rows:
                print(f"[SKIP] {name} missing from native TSV", file=sys.stderr)
                continue
            X_tr, X_te, y = loader()
            sc_scores = np.fromfile(SCORES_DIR / f"{name}_scache_surprise.f32", dtype=np.float32)
            y_bin = np.fromfile(SCORES_DIR / f"{name}_labels.u8", dtype=np.uint8)
            assert len(sc_scores) == len(X_te) == len(y_bin), f"Length mismatch on {name}"

            # Frequent Directions sketch (same warmup_steps as SCache: 256 on SMD with train split, 24 otherwise)
            w_steps = 256 if (X_tr is not None and len(X_tr) >= 256) else 24
            ell = max(2, min(C // 2, 12 if C >= 32 else 4))
            fd = FrequentDirections(C, ell, warmup_steps=w_steps)
            if X_tr is not None:
                for i in range(len(X_tr)):
                    fd.causal_score_and_update(X_tr[i])
            fd_scores = np.empty(len(X_te), dtype=np.float32)
            fd_lats = np.empty(min(2000, len(X_te)), dtype=np.float64)
            fd_stride = max(1, len(X_te) // len(fd_lats))
            li = 0
            for i in range(len(X_te)):
                if i % fd_stride == 0 and li < len(fd_lats):
                    t0 = time.perf_counter_ns()
                    fd_scores[i] = fd.causal_score_and_update(X_te[i])
                    t1 = time.perf_counter_ns()
                    fd_lats[li] = (t1 - t0) * 1e-3
                    li += 1
                else:
                    fd_scores[i] = fd.causal_score_and_update(X_te[i])
            fd.finalize_basis()
            fd_p50 = float(np.median(fd_lats[:li]))

            # Anomaly Detection evaluation (strictly causal, zero train/eval overlap!)
            nr = native_rows[name]
            if has_gt_ad:
                ew_scores, ew_p50, _, ew_bytes = run_ewma_zscore(X_tr, X_te, warmup_steps=w_steps)
                if_scores, if_p50, _, if_bytes, eval_start = run_isolation_forest(X_tr, X_te)
                y_ev = y_bin[eval_start:]
                sc_auc, sc_ap, sc_f1 = compute_ad_metrics(y_ev, sc_scores[eval_start:])
                ew_auc, ew_ap, ew_f1 = compute_ad_metrics(y_ev, ew_scores[eval_start:])
                fd_auc, fd_ap, fd_f1 = compute_ad_metrics(y_ev, fd_scores[eval_start:])
                if_auc, if_ap, if_f1 = compute_ad_metrics(y_ev, if_scores[eval_start:])

                fad.write(
                    f"{name}\t{domain}\t{C}\t{len(y_ev)}\t{float(y_ev.mean()):.6f}\t"
                    f"{sc_auc:.6f}\t{sc_ap:.6f}\t{sc_f1:.6f}\t{nr['total_arena_bytes']}\t{float(nr['ingest_p50_us']):.4f}\t"
                    f"{ew_auc:.6f}\t{ew_ap:.6f}\t{ew_f1:.6f}\t{ew_bytes}\t{ew_p50:.4f}\t"
                    f"{fd_auc:.6f}\t{fd_ap:.6f}\t{fd_f1:.6f}\t{ell}\t{fd.byte_footprint()}\t{fd_p50:.4f}\t"
                    f"{if_auc:.6f}\t{if_ap:.6f}\t{if_f1:.6f}\t{if_bytes}\t{if_p50:.4f}\n"
                )
                print(
                    f"[AD  ] {name:18s} (ev={len(y_ev):5d}) | SCache={sc_auc:.4f} (AP={sc_ap:.4f}) | EWMA={ew_auc:.4f} | "
                    f"FD(l={ell:2d})={fd_auc:.4f} | IForest={if_auc:.4f} (bytes={if_bytes:,})"
                )

            # Retrospective (post-stream) partial-cue associative recall on exact same positive cohort
            eval_idx = select_eval_indices(y_bin, max_eval=400)
            obs = np.zeros(C, dtype=bool)
            obs[: max(1, C // 2)] = True
            fd_cf, fd_cu = [], []
            for idx in eval_idx:
                target = X_te[idx]
                cue = np.where(obs, target, 0.0).astype(np.float32)
                rec = fd.recall_partial(cue, obs)
                fd_cf.append(cos_vec(rec, target))
                fd_cu.append(cos_vec(rec[~obs], target[~obs]))

            tr_score_path = SCORES_DIR / f"{name}_train_scache_surprise.f32"
            tr_sc = np.fromfile(tr_score_path, dtype=np.float32) if tr_score_path.exists() else None
            nn_f, nn_u, nn_b = run_surprise_nn_proto(X_tr, tr_sc, X_te, sc_scores, eval_idx, M)
            rv_f, rv_fiqr, rv_u, rv_uiqr, rv_b = run_vitter_reservoir(X_tr, X_te, eval_idx, M, n_trials=25)
            ff_f, ff_u, ff_b = run_fifo_ring(X_te, eval_idx, M)

            frec.write(
                f"{name}\t{domain}\t{C}\t{M}\t{len(eval_idx)}\t"
                f"{float(nr['biorth_cos_full']):.6f}\t{float(nr['biorth_cos_unobs']):.6f}\t"
                f"{float(nr['tsallis_cos_full']):.6f}\t{float(nr['tsallis_cos_unobs']):.6f}\t"
                f"{nr['total_arena_bytes']}\t{nr['physical_bytes']}\t"
                f"{ell}\t{float(np.mean(fd_cf)):.6f}\t{float(np.mean(fd_cu)):.6f}\t{fd.byte_footprint()}\t"
                f"{nn_f:.6f}\t{nn_u:.6f}\t{nn_b}\t"
                f"{rv_f:.6f}\t{rv_fiqr:.6f}\t{rv_u:.6f}\t{rv_uiqr:.6f}\t{rv_b}\t"
                f"{ff_f:.6f}\t{ff_u:.6f}\t{ff_b}\n"
            )
            print(
                f"[REC ] {name:18s} | Biorth={float(nr['biorth_cos_unobs']):.4f} | Tsallis={float(nr['tsallis_cos_unobs']):.4f} | "
                f"FD={float(np.mean(fd_cu)):.4f} | NN-Proto={nn_u:.4f} | Reservoir={rv_u:.4f} | FIFO={ff_u:.4f} (unobs cos)"
            )

    print(f"\nCompetitor TSVs written:\n  {ad_out}\n  {rec_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
