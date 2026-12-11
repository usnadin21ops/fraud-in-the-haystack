import numpy as np
from scipy.stats import ks_2samp


def calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf
    exp_counts = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    act_counts = np.histogram(actual, bins=breakpoints)[0] / len(actual)
    exp_counts = np.clip(exp_counts, 1e-6, None)
    act_counts = np.clip(act_counts, 1e-6, None)
    return float(np.sum((act_counts - exp_counts) * np.log(act_counts / exp_counts)))


def simulate_concept_and_data_drift(X_ref: np.ndarray, scores_ref: np.ndarray, seed: int = 42):
    rng = np.random.default_rng(seed)
    # Симуляция адаптации мошенников: дробление крупных сумм + сдвиг латентных признаков V1..V5
    X_drifted = X_ref.copy()
    X_drifted[:, 1:6] += rng.normal(0.8, 0.3, size=(len(X_ref), 5))
    scores_drifted = np.clip(scores_ref + rng.normal(0.15, 0.05, size=len(scores_ref)), 0, 1)

    psi_score = calculate_psi(scores_ref, scores_drifted)
    ks_stat, ks_pval = ks_2samp(scores_ref, scores_drifted)
    alert = psi_score > 0.25 or ks_pval < 0.01
    return {
        "PSI": round(psi_score, 4),
        "KS_stat": round(float(ks_stat), 4),
        "KS_pvalue": float(ks_pval),
        "drift_alert": bool(alert),
    }