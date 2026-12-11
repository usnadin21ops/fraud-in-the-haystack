import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score


def compute_group_rates(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray):
    tn, fp, fn, tp = confusion_matrix(y_true[mask], y_pred[mask], labels=[0, 1]).ravel()
    fpr = fp / (fp + tn + 1e-8)
    tpr = tp / (tp + fn + 1e-8)
    return fpr, tpr


def bootstrap_fairness_ci(y_true: np.ndarray, y_pred: np.ndarray, group_a: np.ndarray, group_b: np.ndarray, n_boot: int = 500, seed: int = 42):
    rng = np.random.default_rng(seed)
    fpr_diffs, tpr_diffs = [], []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        fpr_a, tpr_a = compute_group_rates(y_true[idx], y_pred[idx], group_a[idx])
        fpr_b, tpr_b = compute_group_rates(y_true[idx], y_pred[idx], group_b[idx])
        fpr_diffs.append(fpr_a - fpr_b)
        tpr_diffs.append(tpr_a - tpr_b)

    return {
        "FPR_gap_mean": float(np.mean(fpr_diffs)),
        "FPR_gap_95CI": (float(np.percentile(fpr_diffs, 2.5)), float(np.percentile(fpr_diffs, 97.5))),
        "TPR_gap_mean": float(np.mean(tpr_diffs)),
        "TPR_gap_95CI": (float(np.percentile(tpr_diffs, 2.5)), float(np.percentile(tpr_diffs, 97.5))),
    }


def run_stage3(df_raw_test: pd.DataFrame, y_test: np.ndarray, y_prob: np.ndarray):
    # Прокси-признаки: время суток (ночь: 00:00–06:00) и диапазон суммы (верхний квартиль)
    hour = (df_raw_test["Time"].values // 3600) % 24
    is_night = (hour >= 0) & (hour < 6)
    is_high_amount = df_raw_test["Amount"].values > np.percentile(df_raw_test["Amount"].values, 75)

    # Пересекающаяся подгруппа (intersectional): ночь И крупная сумма
    intersectional = is_night & is_high_amount
    privileged = ~intersectional

    y_pred_base = (y_prob >= 0.5).astype(int)
    ci_before = bootstrap_fairness_ci(y_test, y_pred_base, intersectional, privileged)
    print("=== До mitigation (порог 0.5 для всех) ===")
    print(f"F1-score: {f1_score(y_test, y_pred_base):.4f}")
    print("Fairness gaps (95% CI):", ci_before)

    # Mitigation: подстройка порога для уязвимой пересекающейся подгруппы (trade-off curve)
    print("\n=== Кривая компромисса Accuracy (F1) vs Fairness (FPR Gap) ===")
    for t_inter in [0.50, 0.60, 0.70, 0.80, 0.90]:
        y_pred_mit = (y_prob >= 0.5).astype(int)
        y_pred_mit[intersectional] = (y_prob[intersectional] >= t_inter).astype(int)
        fpr_i, _ = compute_group_rates(y_test, y_pred_mit, intersectional)
        fpr_p, _ = compute_group_rates(y_test, y_pred_mit, privileged)
        print(f"thresh_inter={t_inter:.2f} | F1={f1_score(y_test, y_pred_mit):.4f} | FPR_gap={fpr_i - fpr_p:.5f}")