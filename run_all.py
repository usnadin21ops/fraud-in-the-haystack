import os
import pickle
import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.config import DATA_PATH, MODEL_DIR, set_seed
from src.stage1_unsupervised import run_stage1
from src.stage2_generative import run_stage2
from src.stage3_fairness import run_stage3
from src.stage4_drift import simulate_concept_and_data_drift


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    set_seed(42)

    print("=== ЗАПУСК STAGE 1: Unsupervised Learning ===")
    run_stage1(DATA_PATH)

    # Подготовка train/test сплита для Stages 2–4
    df = pd.read_csv(DATA_PATH)
    # Берём весь фрод + 20 000 обычных транзакций для быстрого обучения генераторов
    df_sub = pd.concat([
        df[df["Class"] == 1],
        df[df["Class"] == 0].sample(n=20000, random_state=42)
    ]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    train_df, test_df = train_test_split(
        df_sub, test_size=0.2, stratify=df_sub["Class"], random_state=42
    )

    scaler = RobustScaler()
    X_train = train_df.drop(columns=["Class"]).copy()
    X_test = test_df.drop(columns=["Class"]).copy()
    X_train[["Time", "Amount"]] = scaler.fit_transform(X_train[["Time", "Amount"]])
    X_test[["Time", "Amount"]] = scaler.transform(X_test[["Time", "Amount"]])

    y_train = train_df["Class"].values
    y_test = test_df["Class"].values

    print("\n=== ЗАПУСК STAGE 2: Generative Models & TSTR ===")
    run_stage2(X_train.values, y_train, X_test.values, y_test)

    # Обучаем финальную модель для Stage 3, Stage 4 и FastAPI
    clf = LogisticRegression(max_iter=1000, random_state=42).fit(X_train.values, y_train)
    y_prob = clf.predict_proba(X_test.values)[:, 1]
    pr_auc = average_precision_score(y_test, y_prob)

    model_path = os.path.join(MODEL_DIR, "model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(clf, f)

    print("\n=== ЗАПУСК STAGE 3: Ethics & Fairness ===")
    run_stage3(test_df, y_test, y_prob)

    print("\n=== ЗАПУСК STAGE 4: Drift Simulation (PSI & KS) ===")
    drift_report = simulate_concept_and_data_drift(X_test.values, y_prob)
    print("Drift report:", drift_report)

    # Логирование эксперимента в MLflow
    mlflow.set_experiment("Fraud_in_the_Haystack")
    with mlflow.start_run(run_name="baseline_pipeline"):
        mlflow.log_param("seed", 42)
        mlflow.log_metric("test_pr_auc", pr_auc)
        mlflow.log_metric("drift_psi", drift_report["PSI"])
        mlflow.log_artifact(model_path)

    print(f"\nГотово! Модель сохранена в {model_path}, метрики записаны в mlruns/.")


if __name__ == "__main__":
    main()