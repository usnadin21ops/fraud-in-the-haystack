import numpy as np
import pandas as pd
import umap
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    calinski_harabasz_score,
    silhouette_score,
)
from sklearn.preprocessing import RobustScaler

from src.config import SEEDS, set_seed


def load_and_preprocess(path: str, sample_size: int = 20000, seed: int = 42):
    df = pd.read_csv(path)
    # Сохраняем весь фрод и сэмплируем легитимные транзакции для скорости расчёта матриц расстояний
    fraud = df[df["Class"] == 1]
    normal = df[df["Class"] == 0].sample(n=sample_size, random_state=seed)
    sub = pd.concat([fraud, normal]).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    scaler = RobustScaler()
    X = sub.drop(columns=["Class"]).copy()
    X[["Time", "Amount"]] = scaler.fit_transform(X[["Time", "Amount"]])
    y = sub["Class"].values
    return X.values, y, sub


def select_k_criteria(X_pca: np.ndarray, k_range=range(2, 7), seed: int = 42):
    results = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(X_pca)
        results.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(X_pca, labels, sample_size=5000, random_state=seed),
            "calinski_harabasz": calinski_harabasz_score(X_pca, labels),
        })
    return pd.DataFrame(results)


def bootstrap_stability_ari(X_pca: np.ndarray, k: int = 3, n_boot: int = 20, seed: int = 42):
    set_seed(seed)
    base_km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(X_pca)
    base_labels = base_km.labels_
    aris = []
    n = len(X_pca)
    for b in range(n_boot):
        idx = np.random.choice(n, size=int(0.8 * n), replace=True)
        km_b = KMeans(n_clusters=k, random_state=seed + b, n_init=10).fit(X_pca[idx])
        aris.append(adjusted_rand_score(base_labels[idx], km_b.labels_))
    return float(np.mean(aris)), float(np.std(aris))


def null_model_trap(n_samples: int = 5000, n_features: int = 10, seed: int = 42):
    """Ловушка: кластеризация на чисто случайном изотропном гауссовском/равномерном шуме."""
    rng = np.random.default_rng(seed)
    # Искусственно создаём 2 разнесённых облака равномерного шума или единый гиперкуб
    X_null = rng.uniform(-1, 1, size=(n_samples, n_features))
    km = KMeans(n_clusters=2, random_state=seed, n_init=10)
    labels = km.fit_predict(X_null)
    sil = silhouette_score(X_null, labels)
    return {"null_silhouette": float(sil), "note": "Высокий/ненулевой Silhouette на бессмысленном шуме"}


def run_stage1(data_path: str):
    ari_means, iso_auprcs, dbscan_noise = [], [], []

    for seed in SEEDS:
        set_seed(seed)
        X, y, df_sub = load_and_preprocess(data_path, sample_size=15000, seed=seed)

        # 2 метода снижения размерности: PCA и UMAP
        pca = PCA(n_components=10, random_state=seed)
        X_pca = pca.fit_transform(X)

        reducer = umap.UMAP(n_components=2, random_state=seed)
        X_umap = reducer.fit_transform(X_pca)

        # Метод кластеризации 1: KMeans + 20 bootstrap ARI
        ari_mean, _ = bootstrap_stability_ari(X_pca, k=3, n_boot=20, seed=seed)
        ari_means.append(ari_mean)

        # Метод кластеризации 2: DBSCAN на UMAP-проекции
        db = DBSCAN(eps=0.5, min_samples=15).fit(X_umap)
        dbscan_noise.append(float(np.mean(db.labels_ == -1)))

        # Unsupervised Anomaly Detection: Isolation Forest
        iso = IsolationForest(contamination=0.03, random_state=seed)
        scores = -iso.fit(X).score_samples(X)
        iso_auprcs.append(average_precision_score(y, scores))

        if seed == SEEDS[0]:
            k_table = select_k_criteria(X_pca, seed=seed)
            print("=== Выбор числа кластеров (3 критерия) ===\n", k_table)
            df_sub["cluster"] = KMeans(n_clusters=3, random_state=seed, n_init=10).fit_predict(X_pca)
            print("\n=== Профили кластеров (медианы Amount, Time и доля Fraud) ===")
            print(df_sub.groupby("cluster")[["Time", "Amount", "Class"]].agg({"Time": "median", "Amount": "median", "Class": "mean"}))
            print("\n=== Null-Model Trap ===", null_model_trap(seed=seed))

    print(f"\n[5 runs] KMeans 20-Bootstrap ARI: {np.mean(ari_means):.4f} ± {np.std(ari_means):.4f}")
    print(f"[5 runs] DBSCAN Noise Ratio:     {np.mean(dbscan_noise):.4f} ± {np.std(dbscan_noise):.4f}")
    print(f"[5 runs] IsolationForest PR-AUC: {np.mean(iso_auprcs):.4f} ± {np.std(iso_auprcs):.4f}") 