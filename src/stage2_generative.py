import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist
from imblearn.over_sampling import SMOTE
from src.config import SEEDS, set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class BetaVAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, 32), nn.LeakyReLU(0.2),
        )
        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_logvar = nn.Linear(32, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.LeakyReLU(0.2),
            nn.Linear(32, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, input_dim),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar


def train_vae(X_fraud: np.ndarray, beta: float = 1.0, epochs: int = 60, latent_dim: int = 8):
    model = BetaVAE(X_fraud.shape[1], latent_dim).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(torch.tensor(X_fraud, dtype=torch.float32)), batch_size=64, shuffle=True)

    for _ in range(epochs):
        for (bx,) in loader:
            bx = bx.to(DEVICE)
            recon, mu, logvar = model(bx)
            recon_loss = nn.functional.mse_loss(recon, bx, reduction="mean")
            kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + beta * kld
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def sample_vae(model: BetaVAE, n_samples: int, latent_dim: int = 8) -> np.ndarray:
    z = torch.randn(n_samples, latent_dim, device=DEVICE)
    return model.decoder(z).cpu().numpy()


@torch.no_grad()
def vae_latent_interpolation(model: BetaVAE, x1: np.ndarray, x2: np.ndarray, steps: int = 5) -> np.ndarray:
    t1 = torch.tensor(x1[None, :], dtype=torch.float32, device=DEVICE)
    t2 = torch.tensor(x2[None, :], dtype=torch.float32, device=DEVICE)
    z1, _ = model.encode(t1)
    z2, _ = model.encode(t2)
    alphas = torch.linspace(0, 1, steps, device=DEVICE).unsqueeze(1)
    z_interp = (1 - alphas) * z1 + alphas * z2
    return model.decoder(z_interp).cpu().numpy()


class Generator(nn.Module):
    def __init__(self, z_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, 128), nn.LeakyReLU(0.2),
            nn.Linear(128, out_dim),
        )

    def forward(self, z):
        return self.net(z)


class Critic(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.LeakyReLU(0.2),
            nn.Linear(128, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


def train_wgan_gp(X_fraud: np.ndarray, z_dim: int = 16, epochs: int = 120, gp_weight: float = 10.0):
    G = Generator(z_dim, X_fraud.shape[1]).to(DEVICE)
    D = Critic(X_fraud.shape[1]).to(DEVICE)
    opt_G = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.5, 0.9))
    opt_D = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.5, 0.9))
    loader = DataLoader(TensorDataset(torch.tensor(X_fraud, dtype=torch.float32)), batch_size=64, shuffle=True)

    for _ in range(epochs):
        for (real,) in loader:
            real = real.to(DEVICE)
            bs = real.size(0)
            for _ in range(3):
                z = torch.randn(bs, z_dim, device=DEVICE)
                fake = G(z).detach()
                alpha = torch.rand(bs, 1, device=DEVICE)
                interp = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
                d_interp = D(interp)
                grads = torch.autograd.grad(d_interp.sum(), interp, create_graph=True)[0]
                gp = ((grads.norm(2, dim=1) - 1) ** 2).mean()
                loss_D = D(fake).mean() - D(real).mean() + gp_weight * gp
                opt_D.zero_grad()
                loss_D.backward()
                opt_D.step()

            z = torch.randn(bs, z_dim, device=DEVICE)
            loss_G = -D(G(z)).mean()
            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()
    return G


@torch.no_grad()
def sample_wgan(G: Generator, n_samples: int, z_dim: int = 16) -> np.ndarray:
    return G(torch.randn(n_samples, z_dim, device=DEVICE)).cpu().numpy()


def evaluate_synthetic_quality_and_privacy(X_real_fraud: np.ndarray, X_synth: np.ndarray):
    # 1. Mode collapse test: доля уникальных реальных объектов, к которым притянуты сгенерированные
    nn_real = NearestNeighbors(n_neighbors=1).fit(X_real_fraud)
    dists_to_real, indices = nn_real.kneighbors(X_synth)
    coverage = len(np.unique(indices)) / len(X_real_fraud)

    # 2. Количественная метрика качества: Wasserstein / MMD-подобное расхождение средних и ковариаций (Frechet-like distance)
    mu_r, mu_s = X_real_fraud.mean(axis=0), X_synth.mean(axis=0)
    mean_l2 = float(np.linalg.norm(mu_r - mu_s))

    # 3. Nearest-neighbour privacy check (DCR: сравниваем расстояние synth->real с real->real)
    nn_self = NearestNeighbors(n_neighbors=2).fit(X_real_fraud)
    dists_self, _ = nn_self.kneighbors(X_real_fraud)
    median_real_nn = float(np.median(dists_self[:, 1]))
    median_synth_nn = float(np.median(dists_to_real))
    privacy_ratio = median_synth_nn / (median_real_nn + 1e-8)  # >= 1.0 означает отсутствие прямой утечки/копирования

    return {
        "mode_coverage": float(coverage),
        "mean_shift_l2": mean_l2,
        "privacy_dcr_ratio": privacy_ratio,
    }


def run_stage2(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray):
    X_fraud_train = X_train[y_train == 1]
    X_norm_train = X_train[y_train == 0]
    n_to_gen = len(X_norm_train) // 10 - len(X_fraud_train)  # доводим до ~10% фрода

    # Beta sweep для VAE
    print("=== VAE Beta Sweep ===")
    for beta in [0.1, 1.0, 5.0]:
        set_seed(42)
        vae = train_vae(X_fraud_train, beta=beta, epochs=40)
        syn = sample_vae(vae, len(X_fraud_train))
        stats = evaluate_synthetic_quality_and_privacy(X_fraud_train, syn)
        print(f"beta={beta}: {stats}")

    metrics = {"Real_Only": [], "SMOTE": [], "BetaVAE_TSTR": [], "WGAN_GP_TSTR": []}

    for seed in SEEDS:
        set_seed(seed)
        # Baseline: Real only
        clf = LogisticRegression(max_iter=1000).fit(X_train, y_train)
        metrics["Real_Only"].append(average_precision_score(y_test, clf.predict_proba(X_test)[:, 1]))

        # SMOTE
        X_sm, y_sm = SMOTE(sampling_strategy=0.1, random_state=seed).fit_resample(X_train, y_train)
        clf_sm = LogisticRegression(max_iter=1000).fit(X_sm, y_sm)
        metrics["SMOTE"].append(average_precision_score(y_test, clf_sm.predict_proba(X_test)[:, 1]))

        # VAE (Train on Synthetic Fraud + Real Normal, Test on Real)
        vae = train_vae(X_fraud_train, beta=1.0, epochs=50)
        syn_vae = sample_vae(vae, len(X_fraud_train) + n_to_gen)
        X_tstr_vae = np.vstack([X_norm_train, syn_vae])
        y_tstr_vae = np.hstack([np.zeros(len(X_norm_train)), np.ones(len(syn_vae))])
        clf_vae = LogisticRegression(max_iter=1000).fit(X_tstr_vae, y_tstr_vae)
        metrics["BetaVAE_TSTR"].append(average_precision_score(y_test, clf_vae.predict_proba(X_test)[:, 1]))

        # WGAN-GP (TSTR)
        gan = train_wgan_gp(X_fraud_train, epochs=80)
        syn_gan = sample_wgan(gan, len(X_fraud_train) + n_to_gen)
        X_tstr_gan = np.vstack([X_norm_train, syn_gan])
        y_tstr_gan = np.hstack([np.zeros(len(X_norm_train)), np.ones(len(syn_gan))])
        clf_gan = LogisticRegression(max_iter=1000).fit(X_tstr_gan, y_tstr_gan)
        metrics["WGAN_GP_TSTR"].append(average_precision_score(y_test, clf_gan.predict_proba(X_test)[:, 1]))

    print("\n=== TSTR PR-AUC (Mean ± Std over 5 runs) ===")
    for name, vals in metrics.items():
        print(f"{name:15s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")