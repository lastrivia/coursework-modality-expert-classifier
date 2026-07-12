import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalVAE(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, encoder_hidden: int, decoder_hidden: int, latent_dim: int, dropout: float):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, encoder_hidden),
            nn.LayerNorm(encoder_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(encoder_hidden, encoder_hidden // 2),
            nn.LayerNorm(encoder_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mu = nn.Linear(encoder_hidden // 2, latent_dim)
        self.logvar = nn.Linear(encoder_hidden // 2, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, decoder_hidden // 2),
            nn.LayerNorm(decoder_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(decoder_hidden // 2, decoder_hidden),
            nn.LayerNorm(decoder_hidden),
            nn.GELU(),
            nn.Linear(decoder_hidden, out_dim),
        )

    def forward(self, x):
        h = self.encoder(x)
        mu = self.mu(h)
        logvar = self.logvar(h)
        if self.training:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            z = mu
        return self.decoder(z), mu, logvar


def vae_loss(y_hat, y, mu, logvar, beta: float):
    recon = F.mse_loss(y_hat, y)
    kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.square() - logvar.exp(), dim=1))
    return recon + beta * kl, recon, kl
