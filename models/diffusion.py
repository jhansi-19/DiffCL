import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ============================
# 1. Time Embedding
# ============================
class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        """
        Sinusoidal time embedding
        """
        half_dim = self.dim // 2
        emb_scale = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb_scale)

        emb = t.unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)

        return emb


# ============================
# 2. Denoising Network
# ============================
class DenoiseNet(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()

        self.time_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU()
        )

        self.net = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, embed_dim)
        )

    def forward(self, x, t_emb):
        t_emb = self.time_mlp(t_emb)
        x = x + t_emb   # condition on time
        return self.net(x)


# ============================
# 3. Diffusion Model (DDPM)
# ============================
class DiffusionModel(nn.Module):
    def __init__(self, embed_dim=64, timesteps=1000):
        super().__init__()

        self.timesteps = timesteps

        # Noise schedule
        self.betas = torch.linspace(1e-4, 0.02, timesteps)
        self.alphas = 1.0 - self.betas
        self.alpha_hat = torch.cumprod(self.alphas, dim=0)

        # Precomputed values
        self.sqrt_alpha = torch.sqrt(self.alphas)
        self.sqrt_alpha_hat = torch.sqrt(self.alpha_hat)
        self.sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat)

        # Modules
        self.time_embed = TimeEmbedding(embed_dim)
        self.denoise_net = DenoiseNet(embed_dim)

    # ============================
    # Forward Diffusion
    # ============================
    def forward_diffusion(self, x, t):
        noise = torch.randn_like(x)
        
        # Move precomputed tensors to same device as input
        device = x.device
        sqrt_alpha_hat = self.sqrt_alpha_hat.to(device)
        sqrt_one_minus_alpha_hat = self.sqrt_one_minus_alpha_hat.to(device)

        x_t = (
            sqrt_alpha_hat[t].unsqueeze(1) * x +
            sqrt_one_minus_alpha_hat[t].unsqueeze(1) * noise
        )

        return x_t, noise

    # ============================
    # Predict Noise
    # ============================
    def predict_noise(self, x_t, t):
        t_emb = self.time_embed(t.float())
        return self.denoise_net(x_t, t_emb)

    # ============================
    # Diffusion Loss (DDPM)
    # ============================
    def diffusion_loss(self, x):
        batch_size = x.size(0)

        t = torch.randint(0, self.timesteps, (batch_size,), device=x.device)

        x_t, noise = self.forward_diffusion(x, t)

        noise_pred = self.predict_noise(x_t, t)

        loss = F.mse_loss(noise_pred, noise)

        return loss

    # ============================
    # Reverse Diffusion (Sampling)
    # ============================
    def sample(self, x_shape, device):
        """
        Generate embeddings from noise
        x_T → x_0
        """

        x = torch.randn(x_shape).to(device)
        
        # Move precomputed tensors to device
        alphas = self.alphas.to(device)
        alpha_hat = self.alpha_hat.to(device)
        betas = self.betas.to(device)

        for t in reversed(range(self.timesteps)):

            t_tensor = torch.full(
                (x.size(0),),
                t,
                device=device,
                dtype=torch.long
            )

            noise_pred = self.predict_noise(x, t_tensor)

            alpha = alphas[t]
            alpha_hat_t = alpha_hat[t]
            beta = betas[t]

            if t > 0:
                noise = torch.randn_like(x)
            else:
                noise = torch.zeros_like(x)

            # DDPM reverse equation
            x = (1 / torch.sqrt(alpha)) * (
                x - ((1 - alpha) / torch.sqrt(1 - alpha_hat_t)) * noise_pred
            ) + torch.sqrt(beta) * noise

        return x

    # ============================
    # Generate Contrastive Views
    # ============================
    def generate_views(self, x):
        """
        Used in DiffCL training
        """
        batch_size = x.size(0)

        t1 = torch.randint(0, self.timesteps, (batch_size,), device=x.device)
        t2 = torch.randint(0, self.timesteps, (batch_size,), device=x.device)

        x1, _ = self.forward_diffusion(x, t1)
        x2, _ = self.forward_diffusion(x, t2)

        return x1, x2