import torch
import torch.nn.functional as F
from diffusers import UNet2DModel

T = 1000
betas = torch.linspace(1e-4, 0.02, T)
alphas = 1 - betas
abar = torch.cumprod(alphas, dim=0)


def make_unet():
    return UNet2DModel(
        sample_size=28, in_channels=1, out_channels=1, layers_per_block=2,
        block_out_channels=(32, 64, 128),
        down_block_types=("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
        num_class_embeds=40)


def q_sample(x0, t, eps):
    a = abar.to(x0.device)[t].reshape(-1, 1, 1, 1)                  # (N, 1, 1, 1)
    return a.sqrt() * x0 + (1 - a).sqrt() * eps


def loss_fn(unet, x0, y):
    t = torch.randint(0, T, (len(x0),), device=x0.device)           # t = 0..T-1 is the paper's t = 1..T
    eps = torch.randn_like(x0)
    pred = unet(q_sample(x0, t, eps), t, class_labels=y).sample     # (N, 1, 28, 28)
    return F.mse_loss(pred, eps)


@torch.no_grad()
def sample(unet, y, keep):
    x = torch.randn(len(y), 1, 28, 28, device=y.device)
    saved = {}
    for t in range(T - 1, -1, -1):
        if t in keep:
            saved[t] = x[0].clone()                                 # (1, 28, 28) state x_t of the first sample
        eps = unet(x, torch.full((len(y),), t, device=y.device), class_labels=y).sample
        x = (x - betas[t] / (1 - abar[t]).sqrt() * eps) / alphas[t].sqrt()
        if t > 0:
            x = x + betas[t].sqrt() * torch.randn_like(x)
    return x.clamp(-1, 1), saved
