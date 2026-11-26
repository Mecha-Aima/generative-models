import torch
import torch.nn as nn
from eurosat import patchify


def block(dim, heads, ff):
    return nn.TransformerEncoderLayer(dim, heads, ff, dropout=0.0, activation="gelu",
                                      batch_first=True, norm_first=True)


class MAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Linear(192, 192)
        self.pos = nn.Parameter(torch.zeros(1, 64, 192))
        self.encoder = nn.Sequential(*[block(192, 3, 768) for _ in range(6)])
        self.norm = nn.LayerNorm(192)
        self.dec_embed = nn.Linear(192, 128)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 128))
        self.dec_pos = nn.Parameter(torch.zeros(1, 64, 128))
        self.decoder = nn.Sequential(*[block(128, 4, 512) for _ in range(2)])
        self.pred = nn.Linear(128, 192)
        for p in (self.pos, self.mask_token, self.dec_pos):
            nn.init.trunc_normal_(p, std=0.02)

    def encode(self, patches, keep=None):
        x = self.patch_embed(patches) + self.pos                        # (N, 64, 192)
        if keep is not None:
            x = torch.gather(x, 1, keep.unsqueeze(-1).expand(-1, -1, 192))  # (N, 16, 192)
        return self.norm(self.encoder(x))

    def forward(self, images):
        patches = patchify(images)                                      # (N, 64, 192)
        N = patches.shape[0]
        keep = torch.rand(N, 64, device=images.device).argsort(dim=1)[:, :16]   # (N, 16)
        z = self.dec_embed(self.encode(patches, keep))                  # (N, 16, 128)
        full = self.mask_token.expand(N, 64, -1).scatter(1, keep.unsqueeze(-1).expand(-1, -1, 128), z)  # (N, 64, 128)
        pred = self.pred(self.decoder(full + self.dec_pos))             # (N, 64, 192)
        mask = torch.ones(N, 64, device=images.device).scatter(1, keep, 0.0)    # (N, 64), 1 = masked
        loss = (((pred - patches) ** 2).mean(-1) * mask).sum() / mask.sum()
        return loss, pred, mask

    def features(self, images):
        return self.encode(patchify(images)).mean(1)                    # (N, 192)
