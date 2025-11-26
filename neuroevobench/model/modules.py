
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyVisionEncoder(nn.Module):
    def __init__(self, in_channels: int = 3, hidden_dim: int = 128, depth: int = 4):
        super().__init__()
        layers = []
        c = in_channels
        for i in range(depth):
            layers.append(nn.Conv2d(c, hidden_dim, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(2))
            c = hidden_dim
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # B, C, H, W -> B, N_tokens, D
        h = self.net(x)
        b, c, h_, w_ = h.shape
        return h.view(b, c, h_ * w_).transpose(1, 2)  # (B, N, D)


class TinyTextEncoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, n_heads: int = 4, depth: int = 2, max_len: int = 64):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape
        h = self.embed(x) + self.pos_embed[:, :t, :]
        return self.encoder(h)  # (B, T, D)


class FusionBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int = 4, mode: str = "bi"):
        super().__init__()
        self.mode = mode
        self.cross_t2v = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.cross_v2t = nn.MultiheadAttention(dim, n_heads, batch_first=True)

    def forward(self, v_tokens: torch.Tensor, t_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mode in ["t2v", "bi", "alt"]:
            v_tokens, _ = self.cross_t2v(query=v_tokens, key=t_tokens, value=t_tokens)
        if self.mode in ["v2t", "bi", "alt"]:
            t_tokens, _ = self.cross_v2t(query=t_tokens, key=v_tokens, value=v_tokens)
        return v_tokens, t_tokens


class ModalityGating(nn.Module):
    def __init__(self, dim: int, mode: str = "scalar"):
        super().__init__()
        self.mode = mode
        if mode == "scalar":
            self.alpha = nn.Parameter(torch.tensor(0.5))
        elif mode == "gate":
            self.gate = nn.Sequential(
                nn.Linear(dim * 2, dim),
                nn.ReLU(),
                nn.Linear(dim, 1),
                nn.Sigmoid(),
            )
        elif mode == "dynamic":
            self.net = nn.Sequential(
                nn.Linear(dim * 2, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
            )

    def forward(self, v_cls: torch.Tensor, t_cls: torch.Tensor) -> torch.Tensor:
        if self.mode == "scalar":
            return self.alpha * v_cls + (1.0 - self.alpha) * t_cls
        concat = torch.cat([v_cls, t_cls], dim=-1)
        if self.mode == "gate":
            g = self.gate(concat)
            return g * v_cls + (1.0 - g) * t_cls
        elif self.mode == "dynamic":
            return self.net(concat)
        else:
            return 0.5 * (v_cls + t_cls)


class RetrievalHead(nn.Module):
    def __init__(self, dim: int = 128, proj_dim: int = 128):
        super().__init__()
        self.img_proj = nn.Linear(dim, proj_dim)
        self.txt_proj = nn.Linear(dim, proj_dim)

    def forward(self, v_cls: torch.Tensor, t_cls: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return F.normalize(self.img_proj(v_cls), dim=-1), F.normalize(self.txt_proj(t_cls), dim=-1)


class VQAHead(nn.Module):
    def __init__(self, dim: int = 128, num_answers: int = 1000):
        super().__init__()
        self.fc = nn.Linear(dim, num_answers)

    def forward(self, fused_cls: torch.Tensor) -> torch.Tensor:
        return self.fc(fused_cls)
