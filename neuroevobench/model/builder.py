
from typing import Dict, Any
import torch
import torch.nn as nn

from neuroevobench.genome import Genome
from .modules import TinyVisionEncoder, TinyTextEncoder, FusionBlock, ModalityGating, RetrievalHead, VQAHead


class NeuroEvoBenchModel(nn.Module):
    def __init__(self, genome: Genome, vocab_size: int, image_size: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.genome = genome
        # Vision encoder depth comes from d_v
        depth = max(2, genome.d_v // 2)
        self.vision = TinyVisionEncoder(in_channels=3, hidden_dim=hidden_dim, depth=depth)
        self.text = TinyTextEncoder(vocab_size=vocab_size, embed_dim=hidden_dim, depth=2, max_len=64)

        # Compression ratio -> number of tokens to keep
        self.compression_ratio = genome.t_c

        # Fusion layout and routing
        self.fusion = FusionBlock(dim=hidden_dim, n_heads=4, mode=genome.c_a)
        self.gating = ModalityGating(dim=hidden_dim, mode=genome.m_w)

        # Heads
        self.retrieval_head = RetrievalHead(dim=hidden_dim, proj_dim=hidden_dim)
        self.vqa_head = VQAHead(dim=hidden_dim, num_answers=1000)

    def compress_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        b, n, d = tokens.shape
        k = max(1, int(n * self.compression_ratio))
        if k >= n:
            return tokens
        # simple top-k on mean channel as a proxy for saliency
        scores = tokens.mean(dim=-1)  # (B, N)
        _, idx = scores.topk(k, dim=-1)
        idx_sorted, _ = idx.sort(dim=-1)
        batch_indices = torch.arange(b, device=tokens.device).unsqueeze(-1).expand(-1, k)
        return tokens[batch_indices, idx_sorted, :]

    def forward_backbone(self, images: torch.Tensor, input_ids: torch.Tensor):
        v_tokens = self.vision(images)
        t_tokens = self.text(input_ids)

        v_tokens = self.compress_tokens(v_tokens)
        t_tokens = self.compress_tokens(t_tokens)

        v_tokens, t_tokens = self.fusion(v_tokens, t_tokens)

        v_cls = v_tokens.mean(dim=1)
        t_cls = t_tokens[:, 0, :]  # CLS-like
        fused_cls = self.gating(v_cls, t_cls)
        return v_cls, t_cls, fused_cls

    def forward_retrieval(self, images: torch.Tensor, input_ids: torch.Tensor):
        v_cls, t_cls, _ = self.forward_backbone(images, input_ids)
        img_emb, txt_emb = self.retrieval_head(v_cls, t_cls)
        return img_emb, txt_emb

    def forward_vqa(self, images: torch.Tensor, input_ids: torch.Tensor):
        _, _, fused_cls = self.forward_backbone(images, input_ids)
        logits = self.vqa_head(fused_cls)
        return logits


def build_model_from_genome(genome: Genome, cfg: Dict[str, Any]) -> nn.Module:
    vocab_size = cfg["dataset"]["vocab_size"]
    image_size = cfg["dataset"]["image_size"]
    return NeuroEvoBenchModel(genome, vocab_size=vocab_size, image_size=image_size)
