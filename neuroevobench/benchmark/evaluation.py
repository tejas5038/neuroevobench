
from typing import Dict, Any, Tuple
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from neuroevobench.genome import Genome
from neuroevobench.model.builder import build_model_from_genome
from neuroevobench.utils.training import train_one_epoch, evaluate_retrieval_vqa


def evaluate_genome(genome: Genome, cfg: Dict[str, Any], train_loader: DataLoader,
                    val_loader: DataLoader, device: torch.device) -> Tuple[float, Dict[str, float]]:
    model = build_model_from_genome(genome, cfg).to(device)

    stage1_cfg = cfg["training"]["stage1"]
    optim = torch.optim.Adam(model.parameters(), lr=stage1_cfg["lr"])

    # Stage 1 warm-up
    train_one_epoch(
        model,
        train_loader,
        optim,
        device,
        max_steps=stage1_cfg["max_steps"]
    )

    # Stage 2 for "elite" is handled by the evolution runner if needed.
    metrics = evaluate_retrieval_vqa(model, val_loader, device)
    # Build a simple fitness combining retrieval and VQA accuracy minus a small FLOPs proxy.
    retrieval = metrics["retrieval_acc"]
    vqa_acc = metrics["vqa_acc"]
    # tiny FLOPs proxy: larger depth penalized slightly
    flops_proxy = float(genome.d_v)
    fitness = retrieval + vqa_acc - 0.1 * flops_proxy
    return fitness, metrics
