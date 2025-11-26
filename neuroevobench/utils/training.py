
from typing import Dict
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


def train_one_epoch(model: torch.nn.Module,
                    loader: DataLoader,
                    optimizer: torch.optim.Optimizer,
                    device: torch.device,
                    max_steps: int = 100) -> None:
    model.train()
    step = 0
    pbar = tqdm(loader, desc="Stage1 train", leave=False)
    for images, tokens, answers in pbar:
        images = images.to(device)
        tokens = tokens.to(device)
        answers = answers.to(device)

        img_emb, txt_emb = model.forward_retrieval(images, tokens)
        logits_vqa = model.forward_vqa(images, tokens)

        # Retrieval contrastive loss (symmetric)
        logits = img_emb @ txt_emb.t()
        labels = torch.arange(logits.size(0), device=device)
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.t(), labels)
        loss_retrieval = 0.5 * (loss_i2t + loss_t2i)

        loss_vqa = F.cross_entropy(logits_vqa, answers)
        loss = loss_retrieval + loss_vqa

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pbar.set_postfix({"loss": float(loss.item())})
        step += 1
        if step >= max_steps:
            break


@torch.no_grad()
def evaluate_retrieval_vqa(model: torch.nn.Module,
                           loader: DataLoader,
                           device: torch.device) -> Dict[str, float]:
    model.eval()
    total = 0
    correct_retrieval = 0
    correct_vqa = 0

    for images, tokens, answers in loader:
        images = images.to(device)
        tokens = tokens.to(device)
        answers = answers.to(device)

        img_emb, txt_emb = model.forward_retrieval(images, tokens)
        logits_vqa = model.forward_vqa(images, tokens)

        # Retrieval top-1 correctness: diagonal of similarity matrix
        sims = img_emb @ txt_emb.t()
        pred_text = sims.argmax(dim=-1)
        labels = torch.arange(sims.size(0), device=device)
        correct_retrieval += (pred_text == labels).sum().item()

        # VQA accuracy
        pred_ans = logits_vqa.argmax(dim=-1)
        correct_vqa += (pred_ans == answers).sum().item()

        total += images.size(0)

    retrieval_acc = correct_retrieval / total if total > 0 else 0.0
    vqa_acc = correct_vqa / total if total > 0 else 0.0
    return {
        "retrieval_acc": retrieval_acc,
        "vqa_acc": vqa_acc,
    }
