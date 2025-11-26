
from typing import Tuple
import torch
from torch.utils.data import Dataset, DataLoader


class SyntheticMultimodalDataset(Dataset):
    def __init__(self, n_samples: int, image_size: int, vocab_size: int, max_text_len: int, num_answers: int = 1000):
        super().__init__()
        self.n_samples = n_samples
        self.image_size = image_size
        self.vocab_size = vocab_size
        self.max_text_len = max_text_len
        self.num_answers = num_answers

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx: int):
        image = torch.randn(3, self.image_size, self.image_size)
        length = torch.randint(low=4, high=self.max_text_len, size=(1,)).item()
        tokens = torch.randint(low=0, high=self.vocab_size, size=(length,))
        # pad to max_text_len
        padded = torch.zeros(self.max_text_len, dtype=torch.long)
        padded[:length] = tokens
        # simple random answer label
        answer = torch.randint(low=0, high=self.num_answers, size=(1,)).item()
        return image, padded, answer


def collate_fn(batch):
    images, tokens, answers = zip(*batch)
    images = torch.stack(images, dim=0)
    tokens = torch.stack(tokens, dim=0)
    answers = torch.tensor(answers, dtype=torch.long)
    return images, tokens, answers


def build_synthetic_dataloaders(cfg) -> Tuple[DataLoader, DataLoader]:
    bs = cfg["training"]["batch_size"]
    num_workers = cfg["training"]["num_workers"]
    dcfg = cfg["dataset"]
    train_ds = SyntheticMultimodalDataset(
        n_samples=dcfg["num_train"],
        image_size=dcfg["image_size"],
        vocab_size=dcfg["vocab_size"],
        max_text_len=dcfg["max_text_len"],
    )
    val_ds = SyntheticMultimodalDataset(
        n_samples=dcfg["num_val"],
        image_size=dcfg["image_size"],
        vocab_size=dcfg["vocab_size"],
        max_text_len=dcfg["max_text_len"],
    )
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=num_workers, collate_fn=collate_fn)
    return train_loader, val_loader
