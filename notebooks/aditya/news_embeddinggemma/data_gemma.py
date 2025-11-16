from typing import List, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizerBase


class TextDataset(Dataset):
    def __init__(self, texts: List[str], labels: Optional[List[int]] = None):
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        item = {"text": self.texts[idx]}
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def make_loader(
    texts: List[str],
    labels: Optional[List[int]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
):
    ds = TextDataset(texts, labels)

    def collate(batch):
        batch_texts = [b["text"] for b in batch]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        out = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }
        if "labels" in batch[0]:
            out["labels"] = torch.tensor(
                [b["labels"] for b in batch],
                dtype=torch.long,
            )
        return out

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=True,
    )
