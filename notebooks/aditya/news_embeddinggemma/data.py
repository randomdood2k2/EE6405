import json
import re
from typing import List, Tuple, Optional

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import torch
from scipy.sparse import csr_matrix, vstack as sp_vstack


# ---------- Loading & preprocessing ----------

def _extract_domain(url: str) -> str:
    if not url:
        return ""
    url = url.strip()
    url = re.sub(r"^https?://(www\.)?", "", url)
    return url.split("/")[0].lower()


def load_sarcasm_dataset(
    path: str,
    keep_domains: bool = True,
) -> Tuple[List[str], np.ndarray, Optional[List[str]]]:
    """
    Load sarcasm headlines dataset.

    Supports:
      - JSON list:
        [{"headline": ..., "is_sarcastic": ..., "article_link": ...}, ...]
      - JSONL:
        one JSON object per line.

    Returns:
      texts:  list of headlines
      labels: np.ndarray of shape (N,)
      domains: list of publisher domains (or None if keep_domains=False)
    """
    texts, labels, domains = [], [], []

    # Try JSON array first
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            for row in data:
                text = str(row["headline"])
                label = int(row["is_sarcastic"])
                dom = _extract_domain(row.get("article_link", "")) if keep_domains else ""
                texts.append(text)
                labels.append(label)
                domains.append(dom)
            return texts, np.array(labels, dtype=np.int64), (domains if keep_domains else None)
    except json.JSONDecodeError:
        # Fall back to JSONL
        pass

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = str(row["headline"])
            label = int(row["is_sarcastic"])
            dom = _extract_domain(row.get("article_link", "")) if keep_domains else ""
            texts.append(text)
            labels.append(label)
            domains.append(dom)

    return texts, np.array(labels, dtype=np.int64), (domains if keep_domains else None)


def sarcasm_clean(text: str) -> str:
    """
    Minimal, sarcasm-aware cleaning:

    - Lowercase
    - Normalize whitespace
    - Normalize quotes/dashes
    - DO NOT strip punctuation (it's strong sarcasm signal)
    """
    if not isinstance(text, str):
        text = str(text)

    text = text.replace("“", "\"").replace("”", "\"")
    text = text.replace("’", "'")
    text = text.replace("—", "-").replace("–", "-")
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def scrub_publisher_tokens(texts: List[str], domains: Optional[List[str]]) -> List[str]:
    """
    Optional: reduce publisher/source leakage by stripping explicit domain fragments
    from the headline texts (e.g. 'theonion', 'huffpost') when they appear literally.
    """
    if domains is None:
        return texts

    cleaned = []
    for t, d in zip(texts, domains):
        base = t
        if d:
            parts = re.split(r"[.\-]", d)
            for part in parts:
                if part and len(part) > 2:
                    base = re.sub(rf"\b{re.escape(part)}\b", "", base, flags=re.IGNORECASE)
        base = re.sub(r"\s+", " ", base).strip()
        cleaned.append(base)
    return cleaned


# ---------- Train/Test split ----------

def make_train_test_split(
    texts: List[str],
    labels: np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns train_idx, test_idx using stratified split.
    """
    idx = np.arange(len(texts))
    train_idx, test_idx = train_test_split(
        idx,
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )
    return train_idx, test_idx


# ---------- Dataset & DataLoader for sparse TF-IDF ----------

class SparseTfidfDataset(Dataset):
    def __init__(self, X: csr_matrix, y: np.ndarray):
        assert X.shape[0] == len(y)
        self.X = X
        self.y = y

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        row = self.X.getrow(idx)  # csr (1, D)
        label = int(self.y[idx])
        return row, label


def sparse_collate_fn(batch):
    """
    Batch: list of (csr_row, label).
    We:
      - stack rows -> csr_matrix
      - densify per batch -> torch.FloatTensor [B, D]
    """
    rows, labels = zip(*batch)
    X_csr = sp_vstack(rows, format="csr")
    X_dense = torch.from_numpy(X_csr.toarray()).float()
    y = torch.tensor(labels, dtype=torch.long)
    return X_dense, y


def make_dataloader(
    X: csr_matrix,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    ds = SparseTfidfDataset(X, y)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=sparse_collate_fn,
        drop_last=False,
    )
