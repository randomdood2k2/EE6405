import torch
import torch.nn as nn
from transformers import AutoModel


class SentenceEncoderClassifier(nn.Module):
    """
    Encoder + pooling + MLP head for sarcasm classification.

    - Backbone: e.g. google/embeddinggemma-300m
    - Pooling: mean or cls
    - Head: 2-layer MLP → logits for 2 classes
    """

    def __init__(
        self,
        model_name: str,
        hidden_dim: int = 512,
        num_labels: int = 2,
        pooling: str = "mean",
        dropout: float = 0.2,
        use_layernorm: bool = True,
        init_scheme: str = "xavier_uniform",
    ):
        super().__init__()

        self.backbone = AutoModel.from_pretrained(model_name)
        self.pooling = pooling.lower()
        self.num_labels = num_labels

        backbone_dim = getattr(self.backbone.config, "hidden_size", None)
        if backbone_dim is None:
            # Fallback — most HF encoder models define hidden_size
            raise ValueError("Backbone config missing hidden_size")

        self.fc1 = nn.Linear(backbone_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim) if use_layernorm else nn.Identity()
        self.fc2 = nn.Linear(hidden_dim, num_labels)
        self.dropout = nn.Dropout(dropout)

        self._init_weights(init_scheme)

    def _init_weights(self, scheme: str):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if scheme == "xavier_uniform":
                    nn.init.xavier_uniform_(m.weight)
                elif scheme == "xavier_normal":
                    nn.init.xavier_normal_(m.weight)
                elif scheme == "kaiming_uniform":
                    nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                elif scheme == "kaiming_normal":
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                else:
                    nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _pool(self, hidden_states, attention_mask):
        # hidden_states: [B, L, D], attention_mask: [B, L]
        if self.pooling == "cls":
            # use first token (assumes CLS-like)
            return hidden_states[:, 0, :]
        else:
            # mean pooling over non-masked tokens
            mask = attention_mask.unsqueeze(-1).float()  # [B, L, 1]
            masked = hidden_states * mask
            lengths = mask.sum(dim=1).clamp(min=1e-6)    # [B, 1]
            return masked.sum(dim=1) / lengths

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        hidden_states = outputs.last_hidden_state  # [B, L, D]
        pooled = self._pool(hidden_states, attention_mask)  # [B, D]

        x = self.fc1(pooled)
        x = self.ln1(x)
        x = torch.relu(x)
        x = self.dropout(x)
        logits = self.fc2(x)  # [B, num_labels]

        return logits
