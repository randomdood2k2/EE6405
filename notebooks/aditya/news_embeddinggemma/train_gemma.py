import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup

from model_gemma import SentenceEncoderClassifier
from eval_gemma import compute_metrics


class TrainerGemma:
    def __init__(
        self,
        model_name: str,
        hidden: int,
        dropout: float,
        use_layernorm: bool,
        init_scheme: str,
        pooling: str,
        lr_backbone: float,
        lr_head: float,
        weight_decay: float,
        max_epochs: int,
        patience: int,
        class_weights=None,
        freeze_backbone_epochs: int = 0,
        multi_gpu: bool = False,
        desc_prefix: str = "",
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.desc_prefix = desc_prefix
        self.max_epochs = max_epochs
        self.patience = patience
        self.freeze_backbone_epochs = freeze_backbone_epochs

        model = SentenceEncoderClassifier(
            model_name=model_name,
            hidden_dim=hidden,
            pooling=pooling,
            dropout=dropout,
            use_layernorm=use_layernorm,
            init_scheme=init_scheme,
        )

        if multi_gpu and torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)

        self.model = model.to(self.device)

        # Class weights (for CE)
        if class_weights is not None:
            self.class_weights = class_weights.to(self.device)
        else:
            self.class_weights = None

        # Separate param groups
        if isinstance(self.model, nn.DataParallel):
            backbone_params = self.model.module.backbone.parameters()
            head_params = (
                p
                for n, p in self.model.module.named_parameters()
                if not n.startswith("backbone.")
            )
        else:
            backbone_params = self.model.backbone.parameters()
            head_params = (
                p
                for n, p in self.model.named_parameters()
                if not n.startswith("backbone.")
            )

        self.optimizer = AdamW(
            [
                {"params": list(backbone_params), "lr": lr_backbone},
                {"params": list(head_params), "lr": lr_head},
            ],
            weight_decay=weight_decay,
        )

        self.scheduler = None  # will set up after we know num_training_steps

    def _set_backbone_trainable(self, trainable: bool):
        if isinstance(self.model, nn.DataParallel):
            mod = self.model.module
        else:
            mod = self.model
        for p in mod.backbone.parameters():
            p.requires_grad = trainable

    def fit(self, train_loader, val_loader):
        """
        Train with early stopping on validation macro-F1.
        """
        # Setup scheduler now that we know steps
        total_steps = self.max_epochs * max(1, len(train_loader))
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=max(1, total_steps // 10),
            num_training_steps=total_steps,
        )

        best_val_f1 = -1.0
        best_state = None
        best_epoch = 0
        epochs_no_improve = 0

        for epoch in range(1, self.max_epochs + 1):
            # Freeze or unfreeze backbone depending on epoch
            if epoch <= self.freeze_backbone_epochs:
                self._set_backbone_trainable(False)
            else:
                self._set_backbone_trainable(True)

            # ---- Train ----
            self.model.train()
            total_loss = 0.0

            for batch in train_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
                loss = F.cross_entropy(
                    logits,
                    labels,
                    weight=self.class_weights,
                )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()

                total_loss += loss.item() * labels.size(0)

            avg_train_loss = total_loss / len(train_loader.dataset)

            # ---- Validate ----
            self.model.eval()
            all_probs = []
            all_labels = []

            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch["input_ids"].to(self.device)
                    attention_mask = batch["attention_mask"].to(self.device)
                    labels = batch["labels"].to(self.device)

                    logits = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                    )
                    probs = torch.softmax(logits, dim=-1)

                    all_probs.append(probs.cpu())
                    all_labels.append(labels.cpu())

            all_probs = torch.cat(all_probs).numpy()
            all_labels = torch.cat(all_labels).numpy()
            metrics = compute_metrics(all_labels, all_probs)
            val_macro_f1 = metrics["macro_f1"]

            print(
                f"{self.desc_prefix}Epoch {epoch} "
                f"- train_loss={avg_train_loss:.4f} "
                f"- val_macro_f1={val_macro_f1:.4f} "
                f"- val_acc={metrics['accuracy']:.4f}"
            )

            # Early stopping on macro-F1
            if val_macro_f1 > best_val_f1:
                best_val_f1 = val_macro_f1
                best_epoch = epoch
                best_state = {
                    k: v.cpu().clone()
                    for k, v in self._underlying().state_dict().items()
                }
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break

        if best_state is not None:
            self._underlying().load_state_dict(best_state)

        return {
            "best_val_macro_f1": float(best_val_f1),
            "best_epoch": int(best_epoch),
        }

    def predict_proba(self, loader):
        """
        Returns [N,2] softmax probabilities.
        """
        self.model.eval()
        all_probs = []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.softmax(logits, dim=-1)
                all_probs.append(probs.cpu())
        return torch.cat(all_probs).numpy()

    def _underlying(self):
        # unwrap DataParallel if needed
        return self.model.module if isinstance(self.model, nn.DataParallel) else self.model
