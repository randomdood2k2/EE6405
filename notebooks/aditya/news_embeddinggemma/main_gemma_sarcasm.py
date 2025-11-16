import argparse
import json
import os
import random
from typing import Dict, List

import numpy as np
import optuna
import torch
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging
from sklearn.model_selection import StratifiedKFold

from data import (
    load_sarcasm_dataset,
    sarcasm_clean,
    scrub_publisher_tokens,
    make_train_test_split,
)
from data_gemma import make_loader
from train_gemma import TrainerGemma
from eval_gemma import evaluate_and_plot


# ---------- utils ----------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------- Optuna objective (inner CV on TRAIN) ----------

def optuna_objective(
    trial: optuna.Trial,
    texts_train: List[str],
    labels_train: List[int],
    args,
) -> float:
    model_name = args.model_name

    # Hyperparameter search space
    hidden = trial.suggest_categorical("hidden", [256, 384, 512, 768])
    dropout = trial.suggest_categorical("dropout", [0.1, 0.15, 0.2, 0.3])
    init_scheme = trial.suggest_categorical(
        "init_scheme",
        ["xavier_uniform", "xavier_normal", "kaiming_uniform", "kaiming_normal"],
    )
    pooling = trial.suggest_categorical("pooling", ["mean", "cls"])
    max_length = trial.suggest_categorical("max_length", [128, 256])

    freeze_ep = trial.suggest_categorical("freeze_backbone_epochs", [0])

    lr_backbone = trial.suggest_float(
        "lr_backbone", args.lr_backbone_min, args.lr_backbone_max, log=True
    )
    lr_head = trial.suggest_float(
        "lr_head", args.lr_head_min, args.lr_head_max, log=True
    )
    weight_decay = trial.suggest_float(
        "weight_decay", args.wd_min, args.wd_max, log=True
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    skf = StratifiedKFold(
        n_splits=args.inner_k, shuffle=True, random_state=args.seed
    )

    macro_f1s = []

    for fold_id, (tr_idx, va_idx) in enumerate(
        skf.split(texts_train, labels_train), start=1
    ):
        x_tr = [texts_train[i] for i in tr_idx]
        y_tr = [labels_train[i] for i in tr_idx]
        x_va = [texts_train[i] for i in va_idx]
        y_va = [labels_train[i] for i in va_idx]

        tr_loader = make_loader(
            x_tr,
            y_tr,
            tokenizer,
            max_length=max_length,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
        )
        va_loader = make_loader(
            x_va,
            y_va,
            tokenizer,
            max_length=max_length,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

        # Optional class weighting
        if args.class_weighting:
            counts = np.bincount(np.array(y_tr))
            w = (counts.sum() / counts).astype(np.float32)
            w = w / w.mean()
            class_weights = torch.tensor(w, dtype=torch.float32)
        else:
            class_weights = None

        trainer = TrainerGemma(
            model_name=model_name,
            hidden=hidden,
            dropout=dropout,
            use_layernorm=True,
            init_scheme=init_scheme,
            pooling=pooling,
            lr_backbone=lr_backbone,
            lr_head=lr_head,
            weight_decay=weight_decay,
            max_epochs=args.epochs,
            patience=args.patience,
            class_weights=class_weights,
            freeze_backbone_epochs=freeze_ep,
            multi_gpu=args.multi_gpu,
            desc_prefix=f"[T{trial.number:03d}|F{fold_id}] ",
        )

        fit_info = trainer.fit(tr_loader, va_loader)
        va_prob = trainer.predict_proba(va_loader)

        from eval_gemma import compute_metrics
        m = compute_metrics(np.array(y_va), va_prob)
        macro_f1s.append(m["macro_f1"])

        trial.report(float(np.mean(macro_f1s)), step=fold_id)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return float(np.mean(macro_f1s))


# ---------- Final train + test eval ----------

def train_final_and_eval(
    best_params: Dict,
    texts_train: List[str],
    labels_train: List[int],
    texts_test: List[str],
    labels_test: List[int],
    args,
):
    from model_gemma import SentenceEncoderClassifier
    import joblib

    os.makedirs(args.out_dir, exist_ok=True)
    model_name = args.model_name

    hidden = int(best_params["hidden"])
    dropout = float(best_params["dropout"])
    init_scheme = best_params["init_scheme"]
    pooling = best_params["pooling"]
    max_length = int(best_params["max_length"])
    freeze_ep = int(best_params.get("freeze_backbone_epochs", 0))
    lr_backbone = float(best_params["lr_backbone"])
    lr_head = float(best_params["lr_head"])
    weight_decay = float(best_params["weight_decay"])

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    tr_loader = make_loader(
        texts_train,
        labels_train,
        tokenizer,
        max_length=max_length,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    te_loader = make_loader(
        texts_test,
        labels_test,
        tokenizer,
        max_length=max_length,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # class weights
    if args.class_weighting:
        counts = np.bincount(np.array(labels_train))
        w = (counts.sum() / counts).astype(np.float32)
        w = w / w.mean()
        class_weights = torch.tensor(w, dtype=torch.float32)
    else:
        class_weights = None

    trainer = TrainerGemma(
        model_name=model_name,
        hidden=hidden,
        dropout=dropout,
        use_layernorm=True,
        init_scheme=init_scheme,
        pooling=pooling,
        lr_backbone=lr_backbone,
        lr_head=lr_head,
        weight_decay=weight_decay,
        max_epochs=args.epochs,
        patience=args.patience,
        class_weights=class_weights,
        freeze_backbone_epochs=freeze_ep,
        multi_gpu=args.multi_gpu,
        desc_prefix="[FINAL] ",
    )

    fit_info = trainer.fit(tr_loader, te_loader)
    print(
        f"[FINAL] best_val_macro_f1={fit_info['best_val_macro_f1']:.4f} "
        f"at epoch={fit_info['best_epoch']}"
    )

    # Test eval + plots
    te_prob = trainer.predict_proba(te_loader)
    metrics = evaluate_and_plot(
        np.array(labels_test),
        te_prob,
        out_dir=args.out_dir,
        prefix="test",
    )
    print(json.dumps(metrics, indent=2))

    # ----- Save inference bundle -----
    # 1) model weights (encoder + head)
    model_obj = trainer._underlying()  # SentenceEncoderClassifier
    torch.save(
        model_obj.state_dict(),
        os.path.join(args.out_dir, "gemma_model_final.pt"),
    )

    # 2) tokenizer
    tokenizer.save_pretrained(os.path.join(args.out_dir, "tokenizer"))

    # 3) config
    cfg = {
        "model_name": model_name,
        "hidden": hidden,
        "dropout": dropout,
        "init_scheme": init_scheme,
        "pooling": pooling,
        "max_length": max_length,
        "freeze_backbone_epochs": freeze_ep,
        "lr_backbone": lr_backbone,
        "lr_head": lr_head,
        "weight_decay": weight_decay,
        "best_params": best_params,
    }
    with open(
        os.path.join(args.out_dir, "config_final.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(cfg, f, indent=2)


# ---------- CLI ----------

def parse_args():
    ap = argparse.ArgumentParser("EmbeddingGemma-300M sarcasm classifier")

    ap.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to Sarcasm_Headlines_Dataset.json / .jsonl",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default="gemma_sarcasm_outputs",
    )
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument(
        "--model_name",
        type=str,
        default="google/embeddinggemma-300m",
    )

    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--class_weighting", action="store_true")
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--multi_gpu", action="store_true")

    # Optuna
    ap.add_argument("--n_trials", type=int, default=20)
    ap.add_argument("--inner_k", type=int, default=3)
    ap.add_argument("--lr_backbone_min", type=float, default=5e-6)
    ap.add_argument("--lr_backbone_max", type=float, default=5e-5)
    ap.add_argument("--lr_head_min", type=float, default=1e-5)
    ap.add_argument("--lr_head_max", type=float, default=5e-3)
    ap.add_argument("--wd_min", type=float, default=1e-6)
    ap.add_argument("--wd_max", type=float, default=1e-2)

    ap.add_argument("--scrub_publishers", action="store_true")
    return ap.parse_args()


def main():
    hf_logging.set_verbosity_error()
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    # Load sarcasm dataset (shared with TF-IDF pipeline)
    texts, labels, domains = load_sarcasm_dataset(args.data_path, keep_domains=True)
    texts = [sarcasm_clean(t) for t in texts]
    if args.scrub_publishers:
        texts = scrub_publisher_tokens(texts, domains)

    texts = np.array(texts)
    labels = np.array(labels, dtype=np.int64)

    # Single held-out test split
    train_idx, test_idx = make_train_test_split(
        texts.tolist(),
        labels,
        test_size=args.test_size,
        seed=args.seed,
    )
    texts_train = texts[train_idx].tolist()
    labels_train = labels[train_idx].tolist()
    texts_test = texts[test_idx].tolist()
    labels_test = labels[test_idx].tolist()

    # ----- Optuna HPO on TRAIN -----
    def _obj(trial):
        return optuna_objective(trial, texts_train, labels_train, args)

    study = optuna.create_study(direction="maximize")
    study.optimize(_obj, n_trials=args.n_trials, show_progress_bar=False)

    best_trial = study.best_trial
    best_params = best_trial.params

    with open(
        os.path.join(args.out_dir, "optuna_best.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(
            {
                "best_macro_f1": float(study.best_value),
                "best_params": best_params,
            },
            f,
            indent=2,
        )

    # ----- Final train + test eval -----
    train_final_and_eval(
        best_params,
        texts_train,
        labels_train,
        texts_test,
        labels_test,
        args,
    )


if __name__ == "__main__":
    main()
