import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoTokenizer

from model_gemma import SentenceEncoderClassifier


def load_bundle(bundle_dir: str):
    with open(os.path.join(bundle_dir, "config_final.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    model_name = cfg["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(bundle_dir, "tokenizer"))

    model = SentenceEncoderClassifier(
        model_name=model_name,
        hidden_dim=cfg["hidden"],
        pooling=cfg["pooling"],
        dropout=cfg["dropout"],
        use_layernorm=True,
        init_scheme=cfg["init_scheme"],
    )

    state = torch.load(
        os.path.join(bundle_dir, "gemma_model_final.pt"),
        map_location="cpu",
    )
    model.load_state_dict(state)
    model.eval()

    return model, tokenizer, cfg


def predict(texts, model, tokenizer, cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=cfg["max_length"],
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

    preds = np.argmax(probs, axis=1)
    return preds, probs


def main():
    ap = argparse.ArgumentParser("Inference with Gemma sarcasm model")
    ap.add_argument("--bundle_dir", required=True)
    ap.add_argument("--text", required=True, nargs="+",
                    help="Headline(s) to score")
    args = ap.parse_args()

    model, tokenizer, cfg = load_bundle(args.bundle_dir)
    preds, probs = predict(args.text, model, tokenizer, cfg)

    for t, y, p in zip(args.text, preds, probs):
        label = "sarcastic" if y == 1 else "non-sarcastic"
        print(f"[{label} | p_sarcastic={p[1]:.3f}] {t}")


if __name__ == "__main__":
    main()
