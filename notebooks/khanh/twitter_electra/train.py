import pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

MODEL_NAME = "google/electra-small-discriminator"
# MODEL_NAME = "bert-base-uncased"
# MODEL_NAME = "vinai/bertweet-base"

df = pd.read_csv("train.csv")

# Clean column names
df = df.rename(columns={"tweets": "text", "class": "label"})

df["label"] = df["label"].str.lower().str.strip()

# Your dataset's valid labels:
valid_labels = ["irony", "sarcasm", "regular", "figurative"]

# Filter out unexpected labels safely
df = df[df["label"].isin(valid_labels)].reset_index(drop=True)

# Map to integers
label_to_id = {label: i for i, label in enumerate(valid_labels)}
id_to_label = {i: label for i, label in enumerate(valid_labels)}

df["label"] = df["label"].map(label_to_id).astype(int)

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]  # stratify AFTER label→int
)

train_dataset = Dataset.from_pandas(train_df)
val_dataset   = Dataset.from_pandas(val_df)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

def encode(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=64
    )

train_dataset = train_dataset.map(encode, batched=True)
val_dataset   = val_dataset.map(encode, batched=True)

train_dataset = train_dataset.remove_columns(["text"])
val_dataset   = val_dataset.remove_columns(["text"])

train_dataset.set_format("torch")
val_dataset.set_format("torch")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=4,
    id2label=id_to_label,
    label2id=label_to_id
)

training_args = TrainingArguments(
    output_dir="./output",
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    num_train_epochs=5,
    weight_decay=0.01,
    logging_steps=50,
    do_eval=True,   # enable evaluation
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

trainer.train()

trainer.save_model("./final_model")
tokenizer.save_pretrained("./final_model")
