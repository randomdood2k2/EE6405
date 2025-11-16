import pandas as pd
import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

CHECKPOINT = "./output/checkpoint-10180"  # checkpoint folder
FINAL_MODEL = "./final_model"            # final model + tokenizer folder
TEST_FILE = "test.csv"                   # CSV to evaluate
MAX_LENGTH = 64
METRICS_IMAGE = "evaluation_metrics.png"

valid_labels = ["irony", "sarcasm", "regular", "figurative"]
label_to_id = {label: i for i, label in enumerate(valid_labels)}
id_to_label = {i: label for i, label in enumerate(valid_labels)}

model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT)
tokenizer = AutoTokenizer.from_pretrained(FINAL_MODEL)

df = pd.read_csv(TEST_FILE)

df = df.rename(columns={"tweets": "text", "class": "label"})
df["text"] = df["text"].astype(str).fillna("")
df["label"] = df["label"].str.lower().str.strip()


df = df[df["label"].isin(valid_labels)].reset_index(drop=True)
df["label"] = df["label"].map(label_to_id)

dataset = Dataset.from_pandas(df)

def encode(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=MAX_LENGTH)

dataset = dataset.map(encode, batched=True)
dataset = dataset.remove_columns(["text"])
dataset.set_format("torch")

trainer = Trainer(model=model)
predictions = trainer.predict(dataset)

logits = predictions.predictions
predicted_ids = np.argmax(logits, axis=1)
predicted_labels = [id_to_label[i] for i in predicted_ids]

true_labels = np.array(dataset["label"])
acc = accuracy_score(true_labels, predicted_ids)
cm = confusion_matrix(true_labels, predicted_ids)
report = classification_report(true_labels, predicted_ids, target_names=valid_labels)

print("Accuracy:", acc)
print("Classification Report:\n", report)

fig = plt.figure(figsize=(12, 12))

ax1 = fig.add_subplot(2, 1, 1)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=valid_labels,
            yticklabels=valid_labels, ax=ax1)
ax1.set_xlabel("Predicted")
ax1.set_ylabel("True")
ax1.set_title("Confusion Matrix")

ax2 = fig.add_subplot(2, 1, 2)
ax2.axis("off")
metrics_text = f"Accuracy: {acc:.4f}\n\nClassification Report:\n{report}"
ax2.text(0, 0.5, metrics_text, fontsize=10, fontfamily="monospace")

plt.tight_layout()
fig.savefig(METRICS_IMAGE, dpi=300)
plt.close(fig)
print(f"Saved evaluation metrics image to {METRICS_IMAGE}")

df["predicted_label"] = predicted_labels
df.to_csv("predictions_with_labels.csv", index=False)
print("Predictions saved to predictions_with_labels.csv")
