"""
IMDb Sentiment Analysis with DistilBERT (CSV-based)

This script fine-tunes a pre-trained DistilBERT model for binary sentiment
classification on the "IMDB Dataset of 50K Movie Reviews" CSV.

Pipeline:
- load the CSV with pandas
- map sentiment ("positive"/"negative") to numeric labels (1/0)
- split into train/validation sets
- tokenize reviews with DistilBERT tokenizer
- fine-tune DistilBERT using the Hugging Face Trainer API
- evaluate on the validation set (accuracy, precision, recall, F1)
- save the fine-tuned model and tokenizer

Expected CSV format:
- text column:  "review"
- label column: "sentiment" with values "positive" or "negative"
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)


# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

# Path to the IMDb CSV file.
# For local use: put the CSV next to this script and keep the default.
# For Kaggle: update CSV_PATH to the /kaggle/input/... path.
CSV_PATH = "IMDB_Dataset.csv"

TEXT_COL = "review"
SENTIMENT_COL = "sentiment"

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256
BATCH_SIZE = 8
NUM_EPOCHS = 1
OUTPUT_DIR = "./imdb-distilbert-model"

# Subsample for faster experiments. Set to None to use all rows.
SUBSAMPLE_N = 3000


# -------------------------------------------------------------------
# Data loading and preprocessing
# -------------------------------------------------------------------

def load_and_prepare_data(
    csv_path: str,
    text_col: str,
    sentiment_col: str,
    subsample_n: int | None = None,
):
    df = pd.read_csv(csv_path)

    # Map "positive"/"negative" to 1/0
    label_map = {"negative": 0, "positive": 1}
    df["label"] = df[sentiment_col].map(label_map)
    df = df.dropna(subset=["label"])

    if subsample_n is not None and subsample_n < len(df):
        df = df.sample(n=subsample_n, random_state=42)

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df[text_col].tolist(),
        df["label"].tolist(),
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    return train_texts, val_texts, train_labels, val_labels


class IMDBDataset(Dataset):
    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer: DistilBertTokenizerFast,
        max_length: int,
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        text = str(self.texts[idx])
        label = int(self.labels[idx])

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item["labels"] = torch.tensor(label, dtype=torch.long)

        return item


# -------------------------------------------------------------------
# Metrics
# -------------------------------------------------------------------

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds)
    rec = recall_score(labels, preds)
    f1 = f1_score(labels, preds)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

if __name__ == "__main__":
    # Optional: disable Weights & Biases integration
    import os
    os.environ["WANDB_DISABLED"] = "true"

    # 1. Load and split data
    train_texts, val_texts, train_labels, val_labels = load_and_prepare_data(
        CSV_PATH,
        TEXT_COL,
        SENTIMENT_COL,
        subsample_n=SUBSAMPLE_N,
    )

    print("Train size:", len(train_texts))
    print("Val size:", len(val_texts))

    # 2. Tokenizer and datasets
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)

    train_dataset = IMDBDataset(train_texts, train_labels, tokenizer, MAX_LENGTH)
    val_dataset = IMDBDataset(val_texts, val_labels, tokenizer, MAX_LENGTH)

    # 3. Model
    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
    )

    # 4. Training arguments (simple version for older transformers)
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_steps=50,
    )

    # 5. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    # 6. Train
    trainer.train()

    # 7. Evaluate
    metrics = trainer.evaluate()
    print("Validation metrics:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    # 8. Save model and tokenizer
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model and tokenizer saved to {OUTPUT_DIR}")
