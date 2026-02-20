# scripts/train_text.py
import os
import argparse
import numpy as np
from datasets import load_dataset, ClassLabel, load_metric
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding)
import torch
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='macro', zero_division=0)
    return {"accuracy": acc, "precision": p, "recall": r, "f1": f1}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join("data", "text"), help="dir with train.csv val.csv test.csv")
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--output-dir", default=os.path.join("outputs", "text_model"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze transformer backbone and only train classifier head")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # load dataset from CSVs
    data_files = {"train": os.path.join(args.data_dir, "train.csv"),
                  "validation": os.path.join(args.data_dir, "val.csv"),
                  "test": os.path.join(args.data_dir, "test.csv")}
    ds = load_dataset("csv", data_files=data_files)

    # determine text column name (first column aside from label)
    cols = ds['train'].column_names
    text_col = [c for c in cols if c != 'label'][0]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    def preprocess_fn(examples):
        return tokenizer(examples[text_col], truncation=True, max_length=args.max_len)

    tokenized = ds.map(preprocess_fn, batched=True)

    num_labels = len(set(ds['train']['label']))
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)

    if args.freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("classifier") and "classifier" not in name:
                param.requires_grad = False
        print("Backbone frozen. Only classifier head will update.")

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        logging_dir=os.path.join(args.output_dir, "logs"),
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=3,
        seed=args.seed,
        fp16=False,
        dataloader_drop_last=False,
        run_name="text_model"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    trainer.train()
    print("Training finished. Evaluating on test set...")
    res = trainer.predict(tokenized["test"])
    print("Test metrics:", compute_metrics(res))
    # save predictions + probabilities
    preds = np.argmax(res.predictions, axis=1)
    probs = torch.softmax(torch.tensor(res.predictions), dim=1).numpy()
    df_test = pd.read_csv(data_files["test"])
    df_test["pred"] = preds
    df_test["prob_0"] = probs[:,0]
    df_test["prob_1"] = probs[:,1]
    df_test.to_csv(os.path.join(args.output_dir, "test_predictions.csv"), index=False)
    print("Saved test predictions to", os.path.join(args.output_dir, "test_predictions.csv"))

if __name__ == "__main__":
    main()
