"""Fine-tune a small text classifier to imitate the LLM router.

    pip install -e ".[train]"
    python training/train_router.py                        # distilbert, ~66M params
    python training/train_router.py --base answerdotai/ModernBERT-base --out models/rt-modernbert
    python training/train_router.py --push-to your-username/routewise-router

A free Colab or Kaggle GPU trains a few thousand rows in minutes. Runs are tracked in MLflow.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from routewise.router.base import ROUTES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/router")
    parser.add_argument("--base", default="distilbert-base-uncased")
    parser.add_argument("--out", default="models/router")
    parser.add_argument("--epochs", type=float, default=15)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--class-weights", action="store_true", help="counter rare routes")
    parser.add_argument("--push-to", help="Hugging Face Hub repo id to upload the model to")
    args = parser.parse_args()

    import mlflow
    import numpy as np
    import torch
    from datasets import load_dataset
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    label2id = {r: i for i, r in enumerate(ROUTES)}
    id2label = {i: r for r, i in label2id.items()}
    files = {s: str(Path(args.data) / f"{s}.jsonl") for s in ("train", "val", "test")}
    data = load_dataset("json", data_files=files)
    tokenizer = AutoTokenizer.from_pretrained(args.base)

    def encode(batch):
        enc = tokenizer(batch["text"], truncation=True, max_length=512)
        enc["labels"] = [label2id[label] for label in batch["label"]]
        return enc

    data = data.map(encode, batched=True, remove_columns=data["train"].column_names)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=len(ROUTES), id2label=id2label, label2id=label2id
    )

    weights = None
    if args.class_weights:
        counts = Counter(data["train"]["labels"])
        total = sum(counts.values())
        weights = torch.tensor(
            [total / (len(ROUTES) * counts.get(i, 1)) for i in range(len(ROUTES))],
            dtype=torch.float,
        )

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if weights is None:
                return super().compute_loss(model, inputs, return_outputs, **kwargs)
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(outputs.logits.device))
            loss = loss_fn(outputs.logits, labels)
            return (loss, outputs) if return_outputs else loss

    def metrics(pred):
        preds = np.argmax(pred.predictions, axis=-1)
        return {
            "accuracy": accuracy_score(pred.label_ids, preds),
            "macro_f1": f1_score(pred.label_ids, preds, average="macro"),
        }

    training_args = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        fp16=torch.cuda.is_available(),  # faster, and fits a 4 GB laptop GPU
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=20,
        report_to=["mlflow"],
    )
    mlflow.set_experiment("routewise-router")
    with mlflow.start_run(run_name=f"train-{args.base.split('/')[-1]}"):
        mlflow.log_params({"base": args.base, "class_weights": args.class_weights,
                           "train_rows": len(data["train"])})
        trainer = WeightedTrainer(
            model=model,
            args=training_args,
            train_dataset=data["train"],
            eval_dataset=data["val"],
            processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer),
            compute_metrics=metrics,
        )
        trainer.train()
        test = trainer.evaluate(data["test"], metric_key_prefix="test")
        mlflow.log_metrics({k: v for k, v in test.items() if isinstance(v, float)})
        print(json.dumps(test, indent=2))

    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved to {args.out}")
    if args.push_to:
        model.push_to_hub(args.push_to)
        tokenizer.push_to_hub(args.push_to)
        print(f"pushed to https://huggingface.co/{args.push_to}")


if __name__ == "__main__":
    main()
