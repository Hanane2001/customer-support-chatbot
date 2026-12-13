import json
import math
import pandas as pd
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from src.data.tokenization import load_tokenization
from src.data.preprocessing import preparer_chat_template
from src.model.load_model import load_model
from src.training.lora_config import (
    LORA_CONFIG,
    NUM_TRAIN_EPOCHS,
    LEARNING_RATE,
    PER_DEVICE_TRAIN_BATCH_SIZE,
    PER_DEVICE_EVAL_BATCH_SIZE,
    GRADIENT_ACCUMULATION_STEPS,
    MAX_LENGTH,
    WEIGHT_DECAY,
    WARMUP_RATIO,
    OUTPUT_DIR
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.csv"
OUTPUT_PATH = PROJECT_ROOT / OUTPUT_DIR
REPORT_PATH = PROJECT_ROOT / "reports" / "lora"

def check_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")
    print("GPU:", torch.cuda.get_device_name(0))
    return torch.cuda.is_bf16_supported()

def load_training_data(tokenizer):
    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)
    print("Train shape:", train_df.shape)
    print("Validation shape:", validation_df.shape)
    if "text" not in train_df.columns:
        train_df = preparer_chat_template(train_df, tokenizer)
    if "text" not in validation_df.columns:
        validation_df = preparer_chat_template(validation_df, tokenizer)
    train_df = train_df.dropna(subset=["text"])
    validation_df = validation_df.dropna(subset=["text"])
    train_df = train_df[train_df["text"].str.strip() != ""].copy()
    validation_df = validation_df[validation_df["text"].str.strip() != ""].copy()
    train_dataset = Dataset.from_pandas(train_df[["text"]], preserve_index=False)
    validation_dataset = Dataset.from_pandas(validation_df[["text"]], preserve_index=False)
    print("Train examples:", len(train_dataset))
    print("Validation examples:", len(validation_dataset))
    return train_dataset, validation_dataset

def get_tokenizer():
    tokenizer = load_tokenization()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer

def get_training_model(use_bf16):
    model_dtype = (
        torch.bfloat16 if use_bf16
        else torch.float16
    )
    model = load_model(torch_dtype=model_dtype, training=True)
    return model

def create_training_config(use_bf16, train_size):
    warmup_steps = int(math.ceil(train_size / (PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)) * NUM_TRAIN_EPOCHS * WARMUP_RATIO)
    print("Warmup steps:", warmup_steps)

    config = SFTConfig(
        output_dir=str(OUTPUT_PATH),
        num_train_epochs=NUM_TRAIN_EPOCHS,

        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=warmup_steps,

        logging_strategy="steps",
        logging_steps=20,

        eval_strategy="epoch",
        save_strategy="epoch",

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        save_total_limit=2,
        fp16=not use_bf16,
        bf16=use_bf16,

        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},

        max_length=MAX_LENGTH,
        dataset_text_field="text",

        packing=False,
        report_to="none"
    )
    return config

def create_trainer(model, tokenizer, train_dataset, validation_dataset, config, peft_config):
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        peft_config=peft_config
    )
    trainer.model.print_trainable_parameters()
    return trainer

def train_model(trainer, name):
    print(f"Starting {name} Fine-Tuning...")
    result = trainer.train()
    print("Training completed.")
    return result

def save_trained_model(trainer, tokenizer, OUTPUT_PATH, name):
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(OUTPUT_PATH))
    tokenizer.save_pretrained(str(OUTPUT_PATH))
    print(f"{name} adapters saved: {OUTPUT_PATH}")

def save_training_metrics(trainer, result, REPORT_PATH):
    REPORT_PATH.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH / "train_metrics.json", "w") as file:
        json.dump(result.metrics, file, indent=4)
    history_df = pd.DataFrame(trainer.state.log_history)
    history_df.to_csv(REPORT_PATH / "training_history.csv", index=False)
    return history_df

def plot_loss(history_df, REPORT_PATH, name):
    train_loss = history_df.dropna(subset=["loss"])
    eval_loss = history_df.dropna(subset=["eval_loss"])
    if train_loss.empty and eval_loss.empty:
        print("No loss metrics available.")
        return
    plt.figure(figsize=(10, 6))
    if not train_loss.empty:
        plt.plot(train_loss["step"], train_loss["loss"], label="Training Loss")
    if not eval_loss.empty:
        plt.plot(eval_loss["step"], eval_loss["eval_loss"], marker="o", label="Validation Loss")
    plt.xlabel("Training Steps")
    plt.ylabel("Loss")
    plt.title(f"{name} Fine-Tuning - Loss Curves")
    plt.legend()
    plt.grid(True)
    REPORT_PATH.mkdir(parents=True, exist_ok=True)
    plt.savefig(REPORT_PATH / "loss_curve.png", dpi=300, bbox_inches="tight")
    plt.show()

def main():
    use_bf16 = check_gpu()
    tokenizer = get_tokenizer()
    train_dataset, validation_dataset = load_training_data(tokenizer)
    model = get_training_model(use_bf16)
    config = create_training_config(use_bf16, len(train_dataset))
    trainer = create_trainer(model, tokenizer, train_dataset, validation_dataset, config, LORA_CONFIG)
    result = train_model(trainer, "LoRA")
    save_trained_model(trainer, tokenizer, OUTPUT_PATH, "LoRA")
    history_df = save_training_metrics(trainer, result, REPORT_PATH)
    plot_loss(history_df, REPORT_PATH, "LoRA")
    print("LoRA pipeline completed successfully!")

if __name__ == "__main__":
    main()
