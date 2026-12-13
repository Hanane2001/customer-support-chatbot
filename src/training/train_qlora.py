import math
import torch
from pathlib import Path
from trl import SFTConfig
from peft import prepare_model_for_kbit_training
from src.model.load_qlora_model import load_qlora_base_model
from src.training.qlora_config import (
    QLORA_CONFIG,
    COMPUTE_DTYPE,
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
from src.training.train_lora import (
    check_gpu, get_tokenizer, 
    load_training_data, train_model, 
    create_trainer, save_trained_model, 
    save_training_metrics, plot_loss
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.csv"
OUTPUT_PATH = PROJECT_ROOT / OUTPUT_DIR
REPORT_PATH = PROJECT_ROOT / "reports" / "qlora"

def get_training_model():
    model = load_qlora_base_model()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    return model

def create_training_config(train_size):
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
        bf16=COMPUTE_DTYPE == torch.bfloat16,
        fp16=COMPUTE_DTYPE == torch.float16,

        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},

        max_length=MAX_LENGTH,
        dataset_text_field="text",

        packing=False,
        report_to="none"
    )
    return config

def main():
    check_gpu()
    tokenizer = get_tokenizer()
    train_dataset, validation_dataset = load_training_data(tokenizer)
    model = get_training_model()
    config = create_training_config(len(train_dataset))
    trainer = create_trainer(model, tokenizer, train_dataset, validation_dataset, config, QLORA_CONFIG)
    result = train_model(trainer, "QLoRA")
    save_trained_model(trainer, tokenizer, OUTPUT_PATH, "QLoRA")
    history_df = save_training_metrics(trainer, result, REPORT_PATH)
    plot_loss(history_df, REPORT_PATH, "QLoRA")
    print("QLoRA pipeline completed successfully!")

if __name__ == "__main__":
    main()