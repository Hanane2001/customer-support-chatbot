from peft import LoraConfig, TaskType

LORA_CONFIG = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "v_proj"]
)

NUM_TRAIN_EPOCHS = 10
LEARNING_RATE = 2e-4

PER_DEVICE_TRAIN_BATCH_SIZE = 1
PER_DEVICE_EVAL_BATCH_SIZE = 1

GRADIENT_ACCUMULATION_STEPS = 8
MAX_LENGTH = 512

WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.03

OUTPUT_DIR = "models/lora"