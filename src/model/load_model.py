import torch
from transformers import AutoModelForCausalLM
from src.data.tokenization import MODEL_NAME

def load_model(torch_dtype=torch.float32, training=False):
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch_dtype,
        device_map="auto"
    )
    if training:
        model.config.use_cache = False
    else:
        model.eval()
    return model
