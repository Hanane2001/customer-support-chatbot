import torch
from transformers import AutoModelForCausalLM
from src.data.tokenization import MODEL_NAME

def load_model():
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32, device_map="auto")
    model.eval()
    return model
