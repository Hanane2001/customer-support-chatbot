import torch
from transformers import AutoModelForCausalLM
from src.data.tokenization import MODEL_NAME
from src.training.qlora_config import QUANTIZATION_CONFIG

def load_qlora_base_model():
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires a CUDA GPU.")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=QUANTIZATION_CONFIG,
        device_map={"": torch.cuda.current_device()}
    )
    model.config.use_cache = False
    return model
