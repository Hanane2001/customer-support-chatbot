import torch
from pathlib import Path
from peft import PeftModel
from src.data.tokenization import load_tokenization
from src.model.load_model import load_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ADAPTER_PATH = PROJECT_ROOT / "models" / "lora"
SYSTEM_PROMPT = ("You are a helpful customer support assistant.")
MAX_NEW_TOKENS = 150

def check_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")
    print("GPU:", torch.cuda.get_device_name(0))

def get_tokenizer():
    tokenizer = load_tokenization()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer

def load_lora_model():
    if not ADAPTER_PATH.exists():
        raise FileNotFoundError(f"LoRA adapter not found: {ADAPTER_PATH}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")
    use_bf16 = torch.cuda.is_bf16_supported()
    model_dtype = (
        torch.bfloat16 if use_bf16
        else torch.float16
    )
    base_model = load_model(torch_dtype=model_dtype, training=False)
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_PATH))
    model.eval()
    print("LoRA model loaded successfully.")
    return model

def generate_response(question, model, tokenizer):
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": question
        }
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = inputs.to(device)
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    generated_tokens = outputs[0, inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return response.strip()

def test_questions(model, tokenizer):
    questions = [
        "I want to reset my password.",
        "Where is my order?",
        "I want to request a refund.",
        "My payment was declined. What should I do?"
    ]
    for question in questions:
        print("\nCustomer:", question)
        answer = generate_response(question, model, tokenizer)
        print("Assistant:", answer)
        print("-" * 60)

def main():
    check_gpu()
    tokenizer = get_tokenizer()
    model = load_lora_model()
    test_questions(model, tokenizer)
    print("\nLoRA testing completed successfully!")

if __name__ == "__main__":
    main()