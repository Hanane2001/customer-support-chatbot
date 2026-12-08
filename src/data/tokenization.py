import pandas as pd
from transformers import AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

def load_tokenization():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return tokenizer

def inspect_tokenization(text, tokenizer):
  inputs = tokenizer(text, return_tensors="pt")
  input_ids = inputs['input_ids']
  tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
  decoded = tokenizer.decode(input_ids[0], skip_special_tokens=True)
  return tokens, input_ids[0], decoded