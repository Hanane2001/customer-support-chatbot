import gc
import json
import time
import torch
import pandas as pd
import evaluate
from pathlib import Path
from peft import PeftModel
from src.data.tokenization import load_tokenization
from src.model.load_model import load_model
from src.model.load_qlora_model import load_qlora_base_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
LORA_PATH = PROJECT_ROOT / "models" / "lora"
QLORA_PATH = PROJECT_ROOT / "models" / "qlora"
REPORT_PATH = PROJECT_ROOT / "reports" / "evaluation"
SYSTEM_PROMPT = "You are a helpful customer support assistant."
MAX_NEW_TOKENS = 150
MAX_TEST_SAMPLES = 100

def get_tokenizer():
    tokenizer = load_tokenization()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

def load_test_data():
    df = pd.read_csv(TEST_PATH)
    df = df.dropna(subset=["instruction", "response"]).copy()
    df["instruction"] = df["instruction"].astype(str)
    df["response"] = df["response"].astype(str)
    df = df[(df["instruction"].str.strip() != "") & (df["response"].str.strip() != "")].copy()
    if MAX_TEST_SAMPLES is not None:
        df = df.head(MAX_TEST_SAMPLES)
    if df.empty:
        raise ValueError("Test dataset is empty.")
    return df.reset_index(drop=True)

def load_evaluation_model(model_type):
    if model_type == "base":
        model = load_model(
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported()
            else torch.float16,
            training=False
        )
    elif model_type == "lora":
        base_model = load_model(
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported()
            else torch.float16,
            training=False
        )
        model = PeftModel.from_pretrained(base_model, str(LORA_PATH))
    elif model_type == "qlora":
        base_model = load_qlora_base_model()
        model = PeftModel.from_pretrained(base_model, str(QLORA_PATH))
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    model.config.use_cache = True
    model.eval()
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
    prompt = tokenizer.apply_chat_template( messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = inputs.to(device)
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    generated_tokens = outputs[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


def evaluate_one_model(model_type, df, tokenizer):
    print(f"\nEvaluating {model_type.upper()}...")
    model = load_evaluation_model(model_type)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start_time = time.perf_counter()
    predictions = []
    for index, row in df.iterrows():
        answer = generate_response(row["instruction"], model, tokenizer)
        predictions.append(answer)
        if (index + 1) % 10 == 0:
            print(f"Processed {index + 1}/{len(df)}")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_time = time.perf_counter() - start_time
    peak_memory = (torch.cuda.max_memory_allocated() / (1024 ** 3))
    results = {
        "predictions": predictions,
        "generation_time_seconds": elapsed_time,
        "average_time_per_question": elapsed_time / len(df),
        "peak_gpu_memory_gb": peak_memory
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def calculate_metrics(predictions, references):
    bleu = evaluate.load("sacrebleu")
    rouge = evaluate.load("rouge")
    bertscore = evaluate.load("bertscore")
    bleu_result = bleu.compute(predictions=predictions, references=[[ref] for ref in references])
    rouge_result = rouge.compute(predictions=predictions, references=references)
    bert_result = bertscore.compute(predictions=predictions, references=references, lang="en")
    return {
        "BLEU": bleu_result["score"],
        "ROUGE-1": rouge_result["rouge1"],
        "ROUGE-2": rouge_result["rouge2"],
        "ROUGE-L": rouge_result["rougeL"],
        "BERTScore_F1": sum(bert_result["f1"]) / len(bert_result["f1"])
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")
    REPORT_PATH.mkdir(parents=True, exist_ok=True)
    tokenizer = get_tokenizer()
    df = load_test_data()
    references = df["response"].tolist()
    all_results = {}
    predictions_df = df[["instruction", "response"]].copy()
    for model_type in ["base", "lora", "qlora"]:
        results = evaluate_one_model(model_type, df, tokenizer)
        predictions = results["predictions"]
        metrics = calculate_metrics(predictions, references)
        all_results[model_type] = {
            **metrics,
            "generation_time_seconds": results["generation_time_seconds"],
            "average_time_per_question": results["average_time_per_question"],
            "peak_gpu_memory_gb": results["peak_gpu_memory_gb"]
        }
        predictions_df[f"{model_type}_prediction"] = predictions
        print(f"\n{model_type.upper()} results:")
        print(json.dumps(all_results[model_type], indent=4))
    predictions_df.to_csv( REPORT_PATH / "model_predictions.csv", index=False, encoding="utf-8-sig")
    with open(REPORT_PATH / "comparison_metrics.json", "w") as file:
        json.dump(all_results, file, indent=4)
    print("\nEvaluation completed successfully!")

if __name__ == "__main__":
    main()