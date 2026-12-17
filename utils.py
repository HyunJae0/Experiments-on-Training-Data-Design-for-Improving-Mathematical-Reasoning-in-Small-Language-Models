from __future__ import annotations

import gc
import json
import math
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"  
RUNS_DIR = ROOT / "runs"
RESULTS_DIR = ROOT / "results"

SEED = 42
PROMPT = "Problem:\n{problem}\n\nSolution:\n"
EOS_ID = 151643  # <|endoftext|>
MAX_NEW_TOKENS = 2048
MODELS = {
    "math_1_5b": ("Qwen/Qwen2.5-Math-1.5B", "4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2"),
    "general_1_5b": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "general_0_5b": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
}
EXPERIMENTS = {
    "exp1": ("q4096_s1", "q8192_s1", "q12288_s1", "q16384_s1", "q4096_s2", "q4096_s3", "q4096_s4"),
    "exp2": ("L1", "S1", "SB"),
    "exp3": ("T72", "T3"),
}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MATH500 = ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def extract_last_boxed(text: str) -> str | None:
    starts = []
    for marker in (r"\boxed{", r"\fbox{"):
        offset = 0
        while (index := text.find(marker, offset)) >= 0:
            starts.append((index, marker))
            offset = index + len(marker)
    for index, marker in sorted(starts, reverse=True):
        content_start = index + len(marker)
        depth = 1
        for position in range(content_start, len(text)):
            if text[position] in "{}" and (position == 0 or text[position - 1] != "\\"):
                depth += 1 if text[position] == "{" else -1
                if depth == 0:
                    return text[content_start:position].strip()
    return None


def score_prediction(answer: str, prediction: str) -> dict:
    from math_verify import parse, verify

    try:
        gold = parse(f"${answer}$", extraction_mode="first_match", parsing_timeout=None)
        boxed = extract_last_boxed(prediction)
        target, method = [], "math_verify_fallback"
        if boxed is not None:
            target = parse(f"${boxed}$", extraction_mode="first_match", parsing_timeout=None)
            method = "last_boxed" if target else method
        if not target:
            target = parse(prediction, extraction_mode="first_match", parsing_timeout=None)
        correct = bool(verify(gold, target, timeout_seconds=None)) if gold and target else False
        return {
            "correct": correct, "gold_parse_success": bool(gold), "prediction_parse_success": bool(target),
            "extraction_method": method, "extracted_answer": boxed, "scoring_error": None,
        }
    except Exception as error:
        return {
            "correct": False, "gold_parse_success": False, "prediction_parse_success": False,
            "extraction_method": "error", "extracted_answer": None,
            "scoring_error": f"{type(error).__name__}: {error}",
        }


def run_scorer(payload: list[dict], timeout: int) -> list[dict]:
    done = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        capture_output=True, timeout=timeout,
    )
    if done.returncode:
        raise RuntimeError(f"scorer failed: {done.stderr.decode('utf-8', 'replace')[-2000:]}")
    return json.loads(done.stdout.decode("utf-8"))


def score_batch(answers: list[str], predictions: list[str]) -> list[dict]:
    payload = [{"answer": answer, "prediction": prediction} for answer, prediction in zip(answers, predictions)]
    try:
        return run_scorer(payload, 60)
    except subprocess.TimeoutExpired:
        pass
    results = []
    for item in payload:
        try:
            results.append(run_scorer([item], 30)[0])
        except subprocess.TimeoutExpired:   
            results.append({
                "correct": False, "gold_parse_success": True, "prediction_parse_success": False,
                "extraction_method": "external_scoring_timeout", "extracted_answer": None,
                "scoring_error": "math_verify did not finish in 30 seconds",
            })
    return results


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(model_key: str, adapter: Path | None = None, trainable: bool = False):
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo, revision = MODELS[model_key]
    path = snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    tokenizer = AutoTokenizer.from_pretrained(path)
    if tokenizer.eos_token_id != EOS_ID:
        raise RuntimeError(f"{model_key}: EOS token id {tokenizer.eos_token_id}, expected {EOS_ID}")
    tokenizer.padding_side = "right" if trainable else "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation="sdpa")
    model.config.use_cache = not trainable
    if trainable:
        config = LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05,
                            target_modules=LORA_TARGETS, bias="none", init_lora_weights=True)
        model = get_peft_model(model, config)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    elif adapter is not None:
        model = PeftModel.from_pretrained(model, adapter)
    return model.to("cuda"), tokenizer


def encode(row: dict, tokenizer) -> tuple[list[int], list[int]]:
    prompt = tokenizer.encode(PROMPT.format(problem=row["problem"]), add_special_tokens=False)
    solution = tokenizer.encode(row["generated_solution"], add_special_tokens=False) + [EOS_ID]
    if len(solution) != row["supervised_tokens"]:
        raise RuntimeError("tokenizer gives another length than the training file")
    return prompt + solution, [-100] * len(prompt) + solution  


def collate(examples: list[tuple[list[int], list[int]]], pad_id: int) -> dict:
    import torch

    width = max(len(ids) for ids, _ in examples)

    def padded(values, fill):
        return values + [fill] * (width - len(values))

    return {
        "input_ids": torch.tensor([padded(ids, pad_id) for ids, _ in examples]).cuda(),
        "labels": torch.tensor([padded(labels, -100) for _, labels in examples]).cuda(),
        "attention_mask": torch.tensor([padded([1] * len(ids), 0) for ids, _ in examples]).cuda(),
    }


def train(model_key: str, condition: str) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import get_cosine_schedule_with_warmup

    experiment = next(name for name, conditions in EXPERIMENTS.items() if condition in conditions)
    rows = read_jsonl(DATA_DIR / experiment / f"{condition}.jsonl")
    steps = json.loads((DATA_DIR / experiment / f"{condition}_schedule.json").read_text(encoding="utf-8"))
    set_seed(SEED)  
    model, tokenizer = load_model(model_key, trainable=True)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=2e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, fused=True)
    scheduler = get_cosine_schedule_with_warmup(optimizer, math.ceil(0.03 * len(steps)), len(steps))
    model.train()
    for number, indices in enumerate(steps, 1):
        examples = [encode(rows[i], tokenizer) for i in indices]
        optimizer.zero_grad(set_to_none=True)
        if experiment == "exp1":   
            losses = []
            for start in range(0, 8, 2):
                loss = model(**collate(examples[start:start + 2], tokenizer.pad_token_id)).loss
                (loss / 4).backward()
                losses.append(loss.item())
                del loss
            step_loss = sum(losses) / 4
        else:  
            total = sum(len(labels) - labels.count(-100) for _, labels in examples)
            summed_loss = 0.0
            for example in examples:
                batch = collate([example], tokenizer.pad_token_id)
                shifted = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).logits[..., :-1, :].contiguous()
                token_losses = F.cross_entropy(
                    shifted.view(-1, shifted.size(-1)), batch["labels"][..., 1:].contiguous().view(-1),
                    ignore_index=-100, reduction="none",
                )
                example_loss = token_losses.float().sum()  
                (example_loss / total).backward()
                summed_loss += example_loss.item()
                del batch, shifted, token_losses, example_loss
            step_loss = summed_loss / total
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()  
        print(f"train {model_key} {condition} step {number}/{len(steps)} loss {step_loss} "
              f"lr {scheduler.get_last_lr()[0]:.4e}", flush=True)  
    model.save_pretrained(RUNS_DIR / model_key / condition / "adapter")
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()


def evaluate(model_key: str, condition: str) -> None:
    import torch
    from datasets import load_dataset

    problems = list(load_dataset(MATH500[0], split="test", revision=MATH500[1]))
    adapter = None if condition == "base" else RUNS_DIR / model_key / condition / "adapter"
    model, tokenizer = load_model(model_key, adapter=adapter)
    model.eval()
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    records = []
    plan = json.loads((DATA_DIR / "math500_batches.json").read_text(encoding="utf-8"))
    for number, batch in enumerate(plan, 1):
        prompts = [PROMPT.format(problem=problems[i]["problem"]) for i in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS, use_cache=True)
        continuation = output[:, inputs["input_ids"].shape[1]:]
        predictions = tokenizer.batch_decode(continuation, skip_special_tokens=True)
        scores = score_batch([problems[i]["answer"] for i in batch], predictions)
        for index, ids, prediction, score in zip(batch, continuation.tolist(), predictions, scores):
            generated = ids.index(EOS_ID) if EOS_ID in ids else len(ids)
            records.append({
                "dataset_index": index, "unique_id": problems[index]["unique_id"], "prediction": prediction,
                "generated_tokens": generated, "hit_max_new_tokens": generated >= MAX_NEW_TOKENS, **score,
            })
        print(f"eval {model_key} {condition} batch {number}/{len(plan)}", flush=True)
    write_jsonl(RESULTS_DIR / model_key / condition / "records.jsonl", sorted(records, key=lambda r: r["dataset_index"]))
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    items = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    scores = [score_prediction(str(item["answer"]), str(item["prediction"])) for item in items]
    sys.stdout.buffer.write(json.dumps(scores, ensure_ascii=False).encode("utf-8"))
