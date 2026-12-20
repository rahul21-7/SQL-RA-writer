import torch
# Patch Torch for Windows stability before Unsloth import
for i in range(1, 9):
    attr = f"int{i}"
    if not hasattr(torch, attr):
        setattr(torch, attr, torch.int8)

import os
import platform
from unsloth import FastLanguageModel
from datasets import load_dataset
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

os.environ["UNSLOTH_USE_FLEX_ATTENTION"] = "0"
os.environ["TORCHINDUCTOR_WORKER_START"] = "spawn"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

if platform.system() == "Windows":
    def no_compile(model=None, *args, **kwargs):
        if model is None: return lambda x: x
        return model
    torch.compile = no_compile
# Configuration for Model Selection Defaults
# Swap 'BASE_MODEL' below to test different architectures.
# Options: 
#  - "unsloth/Llama-3.2-1B-bnb-4bit" (Default baseline, very lightweight)
#  - "unsloth/Qwen2.5-Coder-1.5B-bnb-4bit" (Recommended for coding/SQL tasks)
#  - "defog/sqlcoder-7b-2" (Dedicated SQL model, needs more VRAM)
BASE_MODEL = os.environ.get("BASE_MODEL", "unsloth/Llama-3.2-1B-bnb-4bit")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = BASE_MODEL,
    max_seq_length = 640,
    load_in_4bit = True,
    device_map = "auto",
)

LORA_R = int(os.environ.get("LORA_R", "16"))
LORA_ALPHA = int(os.environ.get("LORA_ALPHA", "32"))
model = FastLanguageModel.get_peft_model(
    model,
    r = LORA_R,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = LORA_ALPHA,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",  # Unsloth's checkpointing saves ~30% VRAM
)

# =========================================================
# 2. Prompt Template — identical to agent.go, graph_pipeline.py, and test.py
# =========================================================
PROMPT_HEADER = (
    "### Instruction:\n"
    "Convert the SQL query to Relational Algebra.\n\n"
    "### Input:\n"
    "{}\n\n"
    "### Response:\n"
)

# =========================================================
# 3. Load Dataset — pre-tokenize with response-only loss masking (-100)
# Masking prompt/schema tokens with -100 avoids wasting 85% of gradients on
# schema boilerplate and prevents multi-epoch prompt-continuation overfitting.
# =========================================================
MAX_SEQ_LEN = 640

dataset = load_dataset("json", data_files="data/train_ra.json", split="train")

def tokenize_with_response_mask(example):
    prefix_text = PROMPT_HEADER.format(example["input"])
    response_text = f"RA: {example['output']}{tokenizer.eos_token}"
    prefix_ids = tokenizer(prefix_text, add_special_tokens=True)["input_ids"]
    full_enc = tokenizer(prefix_text + response_text, add_special_tokens=True)
    input_ids = full_enc["input_ids"]
    attention_mask = full_enc["attention_mask"]

    # Match exact shared prefix boundary in case of BPE edge merges.
    mask_len = 0
    limit = min(len(prefix_ids), len(input_ids))
    while mask_len < limit and prefix_ids[mask_len] == input_ids[mask_len]:
        mask_len += 1
    if mask_len >= len(input_ids):
        mask_len = max(0, len(input_ids) - 1)

    labels = [-100] * mask_len + input_ids[mask_len:]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }

before = len(dataset)
dataset = dataset.map(tokenize_with_response_mask, remove_columns=dataset.column_names)
dataset = dataset.filter(lambda ex: len(ex["input_ids"]) <= MAX_SEQ_LEN)
after  = len(dataset)
print(f"Dataset: kept {after}/{before} examples (dropped {before - after} over {MAX_SEQ_LEN} tokens)")

split = dataset.train_test_split(test_size=0.05, seed=42)
train_dataset, eval_dataset = split["train"], split["test"]
print(f"Split: {len(train_dataset)} train / {len(eval_dataset)} validation (eval_loss checkpointing)")

sample_labels = train_dataset[0]["labels"]
active_tokens = sum(1 for x in sample_labels if x != -100)
print(
    f"Response-only loss masking active on sample 0: "
    f"{active_tokens}/{len(sample_labels)} RA target tokens unmasked"
)

# =========================================================
# 4. Trainer Setup — Response-Only Masked Loss + Cosine LR + Best Checkpoint
# =========================================================
MAX_STEPS = int(os.environ.get("MAX_STEPS", "800"))
EVAL_STEPS = min(100, max(20, MAX_STEPS // 4))
WARMUP_STEPS = max(10, MAX_STEPS // 20)
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "1.5e-4"))

trainer = Trainer(
    model = model,
    train_dataset = train_dataset,
    eval_dataset = eval_dataset,
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    args = TrainingArguments(
        per_device_train_batch_size = 1,
        per_device_eval_batch_size = 1,
        gradient_accumulation_steps = 16,      # keeps effective batch size = 16
        warmup_steps = WARMUP_STEPS,
        lr_scheduler_type = "cosine",
        max_steps = MAX_STEPS,
        learning_rate = LEARNING_RATE,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 10,
        eval_strategy = "steps",
        eval_steps = EVAL_STEPS,
        save_strategy = "steps",
        save_steps = EVAL_STEPS,
        save_total_limit = 2,
        load_best_model_at_end = True,
        metric_for_best_model = "eval_loss",
        greater_is_better = False,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        output_dir = "outputs",
        report_to = "none",
        dataloader_pin_memory = False,
        dataloader_num_workers = 0,
    ),
)

print(f"🚀 Training starting (Response-Only Loss | r={LORA_R} | steps={MAX_STEPS} | lr={LEARNING_RATE})...")
trainer.train()
model.save_pretrained("final_model_lora")
tokenizer.save_pretrained("final_model_lora")
print("✅ Done! Best LoRA adapters saved in 'final_model_lora'.")