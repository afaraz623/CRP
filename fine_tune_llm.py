import json
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    Trainer
)
from peft import LoraConfig, get_peft_model

MODEL_NAME = "TinyLLaMA/TinyLLaMA-1.1B-Chat-v1.0"

# Load dataset
dataset = load_dataset("json", data_files="train.jsonl")

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

def tokenize_fn(example):
    return tokenizer(example["text"], truncation=True)

dataset = dataset.map(tokenize_fn, batched=True)

# Load model in 8-bit
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    load_in_8bit=True
)

# Add LoRA adapters
lora = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora)

# Training settings
training_args = TrainingArguments(
    output_dir="tinyllama-likelihood-ft",
    per_device_train_batch_size=4,
    learning_rate=2e-4,
    num_train_epochs=1,
    logging_steps=10,
    fp16=True,
    optim="paged_adamw_8bit"
)

# Trainer
trainer = Trainer(
    model=model,
    train_dataset=dataset["train"],
    args=training_args,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False)
)

trainer.train()
model.save_pretrained("tinyllama-likelihood-ft")
tokenizer.save_pretrained("tinyllama-likelihood-ft")
