import pandas as pd
import torch
import math
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load test CSV
df = pd.read_csv("test_data.csv")

# Load model + tokenizer
model_path = "tinyllama-likelihood-ft"
model = AutoModelForCausalLM.from_pretrained(model_path, device_map="cpu")
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Function to compute NLL + PPL
def score(text):
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        loss = model(input_ids=inputs.input_ids, labels=inputs.input_ids).loss
    ppl = math.exp(loss.item())
    return loss.item(), ppl

# Construct input text exactly like training jsonl
def row_to_input(row):
    return ", ".join(f"{col}={row[col]}" for col in df.columns if pd.notna(row[col]))

nll_list = []
ppl_list = []

print("Scoring test samples...")

for _, row in df.iterrows():
    input_text = row_to_input(row)
    nll, ppl = score(input_text)
    nll_list.append(nll)
    ppl_list.append(ppl)

# ---- Plot ----

plt.figure()
plt.plot(nll_list)
plt.title("NLL Across Test Samples")
plt.xlabel("Sample Index")
plt.ylabel("Negative Log Likelihood")
plt.tight_layout()
plt.show()
plt.savefig("NLL.png")

plt.figure()
plt.plot(ppl_list)
plt.title("Perplexity Across Test Samples")
plt.xlabel("Sample Index")
plt.ylabel("Perplexity")
plt.tight_layout()
plt.show()
plt.savefig("PPL.png")

print("\nDone!")