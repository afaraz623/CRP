import pandas as pd
import json

df = pd.read_csv("formatted_data.csv")

with open("train.jsonl", "w") as f:
    for _, row in df.iterrows():
        text = ", ".join(f"{col}={row[col]}" for col in df.columns)
        f.write(json.dumps({"text": text}) + "\n")

print("Saved train.jsonl")
