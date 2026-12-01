"""Run test prompts through the memory enhancer and save a CSV for the write-up."""
import csv

from src.memory_enhancer import enhance_with_memory

PROMPTS = [
    # coding
    "debug my qiskit grover circuit",
    "write a python function to check if a number is prime",
    "convert this java loop to python",
    "refactor my fastapi endpoint",
    "fix my sklearn pipeline",
    # explain
    "explain how lstm works",
    "explain what a vector database is",
    "explain how attention works",
    # non-coding
    "write a story about a robot",
    "write an email to my professor asking for a deadline extension",
    "summarise the benefits of exercise",
    # vague
    "help me with my project",
    "make this better",
    "I need help with my paper",
    "what should I do next",
]

rows = []
for p in PROMPTS:
    out = enhance_with_memory(p)
    a = out["base"]["analysis"]
    rows.append({
        "prompt": p,
        "task": a["task"],
        "confidence": round(a["task_probs"][a["task"]], 2),
        "from_memory": ", ".join(x["part"] for x in out["parts"] if x["source"] != "template"),
        "fact_ids": ", ".join(i for x in out["parts"] for i in x["fact_ids"]),
        "words_before": len(p.split()),
        "words_after": len(out["enhanced"].split()),
        "enhanced": out["enhanced"].replace("\n", " | "),
        "wrong_lines": "",          # you fill this by hand
    })

with open("artifacts/memory_table.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print("saved artifacts/memory_table.csv")