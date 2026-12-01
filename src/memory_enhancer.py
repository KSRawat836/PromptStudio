"""v1 pipeline: BiLSTM finds gaps -> topic overlap picks facts -> 1 LLM call -> merge."""
import sys

from .combined import get_enhancer
from .memory import load_facts, retrieve
from .memory_filler import fill
from .templates import DEFAULT, LABELS

REPLACE_GAPS = {"audience"}      # memory knows the reader better than a template


def enhance_with_memory(prompt: str) -> dict:
    base = get_enhancer().enhance(prompt)
    missing = [a["part"] for a in base["added"]]
    facts = load_facts()

    gap_facts = {}
    for gap in missing:
        hits = retrieve(prompt, gap, facts)
        if hits:
            gap_facts[gap] = hits
    filled = fill(prompt, gap_facts)

    lines = [f"Task: {prompt.strip()}"]
    parts = []
    for a in base["added"]:
        gap = a["part"]
        mem = filled.get(gap)
        if mem:
            text, src = mem["text"], "memory"
        else:
            text, src = a["text"], "template"
        ids = mem["fact_ids"] if mem else []
        lines.append(f"{LABELS[gap]}: {text}")
        parts.append({"part": gap, "source": src, "fact_ids": ids, "text": text})

    enhanced = "\n".join(lines) if parts else prompt.strip()
    return {"original": prompt, "enhanced": enhanced, "parts": parts, "base": base}


if __name__ == "__main__":
    out = enhance_with_memory(" ".join(sys.argv[1:]))
    print(out["enhanced"])
    for p in out["parts"]:
        print(f"  {p['part']:<14} {p['source']:<16} {p['fact_ids']}")   