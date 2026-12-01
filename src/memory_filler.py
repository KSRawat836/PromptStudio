"""One LLM call that writes a line per gap, then guardrails reject bad lines."""
import json

from langchain_ollama import ChatOllama
import re

_CITE = re.compile(r"\s*\(\s*[A-Za-z]\d+(?:\s*,\s*[A-Za-z]\d+)*\s*\)")

MODEL = "llama3.1:8b"
MAX_WORDS = 40

def make_schema(gap_facts: dict) -> dict:
    gaps = list(gap_facts)
    ids = [f["id"] for fs in gap_facts.values() for f in fs]
    return {
        "type": "object",
        "properties": {
            "lines": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "gap": {"type": "string", "enum": gaps},
                        "text": {"type": "string"},
                        "fact_ids": {
                            "type": "array",
                            "items": {"type": "string", "enum": ids},
                            "minItems": 1,
                        },
                    },
                    "required": ["gap", "text", "fact_ids"],
                },
            }
        },
        "required": ["lines"],
    }

def build_request(prompt: str, gap_facts: dict) -> str:
    parts = [
        "You write short notes for an AI assistant that will read a user's prompt.",
        f"The user's prompt is: {prompt}",
        "",
        "For each part below, turn the listed facts into ONE short note (max 30 words)",
        "addressed to the AI, saying who the reader is or how the answer should be written.",
        "Write it as an instruction or a description of the reader, for example",
        "'The reader prefers ...' or 'Write ...'. Do not write it as the user speaking.",
        "Use only what the facts say. Do not add anything else.",
        "Use the part name exactly as written in brackets.",
        "Write one note for EVERY fact listed under each part, and list the id of the fact each note uses.",
        "Never say what the reader does NOT know or has NOT done. Only say what the facts say they know.",
    ]
    for gap, facts in gap_facts.items():
        parts.append(f"\n[{gap}]")
        parts += [f"{f['id']}: {f['text']}" for f in facts]
    return "\n".join(parts)


def validate(lines: list[dict], gap_facts: dict) -> dict:
    ok = {}
    for ln in lines:
        gap = ln.get("gap")
        if gap not in gap_facts:
            continue
        allowed = {f["id"] for f in gap_facts[gap]}
        ids = ln.get("fact_ids") or []
        text = _CITE.sub("", ln.get("text") or "").strip()
        if not (text and ids and set(ids) <= allowed and len(text.split()) <= MAX_WORDS):
            continue
        slot = ok.setdefault(gap, {"text": "", "fact_ids": []})
        if text in slot["text"]:                       # drop exact repeats
            continue
        slot["text"] = f"{slot['text']} {text}".strip()
        slot["fact_ids"] += [i for i in ids if i not in slot["fact_ids"]]
    return ok


def fill(prompt: str, gap_facts: dict, model: str = MODEL) -> dict:
    if not gap_facts:
        return {}
    llm = ChatOllama(model=model, temperature=0, format=make_schema(gap_facts))
    try:
        raw = llm.invoke(build_request(prompt, gap_facts)).content
        print("RAW:", raw)
        lines = json.loads(raw)["lines"]
    except Exception as e:               # v1: fall back to templates, but say why
        print("memory fill failed:", e)
        return {}
    return validate(lines, gap_facts)