"""Memory v1: load facts from json, pick relevant ones by topic overlap."""
import json
import re 
from .config import DATA_DIR 

MEMORY_PATH = DATA_DIR/"memory.json"
TOP_K = 3    #max facts handed to the llm per gap
MIN_SCORE = 1  #not relevant below this
MIN_SCORES = {"context": 2, "purpose": 2} 



def load_facts(path = MEMORY_PATH) -> list[dict]:
    data = json.loads(path.read_text(encoding = "utf-8"))
    return [f for f in data["facts"] if f.get("tag") == "stated"]   

def _topic_in(topic:str, text: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(topic.lower())}(?![a-z0-9])"
    return re.search(pattern, text) is not None

def score(fact: dict, text: str) -> int:
    return sum(_topic_in(t,text) for t in fact["topics"])


def retrieve(prompt: str, gap: str, facts: list[dict], k: int = TOP_K) -> list[dict]:
    text = prompt.lower()
    bar = MIN_SCORES.get(gap, MIN_SCORE)
    pool = [f for f in facts if gap in f["gaps"]]
    ranked = sorted(pool, key=lambda f: -score(f, text))
    hits = [f for f in ranked if score(f, text) >= bar][:k]
    for f in pool:
        if len(hits) >= k:
            break
        if f.get("always") and f not in hits:
            hits.append(f)
    return hits