from src.memory import load_facts, retrieve

from src.memory_filler import validate


def test_validate_rejects_ids_outside_retrieved_set():
    gap_facts = {"audience": [{"id": "p01", "text": "x"}]}
    bad = [{"gap": "audience", "text": "invented line", "fact_ids": ["f99"]}]
    assert validate(bad, gap_facts) == {}
    
def test_topic_match_finds_grover_fact():
    hits = retrieve("fix my qiskit grover circuit", "context", load_facts())
    assert any(f["id"] == "f34" for f in hits)


def test_vague_prompt_gets_no_context_fact():
    assert retrieve("help me with my project", "context", load_facts()) == []