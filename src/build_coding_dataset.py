"""
Build a coding-only prompt dataset from CodeAlpaca-20k (human-curated instructions,
GPT-generated) so the BiLSTM/GRU trains on non-templated text.

Run:  python -m src.build_coding_dataset            # downloads once, writes data/coding_*.csv
      python -m src.build_coding_dataset --aug 0.5  # fraction of train/val rows augmented
      python -m src.build_coding_dataset --extra my_prompts.csv   # add your own real prompts
      python -m src.build_coding_dataset --apply-review           # merge your hand corrections

Outputs (data/):
  coding_train.csv     real prompts + augmented variants (clause injection)
  coding_val.csv       same recipe, disjoint prompts
  coding_test.csv      REAL prompts only, never augmented  <- report this one
  coding_test_aug.csv  test prompts + clauses the model never saw in training
  coding_review.csv    300 test rows with silver labels, for you to correct by hand
  coding_test_gold.csv written by --apply-review: test set with your corrections applied

Columns: text, task (= coding intent), missing_context, missing_audience,
         missing_constraints, missing_output_format, missing_purpose   (1 = MISSING)
         + source (real|aug|extra) and has_input.

HONEST LIMITS (read before trusting a number):
  * Labels are "silver": gap labels come from rules, except `context`, which comes from a
    structural fact (did the sample ship a code/data input?). Rules are circular with
    src/slots.py, so hand-correct coding_review.csv and report coding_test_gold.csv.
  * CodeAlpaca almost never states an audience or a purpose, so those two labels are
    ~constant on real prompts. Augmentation teaches them; the real test set cannot
    measure them well. Report per-gap positive rates next to F1.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import DATA_DIR, GAP_COLS, ROOT

URL = "https://raw.githubusercontent.com/sahil280114/codealpaca/master/data/code_alpaca_20k.json"
CACHE = ROOT / "data" / "_code_alpaca_20k.json"      # gitignored cache
INPUT_CHARS = 150          # keep the code snippet short: the model sees MAX_LEN tokens

# --------------------------------------------------------------------------- filtering
CODE_WORDS = re.compile(
    r"\b(code|function|program|script|method|class|algorithm|query|sql|regex|loop|array|"
    r"list|string|variable|api|html|css|json|xml|java|python|javascript|c\+\+|c#|php|ruby|"
    r"swift|kotlin|rust|golang|bash|shell|database|table|compile|syntax|recursion|stack|"
    r"queue|tree|graph|object|module|library|framework|react|django|flask|node|git|docker|"
    r"integer|boolean|dictionary|tuple|pointer|thread|css|selector|element|webpage|web page)\b",
    re.I)
CODE_OUT = re.compile(r"[;{}]|\bdef \b|\breturn\b|\bSELECT\b|\bimport\b|<\w+>|=>|\bfor \(|\bint \b", re.I)


def is_coding(row) -> bool:
    return bool(CODE_WORDS.search(row["instruction"]) or CODE_WORDS.search(row["input"][:200])
                or CODE_OUT.search(row["output"][:300]))


# --------------------------------------------------------------------------- intent
INTENTS = [  # first match wins; checked on the instruction text only (leading verb phrase first)
    ("debug",    r"^(fix|debug|correct|resolve|identify (and fix )?(the |any )?(error|bug|issue|mistake)|"
                 r"find (and fix )?(the |any )?(error|bug|issue|mistake)|spot the)\b|"
                 r"\b(what'?s wrong|what is wrong|bug in|error in the (following )?code|not working)\b"),
    ("convert",  r"^(convert|translate|transform|port|migrate)\b|"
                 r"\b(equivalent (code|program|function|query|syntax)|into (an? )?(equivalent|\w+ (code|program|function)))\b|"
                 r"^rewrite .{0,60}\b(in|into|using|to) (python|java|javascript|c\+\+|c#|c|php|ruby|go|rust|sql|typescript|swift)\b"),
    ("explain",  r"^(explain|describe|what (is|are|does|do|will)|how (does|do|can we|can you|would you|should)|why|"
                 r"summari[sz]e|tell me|compare|discuss|analy[sz]e|identify|classify|detect|determine|"
                 r"suggest|list|name|give an example)\b"),
    ("modify",   r"^(modify|edit|update|improve|optimi[sz]e|refactor|extend|enhance|change|rewrite|replace|"
                 r"revise|adjust|add|insert|remove|delete|complete|rearrange|fill in|make)\b"),
]  # everything else (write/create/implement/design/build/test ...) -> generate
INTENT_RE = [(n, re.compile(p, re.I)) for n, p in INTENTS]


def intent_of(instruction: str) -> str:
    text = re.sub(r"^(given|using|in)\b[^,.]{0,80}[,.]\s*", "", instruction.strip(), flags=re.I)
    for name, rx in INTENT_RE:
        if rx.search(text):
            return name
    return "generate"


# --------------------------------------------------------------------------- gap labels
# 1 = missing. Computed on instruction (+ injected clauses), NOT on the input snippet.
CTX = re.compile(
    r"\b(my (app|project|code|site|website|team|company|class|assignment|backend|api|script|"
    r"database|repo|codebase|service|bot)|existing|legacy|our (app|code|system|team)|"
    r"we (use|are using|have)|i'?m (building|working|writing|developing|using)|"
    r"this (is|will be) (for|part of|used)|running on|deployed|codebase|environment|"
    r"version \d|python ?3\.\d+|node ?\d+|production)\b", re.I)
AUD = re.compile(
    r"\b(beginner|novice|first[- ]year|junior|student|non[- ]technical|newcomer|intern|"
    r"for (a |an )?(team|manager|recruiter|interviewer|class|teacher|client|reviewer)|"
    r"reader|audience|explain (it )?(so|like|to)|eli5|layman|senior (dev|engineer)|"
    r"someone (who|new)|new to )\b", re.I)
CON = re.compile(
    r"\b(o\(|time complexity|space complexity|constant (space|time)|in[- ]place|without (using|any|"
    r"external|built-?in)|do not (use|import|modify)|don'?t use|avoid(ing)? |only use|using only|"
    r"must (not|be|handle|run|work)|should (not|be|handle|run|work|only)|no (external|third[- ]party)|"
    r"at (most|least)|no more than|no longer than|under \d+|within \d+|less than \d+|"
    r"max(imum)? (of )?\d+|limit(ed)? to|standard library|edge cases|handle (empty|invalid|errors?|"
    r"null|exceptions?)|thread[- ]safe|compatible with|pep ?8|follow (the )?(style|conventions?)|"
    r"using (a|an|the) (loop|stack|queue|hash|map|set|dictionary|lambda|regex|generator)|"
    r"without (a |an )?(loop|recursion)|(use|using) (recursion|iteration))\b", re.I)
FMT = re.compile(
    r"\b(returns?|returning|print(s|ing)?|output(s|ting)?|display|as (a )?(json|csv|table|list|"
    r"markdown|string|dictionary|dict|array|tuple)|in (json|csv|a table|markdown)|code block|"
    r"single (file|script|function|class|block)|with comments|inline comments|docstrings?|"
    r"type hints?|usage example|example (usage|run|input|output)|sample (input|output)|"
    r"include (a |an |some |three |two |unit )?(test|example|usage|comment|docstring)|"
    r"followed by|step[- ]by[- ]step|explain(ing)? (the|each|how)|formatted|signature|"
    r"takes? (a |an |two |three |the )?(\w+ )?(as )?(input|argument|parameter|param)s?|"
    r"accepts? (a |an |two |three )?\w* ?(argument|parameter|input)s?|"
    r"(two|three|one|a|an|the) (parameters?|arguments?)|in the form of|should (return|print|output))\b",
    re.I)
PUR = re.compile(
    r"\b(so (that )?(i|we) (can|could|will)|in order to (learn|practice|prepare|submit|demo|deploy|automate|reuse)|"
    r"to (help me|prepare for|practice for|learn from|submit|demo)|"
    r"for (my |an? |our )(assignment|exam|interview|portfolio|homework|course|lab|viva|hackathon|"
    r"demo|thesis|capstone|class project|placement)|i (want|need|plan|am going) to (use|put|submit|deploy|learn|"
    r"practice|show|ship)|this (will|is going to) (be )?(used|help|go into)|my goal|the goal is|"
    r"the point is|i'?m (doing|writing) this (to|so|for)|because i)\b", re.I)


def gap_labels(text: str, has_input: bool) -> dict:
    return {
        "missing_context": 0 if (has_input or CTX.search(text)) else 1,
        "missing_audience": 0 if AUD.search(text) else 1,
        "missing_constraints": 0 if CON.search(text) else 1,
        "missing_output_format": 0 if FMT.search(text) else 1,
        "missing_purpose": 0 if PUR.search(text) else 1,
    }


# --------------------------------------------------------------------------- augmentation
# Two disjoint pools per gap: the model trains on TRAIN_CLAUSES and is tested on HELD_CLAUSES
# (coding_test_aug.csv) so you can see whether it learned the concept or memorised phrasings.
TRAIN_CLAUSES = {
    "missing_context": [
        "I'm building a Flask API for a student portal.",
        "This is for my existing Django project running on Python 3.10.",
        "We use a legacy Java 8 codebase at work.",
        "My app is a small inventory tracker used by a warehouse team.",
        "This is part of a command-line tool I'm writing.",
        "I'm working on a React dashboard backed by a Node server.",
        "It will run inside a Docker container on a Linux server.",
        "The code will be deployed on AWS Lambda.",
        "Our team keeps everything in one Git repository with CI.",
        "My project is a Discord bot that tracks game scores.",
        "I'm developing a data pipeline that reads CSV exports every night.",
        "This runs in production on Ubuntu with PostgreSQL.",
    ],
    "missing_audience": [
        "Explain it so a first-year student can follow.",
        "The reader is a junior developer.",
        "Write it for beginners who are new to programming.",
        "Assume I'm a complete novice.",
        "This is for a non-technical manager to read.",
        "Keep it understandable for a student learning to code.",
        "The audience is a senior engineer reviewing it.",
        "Make it clear for someone new to the language.",
        "Aimed at interns joining our team.",
        "Write it as if teaching a classmate.",
        "A code reviewer will read this, so keep it tidy.",
        "Pitch it at someone with basic Python knowledge.",
    ],
    "missing_constraints": [
        "Keep the time complexity under O(n log n).",
        "Do not use any external libraries.",
        "It must handle empty and invalid input.",
        "Use only the standard library.",
        "Avoid recursion.",
        "It should run in under one second for 10,000 items.",
        "Don't use built-in sort functions.",
        "Use constant extra space.",
        "Follow PEP 8 and keep each function short.",
        "Handle edge cases and raise clear errors.",
        "No third-party packages and no global variables.",
        "It must be thread-safe.",
    ],
    "missing_output_format": [
        "Return only the code in a single code block, then a short usage example.",
        "Add docstrings and inline comments.",
        "Include three unit tests at the end.",
        "Give the complete script in one file, followed by sample output.",
        "Print the result as JSON.",
        "Show the function signature first, then the body, then an example call.",
        "Output the answer as a table of inputs and results.",
        "Add type hints and a brief explanation after the code.",
        "Respond with the code first and a step-by-step explanation after it.",
        "The function should return a dictionary.",
        "Format the answer as a code block with comments.",
        "Include example input and output.",
    ],
    "missing_purpose": [
        "I need this for my data structures assignment.",
        "I want to use this to prepare for a coding interview.",
        "This is for a portfolio project, so it should look polished.",
        "I plan to submit this for my lab exam.",
        "It's so that I can learn how it works before my viva.",
        "This will go into a hackathon demo tomorrow.",
        "I'm doing this to practice for placements.",
        "My goal is to deploy it for my team next week.",
        "This is part of my capstone project.",
        "I need it in order to automate a weekly report.",
        "I'm writing this so I can reuse it in several projects.",
        "I want to show this at a college demo.",
    ],
}
HELD_CLAUSES = {
    "missing_context": [
        "I'm adding a feature to our company's billing service.",
        "The script lives in my side project that scrapes job listings.",
        "It's for a Raspberry Pi weather station I'm setting up.",
        "We run this on Windows servers with SQL Server.",
    ],
    "missing_audience": [
        "The person reading this has never seen the language before.",
        "Target readers are bootcamp students.",
        "Pretend I'm completely new to coding.",
        "Write it for a team lead who skims code.",
    ],
    "missing_constraints": [
        "Memory usage must stay low, so avoid copying the data.",
        "You are not allowed to use regular expressions.",
        "It has to finish in linear time and never crash on bad input.",
        "Stick to built-in features only and keep it under 40 lines.",
    ],
    "missing_output_format": [
        "Reply with a single function, then two example calls and their results.",
        "Provide the code with line-by-line comments and a summary after it.",
        "Show the answer as a numbered list of steps followed by the code.",
        "End with a small test block that prints pass or fail.",
    ],
    "missing_purpose": [
        "I'm doing this for a class project due Friday.",
        "The point is to get ready for a technical round next week.",
        "I want to ship this inside a tool my club uses.",
        "I'm trying to understand it well enough to teach others.",
    ],
}
GAPS_LIST = list(TRAIN_CLAUSES)


def compose(instr: str, inp: str, before: list[str], after: list[str]) -> str:
    text = " ".join(before + [instr.strip()] + after)
    if inp:
        text += "\n\nInput:\n" + inp.strip()[:INPUT_CHARS]
    return text


def augment(instr: str, inp: str, base: dict, rng: random.Random, bank: dict) -> tuple[str, dict]:
    present_now = [g for g in GAPS_LIST if base[g] == 0]
    candidates = [g for g in GAPS_LIST if g not in present_now]
    k = min(len(candidates), rng.choice([1, 1, 2, 2, 3]))
    chosen = rng.sample(candidates, k)
    before, after = [], []
    for g in chosen:
        clause = rng.choice(bank[g])
        if g in ("missing_context", "missing_purpose") and rng.random() < 0.4:
            before.append(clause)
        else:
            after.append(clause)
    text = compose(instr, inp, before, after)
    labels = gap_labels(" ".join(before + [instr] + after), bool(inp))
    for g in chosen:                       # the injected clause is ground truth by construction
        labels[g] = 0
    return text, labels


# --------------------------------------------------------------------------- pipeline
def load_raw() -> pd.DataFrame:
    if not CACHE.exists():
        print(f"downloading CodeAlpaca-20k -> {CACHE}")
        CACHE.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, CACHE)
    return pd.DataFrame(json.loads(CACHE.read_text(encoding="utf-8")))


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def drop_near_dups(train: pd.DataFrame, other: pd.DataFrame, thr: float = 0.85) -> pd.DataFrame:
    """Remove rows from `other` that are near-copies of a train prompt (CodeAlpaca has many)."""
    vec = TfidfVectorizer().fit(pd.concat([train["instruction"], other["instruction"]]).map(norm))
    sim = vec.transform(other["instruction"].map(norm)) @ vec.transform(train["instruction"].map(norm)).T
    worst = np.asarray(sim.max(axis=1).todense()).ravel()
    return other[worst < thr]


def build(aug: float, seed: int, extra: Path | None):
    rng = random.Random(seed)
    raw = load_raw().fillna("")
    raw["instruction"] = raw["instruction"].str.strip()
    raw["input"] = raw["input"].str.strip()
    raw = raw[raw.apply(is_coding, axis=1)]
    raw = raw[raw["instruction"].str.split().str.len().between(3, 60)]
    raw = raw.assign(_k=raw["instruction"].map(norm) + "|" + raw["input"].str[:40].map(norm))
    raw = raw.drop_duplicates("_k").drop(columns="_k").reset_index(drop=True)
    if extra:                                                   # your own real prompts
        ex = pd.read_csv(extra)
        ex = pd.DataFrame({"instruction": ex["text"], "input": "", "output": ""})
        raw = pd.concat([raw, ex], ignore_index=True)
    print(f"coding prompts kept: {len(raw)}")

    idx = list(range(len(raw)))
    rng.shuffle(idx)
    n = len(idx)
    parts = {"train": raw.iloc[idx[: int(.8 * n)]], "val": raw.iloc[idx[int(.8 * n): int(.9 * n)]],
             "test": raw.iloc[idx[int(.9 * n):]]}
    before = {k: len(v) for k, v in parts.items()}
    parts["val"] = drop_near_dups(parts["train"], parts["val"])
    parts["test"] = drop_near_dups(pd.concat([parts["train"], parts["val"]]), parts["test"])
    print("near-duplicate rows removed from val/test:",
          {k: before[k] - len(parts[k]) for k in ("val", "test")})

    out = {}
    for split, df in parts.items():
        rows = []
        for r in df.itertuples():
            instr, inp = r.instruction, r.input
            base = gap_labels(instr, bool(inp))
            intent = intent_of(instr)
            rows.append({"text": compose(instr, inp, [], []), "task": intent, **base,
                         "source": "real", "has_input": int(bool(inp))})
            if split != "test" and rng.random() < aug:
                t, lab = augment(instr, inp, base, rng, TRAIN_CLAUSES)
                rows.append({"text": t, "task": intent, **lab, "source": "aug", "has_input": int(bool(inp))})
        out[split] = pd.DataFrame(rows)

    test_aug = []
    for r in parts["test"].itertuples():
        base = gap_labels(r.instruction, bool(r.input))
        t, lab = augment(r.instruction, r.input, base, rng, HELD_CLAUSES)
        test_aug.append({"text": t, "task": intent_of(r.instruction), **lab, "source": "aug_heldout",
                         "has_input": int(bool(r.input))})
    out["test_aug"] = pd.DataFrame(test_aug)

    for name, df in out.items():
        df = df.sample(frac=1, random_state=seed).reset_index(drop=True) if name != "test" else df
        df.to_csv(DATA_DIR / f"coding_{name}.csv", index=False)
    review = out["test"].sample(n=min(300, len(out["test"])), random_state=seed).copy()
    for g in GAP_COLS:
        review[g.replace("missing_", "gold_")] = ""
    review["gold_task"] = ""
    review.to_csv(DATA_DIR / "coding_review.csv", index=False)
    report(out)


def report(out: dict):
    print("\nsplit sizes:", {k: len(v) for k, v in out.items()})
    for name in ("train", "test"):
        df = out[name]
        print(f"\n[{name}] intent mix:", df["task"].value_counts().to_dict())
        print(f"[{name}] % MISSING per gap:",
              {g.replace('missing_', ''): round(100 * df[g].mean(), 1) for g in GAP_COLS})
        if name == "train":
            real = df[df.source == "real"]
            print("[train, real only] % missing:",
                  {g.replace('missing_', ''): round(100 * real[g].mean(), 1) for g in GAP_COLS})
    print("\nA gap that is >95% missing (or <5%) on real prompts cannot be validated on real data.")


def apply_review():
    rev = pd.read_csv(DATA_DIR / "coding_review.csv", dtype=str).fillna("")
    agree = {}
    for g in GAP_COLS:
        gold = g.replace("missing_", "gold_")
        m = rev[gold].isin(["0", "1"])                      # blank = "silver label is right"
        agree[g.replace("missing_", "")] = f"{int((rev.loc[m, gold] == rev.loc[m, g]).sum())}/{int(m.sum())} reviewed rows agree"
        rev.loc[m, g] = rev.loc[m, gold]
    m = rev["gold_task"] != ""
    rev.loc[m, "task"] = rev.loc[m, "gold_task"]
    rev[["text", "task"] + GAP_COLS].to_csv(DATA_DIR / "coding_test_gold.csv", index=False)
    print(f"wrote coding_test_gold.csv ({len(rev)} rows)")
    print("silver-vs-you agreement:", agree)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", type=float, default=0.5, help="fraction of train/val rows that get an augmented copy")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--extra", type=Path, default=None, help="CSV with a `text` column of your own real prompts")
    ap.add_argument("--apply-review", action="store_true")
    a = ap.parse_args()
    if a.apply_review:
        apply_review()
    else:
        build(a.aug, a.seed, a.extra)
